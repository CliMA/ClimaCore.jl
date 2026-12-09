module Utilities

using UnrolledUtilities

import Adapt
import ForwardDiff
import InteractiveUtils

"""
    @noconsts f(args...) = ...
    @noconsts function f(args...) ... end

Analogue of `@noinline` that disables constant propagation of function arguments,
so functions are only inferred for argument types, rather than argument values.
Use this on functions that pass arguments along without computing on them, since
any function the compiler expects to inline gets re-inferred when a new constant
is passed to it (the `@noinline` annotation also prevents this, except in calls
whose arguments are all constants). For example, this is used on functions that
construct, check, and evaluate broadcast expressions, since they only store and
forward the numbers passed to them. Functions that compute with indices, extents,
or values that determine types need constant propagation, as those values are
folded into their compiled code. As with `@noinline`, this can also be the first
statement of a function body (e.g., in a `do` block).

# Examples

`scaled` only stores `a` in the broadcast expression that it returns, so its result has
the same type for every value of `a`, and it does not need constant propagation:

```julia
@noconsts scaled(x, a) = Base.Broadcast.broadcasted(*, a, x)
```

The value of `n` determines the length of the tuple that `first_values` returns, whose
type is only inferred as a concrete `NTuple` when `n` is a constant, so `first_values`
needs constant propagation:

```julia
first_values(x, n) = ntuple(i -> x[i], n)
```
"""
macro noconsts(expr)
    # Expand the definition first, so that a @generated function keeps its file and line.
    return esc(:(Base.@constprop :none $(macroexpand(__module__, expr))))
end
macro noconsts()
    return esc(:(Base.@constprop :none))
end

# Walker for the macro below: apply set! to every listed function's methods that
# belong to this package (mutations of foreign methods would not survive
# precompilation), including matching Core.kwcall methods and their hidden
# body-function methods, where keyword arguments put the loop bodies.
function set_inference_flag!(set!::S, root::Module, fs) where {S}
    for f in fs
        if f isa Module
            defined_names = filter(Base.Fix1(isdefined, f), names(f; all = true))
            values = map(Base.Fix1(getproperty, f), defined_names)
            functions = filter(Base.Fix2(isa, Function), values)
            set_inference_flag!(set!, root, (functions..., Core.kwcall))
            continue
        end
        f === Core.kwcall && continue # handled with the body functions below
        for method in methods(f)
            Base.moduleroot(method.module) === root || continue
            set!(method)
        end
    end
    for method in methods(Core.kwcall)
        Base.moduleroot(method.module) === root || continue
        F = Base.unwrap_unionall(method.sig).parameters[3]
        Core.kwcall in fs || any(g -> g isa Function && F <: typeof(g), fs) ||
            continue
        set!(method)
        body_function = Base.bodyfunction(method)
        isnothing(body_function) && continue
        foreach(set!, methods(body_function))
    end
    return nothing
end

"""
    @drop_recursion_limits f₁, f₂, ...

Remove the inference recursion limit from every listed function's methods that
this package owns, along with the package's `Core.kwcall` methods that target a
listed function (or all of them, if `Core.kwcall` is listed) and their hidden
body functions, where keyword arguments put the loop bodies. Listing a
module applies to every function it defines. Use this for functions that
recurse by design: the default limit widens their argument types, turning
downstream calls into dynamic dispatch with runtime allocations, including
inside GPU kernels. Only owned methods are touched, since a mutated foreign
method would not survive precompilation.
"""
macro drop_recursion_limits(fs...)
    f_exprs = length(fs) == 1 && Meta.isexpr(fs[1], :tuple) ? fs[1].args : fs
    return :(@static if hasfield(Method, :recursion_relation)
        set_inference_flag!(
            m -> m.recursion_relation = Returns(true),
            Base.moduleroot(@__MODULE__),
            ($(map(esc, f_exprs)...),),
        )
    end)
end

"""
    @disable_licm for ... end

Keep LLVM's loop-invariant code motion from hoisting values out of a `for` loop.
Use this for loops in GPU kernels whose bodies read many arrays: hoisting all of
their addresses keeps them live across iterations, which makes the kernel spill
registers, while recomputing each address where it is used costs a few integer
instructions.
"""
macro disable_licm(loop)
    push!(loop.args[2].args, Expr(:loopinfo, (Symbol("llvm.licm.disable"),)))
    return esc(loop)
end

"""
    ConvertTo{T}()

GPU-compatible callable that converts its argument to type `T`, equivalent to
`Base.Fix1(convert, T)` but `isbitstype`. `Base.Fix1` stores a `Type{T}` field,
which is not `isbits`, so it cannot be captured by GPU kernels. `ConvertTo{T}`
is an empty struct and is always `isbits`, so it can be used in broadcast
expressions that run on the GPU.

# Examples

```julia
julia> isbitstype(typeof(ConvertTo{Float32}()))
true

julia> isbitstype(typeof(Base.Fix1(convert, Float32))) # cannot enter a kernel
false
```
"""
struct ConvertTo{T} end
@inline (::ConvertTo{T})(x) where {T} = convert(T, x)


include("plushalf.jl")
include("auto_broadcaster.jl")
include("cache.jl")
include("safe_mapreduce.jl")

"""
    stable_view(array, indices...)

Return a view of `array` like `view(array, indices...)`, with two modifications
that avoid expensive operations:

  - Every view is a `SubArray`, even when `array` is a GPU array. GPUArrays
    replaces each contiguous view of a `CuArray` with a new `CuArray` derived
    from the same memory buffer, and the derived array's type is not inferrable,
    which makes all host code that builds slice or property views type-unstable.
    The `SubArray`s constructed here have fully inferred types, and they are
    converted to `SubArray`s of `CuDeviceArray`s when passed to kernels.
  - A view along the linear indices of a multidimensional `array` (a single
    `Integer` or range of `Integer`s) wraps the `array` in a 1-dimensional
    `ReshapedArray`, instead of using `reshape` like Base's `view` does, which
    allocates a new object whenever it is applied to an `Array`. If the `array`
    is already a `ReshapedArray`, its parent gets wrapped instead, since a
    reshape stores the same values in the same linear order as its parent.

```julia-repl
julia> array = rand(3, 1, 4);

julia> parent(view(array, 4:6))
12-element Vector{Float64}

julia> parent(stable_view(array, 4:6))
12-element reshape(::Array{Float64, 3}, 12) with eltype Float64
```
"""
Base.@propagate_inbounds @noconsts function stable_view(
    array::AbstractArray,
    indices...,
)
    if indices isa Tuple{Union{Integer, AbstractRange{<:Integer}, Colon}} &&
       ndims(array) != 1
        array isa Base.ReshapedArray &&
            return stable_view(parent(array), first(indices))
        flat_array = Base.ReshapedArray(array, (length(array),), ())
        return stable_view(flat_array, first(indices))
    end
    converted = Base.to_indices(array, indices)
    @boundscheck checkbounds(array, converted...)
    return converted_view(array, converted)
end

"""
    unchecked_stable_view(array, indices...)

Like [`stable_view`](@ref), but without the bounds check, whose code Julia keeps in the
optimized IR of callers even under `@inbounds`.
"""
@inline function unchecked_stable_view(array::AbstractArray, indices...)
    if indices isa Tuple{Union{Integer, AbstractRange{<:Integer}, Colon}} &&
       ndims(array) != 1
        array isa Base.ReshapedArray &&
            return unchecked_stable_view(parent(array), first(indices))
        flat_array = Base.ReshapedArray(array, (length(array),), ())
        return unchecked_stable_view(flat_array, first(indices))
    end
    return converted_view(array, Base.to_indices(array, indices))
end
@inline converted_view(array, converted) = Base.unsafe_view(
    Base._maybe_reshape_parent(array, Base.index_ndims(converted...)),
    converted...,
)

"""
    linear_index_and_stride(I, array, index, Val(F))

Return a dense array that holds the entries of `array`, along with the linear
index into it of an entry of `array` and the distance between the linear indices
of consecutive entries along dimension `F`. The entry is at index 1 along `F` and
at the Cartesian `index` along the other dimensions; when `F` is `nothing`,
`index` has a coordinate along every dimension and the distance is 1. The `array`
can be dense or a view that indexes every dimension of a dense parent with a unit
range. Integer arithmetic is in type `I`, such as `UInt32` in GPU kernels, where a
64-bit integer operation takes several instructions. When `F` is not `nothing`, the
linear index is an `Int`, with the offset along `F` of any views added after the
conversion.
"""
@inline function linear_index_and_stride(::Type{I}, array, index, ::Val{F}) where {I, F}
    # The offset along F of struct field views (see DataLayouts.property_view) is a constant
    # in kernels, which folds into the immediate offsets of memory accesses when it is added
    # to the Int index (like the offsets of components; see struct_index), so that the fields
    # of a point share one address; added in type I, it could wrap, so each would need its own.
    f_offset = isnothing(F) ? 0 : view_offset(array, Val(F))
    full_index =
        isnothing(F) ? index :
        (
            ntuple(d -> index[d], Val(F - 1))...,
            1 - f_offset,
            ntuple(d -> index[F - 1 + d], Val(length(index) - F + 1))...,
        )
    (dense_array, dense_index) =
        dense_array_and_index(array, unrolled_map(i -> i % I, full_index))
    sizes = unrolled_map(n -> n % I, size(dense_array))
    offset = linear_offset(dense_index, sizes)
    isnothing(F) && return (dense_array, (offset + one(I), one(I)))
    stride = axis_stride(sizes, Val(F))
    # Sign extension is exact (offsets fit in 31 bits; see the CUDA extension's index count).
    return (dense_array, (Int(signed(offset)) + Int(f_offset % I * stride) + 1, stride))
end

const UnitRangeSubArray{A} = SubArray{
    <:Any,
    <:Any,
    A,
    <:Tuple{Vararg{AbstractUnitRange{Int}}},
}

# The offset along dimension d of the views stacked on an array (0 for the array itself).
@inline view_offset(array::UnitRangeSubArray, ::Val{d}) where {d} =
    first(array.indices[d]) - 1 + view_offset(parent(array), Val(d))
@inline view_offset(array, ::Val) = 0

dense_array_and_index(array::DenseArray, index) = (array, index)
dense_array_and_index(array::UnitRangeSubArray, index) = dense_array_and_index(
    parent(array),
    unrolled_map(parent_coordinate, index, array.indices),
)

@inline parent_coordinate(i, ::Base.Slice) = i
@inline parent_coordinate(i, range) = i + (first(range) - 1) % typeof(i)

linear_offset(index::Tuple{Any}, _) = first(index) - one(first(index))
linear_offset(index, sizes) =
    first(index) - one(first(index)) +
    first(sizes) * linear_offset(Base.tail(index), Base.tail(sizes))

axis_stride(sizes, ::Val{1}) = one(first(sizes))
axis_stride(sizes, ::Val{F}) where {F} =
    first(sizes) * axis_stride(Base.tail(sizes), Val(F - 1))

"""
    unionall_type(T)

Return the type `T` with all of its parameters dropped. If the argument is not a
`Type`, its type is used instead.

# Examples

```julia
julia> unionall_type(typeof([1, 2, 3]))
Array

julia> unionall_type((; a = 1, b = 2))
NamedTuple
```
"""
unionall_type(::Type{T}) where {T} = Base.typename(T).wrapper
unionall_type(x) = unionall_type(typeof(x))

"""
    replace_type_parameter(T, P, P′)

Return the type `T` with every parameter that is a subtype of `P` recursively
replaced by `P′`. This is like constructing a value of type `T` and converting
subfields of type `P` to type `P′`, though no constructors are called or compiled.
"""
replace_type_parameter(T, P, P′) = replace_type_parameter(T, Val(Tuple{P, P′}))

# Wrap the two constant types in a Val to guarantee recursive inlining
replace_type_parameter(not_a_type, _) = not_a_type
replace_type_parameter(::Type{<:P}, val::Val{Tuple{P, P′}}) where {P, P′} = P′
replace_type_parameter(::Type{T}, val::Val{Tuple{P, P′}}) where {T, P, P′} =
    isempty(T.parameters) ? T :
    unionall_type(T){
        unrolled_map(Base.Fix2(replace_type_parameter, val), Tuple(T.parameters))...,
    }

"""
    fieldtype_vals(T)

Return a statically inferrable analogue of `Val.(fieldtypes(T))`. Functions of
`Type`s are specialized upon successful constant propagation, but functions of
`Val`s are always specialized, so `fieldtype_vals` can be used in place of
`fieldtypes` to ensure that recursive functions over nested types have inferrable
outputs.
"""
@inline fieldtype_vals(::Type{T}) where {T} =
    ntuple(i -> Val(fieldtype(T, i)), Val(fieldcount(T)))

# :new may be called with uninitialized fields as of JuliaLang/julia#52169, but
# this leads to segfaults or other compiler errors for immutable DataType fields.
# The message is generated, so that no kernel that reaches this has to infer how
# to print a type.
@inline can_alloc_uninitialized(::Tuple{Bool, Val{T}}) where {T <: Type} =
    throw(ArgumentError(unspecified_type_string(Val(T))))
@inline can_alloc_uninitialized((mutable, _)::Tuple{Bool, Val{Type{T}}}) where {T} =
    mutable
@inline can_alloc_uninitialized((mutable, _)::Tuple{Bool, Val{T}}) where {T} =
    if T isa Union{Union, UnionAll}
        throw(ArgumentError("Cannot allocate value of ambiguous type $T"))
    else
        mutable_flags = ntuple(i -> !isconst(T, i), Val(fieldcount(T)))
        flags_and_type_vals = zip(mutable_flags, fieldtype_vals(T))
        mutable || unrolled_all(can_alloc_uninitialized, flags_and_type_vals)
    end

@generated unspecified_type_string(::Val{T}) where {T} = "Cannot allocate unspecified $T"

"""
    new(T, [fields])

Allocate a value of type `T` with the `new` pseudo-function, which can otherwise
only be called from inner constructors.

If provided, the second argument is used to initialize fields of the new value
(unlike the lowered pseudo-function, this does not convert the values to the
`fieldtypes` of `T`). Otherwise, the fields are initialized with arbitrary data,
with special handling of `DataType` fields to avoid errors during compilation.

# Examples

```julia
julia> new(Int)
4889520192

julia> new(Complex{Int}, (1, 2))
1 + 2im

julia> new(@NamedTuple{a::Type{Int}, b::Int, c::Complex{Int}})
(a = Int64, b = 4889520192, c = 6162822528 + 8036417625im)

julia> new(@NamedTuple{a::DataType, b::Int, c::Complex{Int}}, (Int, 1, 1 + 2im))
(a = Int64, b = 1, c = 1 + 2im)
```
"""
@inline new(::Type{T}) where {T} = maybe_nested_new(Val(T))
@eval @inline new(::Type{T}, fields) where {T} = $(Expr(:splatnew, :T, :fields))

# Wrap each type in a Val to guarantee recursive inlining
@inline maybe_nested_new(::Val{Type{T}}) where {T} = T
@eval @inline maybe_nested_new(val::Val{T}) where {T} =
    can_alloc_uninitialized((false, val)) ? $(Expr(:new, :T)) : nested_new(val)

# A Tuple{Type{T}, ...} turns into a Tuple{DataType, ...} when it is allocated;
# a @NamedTuple{_::Type{T}, ...} also turns into a @NamedTuple{_::DataType, ...}
@inline nested_new(::Val{T}) where {T} =
    new(T, unrolled_map(maybe_nested_new, fieldtype_vals(T)))
@inline nested_new(::Val{T}) where {T <: Tuple} =
    unrolled_map(maybe_nested_new, fieldtype_vals(T))
@inline nested_new(::Val{T}) where {names, T <: NamedTuple{names}} =
    NamedTuple{names}(unrolled_map(maybe_nested_new, fieldtype_vals(T)))

# Types as parameters, so that throwing this allocates nothing and compiles in GPU kernels.
struct InferenceError{F, T <: Tuple} <: Exception end
InferenceError(::F, ::Type{T}) where {F, T} = InferenceError{F, T}()
function Base.showerror(io::IO, ::InferenceError{F, T}) where {F, T}
    println(io, "Concrete type of result could not be inferred:\n")
    Base.issingletontype(F) ? InteractiveUtils.code_warntype(io, F.instance, T) :
    print(io, "Function of type $F with arguments of types $T")
end

"""
    is_inferred_type(T)

Return whether `T` either satisfies `isconcretetype` or is a `Type{..}` value (or
the more generic `DataType` value).
"""
@inline is_inferred_type(::Type{T}) where {T} =
    T != Union{} && (isconcretetype(T) || T <: Type)

"""
    return_type(f, T)
    return_type(f, args...)

Return `Core.Compiler.return_type(f, T)`, after checking that the result satisfies
[`is_inferred_type`](@ref) whenever `T` does; otherwise throw an `InferenceError`.
Used in place of `Core.Compiler.return_type` to flag deteriorations in type
inference before they can lead to behavioral changes. When given arguments `args`
instead of their type `T`, this uses `T = typeof(args)`.
"""
@inline return_type(f::F, ::Type{T}) where {F, T} =
    is_inferred_type(T) && !is_inferred_type(Core.Compiler.return_type(f, T)) ?
    throw(InferenceError(f, T)) : Core.Compiler.return_type(f, T)
@inline return_type(f::F, args...) where {F} = return_type(f, typeof(args))

"""
    unsafe_eltype(itr)

Return the element type of `itr`, including un-materialized broadcast expressions,
adapted from `Base.Broadcast.combine_eltypes`. This performs no safety checks, and
it may return non-concrete types (like an empty `Union{}`).
"""
@inline unsafe_eltype(itr) = eltype(itr)
@inline @noconsts unsafe_eltype((; f, args)::Base.Broadcast.Broadcasted) =
    unrolled_any(has_inferred_error, args) ? Union{} :
    Core.Compiler.return_type(f, Tuple{unrolled_map(unsafe_eltype, args)...})

@inline has_inferred_error(itr) = unsafe_eltype(itr) == Union{}

"""
    safe_eltype(itr)

Return the element type of `itr`, including un-materialized broadcast expressions,
adapted from `Base.Broadcast.combine_eltypes`. Throw an error when the result does
not satisfy [`is_inferred_type`](@ref), indicating which part of the expression
first encounters a type instability or an error during inference.
"""
@inline safe_eltype(itr) =
    is_inferred_type(unsafe_eltype(itr)) ? unsafe_eltype(itr) : eltype_error(itr)

eltype_error(itr) = throw(InferenceError(eltype, Tuple{typeof(itr)}))
eltype_error(bc::Base.Broadcast.Broadcasted) =
    has_inferred_error(bc) ?
    bc.f(unrolled_map(new ∘ safe_eltype, bc.args)...) : # f throws runtime error
    throw(InferenceError(bc.f, Tuple{unrolled_map(safe_eltype, bc.args)...}))

"""
    recursive_bottom_eltype(x)

Return the scalar type underlying `x`, found by following `eltype` until it stops
changing. For a nested array of arrays this is the type of the numbers at the
bottom, not the type of the outer element.

```julia
julia> recursive_bottom_eltype([[1.0, 2.0]])
Float64
```
"""
recursive_bottom_eltype(a) =
    a == eltype(a) ? a : recursive_bottom_eltype(eltype(a))

end # module

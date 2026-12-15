import ..Utilities:
    PlusHalf,
    half,
    unionall_type,
    AutoBroadcaster,
    nested_broadcast,
    add_auto_broadcasters

const AllFiniteDifferenceSpace = Union{
    Spaces.FiniteDifferenceSpace,
    Spaces.ExtrudedFiniteDifferenceSpace,
    Spaces.MultiColumnFiniteDifferenceSpace,
}
const AllFaceFiniteDifferenceSpace = Union{
    Spaces.FaceFiniteDifferenceSpace,
    Spaces.FaceExtrudedFiniteDifferenceSpace,
    Spaces.FaceMultiColumnFiniteDifferenceSpace,
}
const AllCenterFiniteDifferenceSpace = Union{
    Spaces.CenterFiniteDifferenceSpace,
    Spaces.CenterExtrudedFiniteDifferenceSpace,
    Spaces.CenterMultiColumnFiniteDifferenceSpace,
}

Topologies.isperiodic(space::AllFiniteDifferenceSpace) =
    Topologies.isperiodic(Spaces.vertical_topology(space))


left_idx(space::AllCenterFiniteDifferenceSpace) =
    left_center_boundary_idx(space)
right_idx(space::AllCenterFiniteDifferenceSpace) =
    right_center_boundary_idx(space)
left_idx(space::AllFaceFiniteDifferenceSpace) = left_face_boundary_idx(space)
right_idx(space::AllFaceFiniteDifferenceSpace) = right_face_boundary_idx(space)

left_center_boundary_idx(space::AllFiniteDifferenceSpace) = 1
right_center_boundary_idx(space::AllFiniteDifferenceSpace) =
    num_levels(Spaces.grid(space), Grids.CellCenter())
left_face_boundary_idx(space::AllFiniteDifferenceSpace) = half
right_face_boundary_idx(space::AllFiniteDifferenceSpace) =
    num_levels(Spaces.grid(space), Grids.CellFace()) - half

# A ColumnGrid reads the local geometry of its full grid (a column view per point is slow).
num_levels(grid, staggering) = size(Grids.local_geometry_data(grid, staggering), 1)
num_levels(grid::Grids.ColumnGrid, staggering) = num_levels(grid.full_grid, staggering)
Base.@propagate_inbounds column_local_geometry(grid, staggering, v) =
    Grids.local_geometry_data(grid, staggering)[v]
Base.@propagate_inbounds column_local_geometry(grid::Grids.ColumnGrid, staggering, v) =
    Grids.local_geometry_data(grid.full_grid, staggering)[CartesianIndex(
        v,
        Grids.full_column_indices(grid.indices)...,
    )]


left_face_boundary_idx(arg) = left_face_boundary_idx(Fields.shared_space(arg))
right_face_boundary_idx(arg) = right_face_boundary_idx(Fields.shared_space(arg))
left_center_boundary_idx(arg) = left_center_boundary_idx(Fields.shared_space(arg))
right_center_boundary_idx(arg) = right_center_boundary_idx(Fields.shared_space(arg))

# This can read the face local geometry of a center space, and vice versa.
Base.@propagate_inbounds Geometry.LocalGeometry(space::AllFiniteDifferenceSpace, idx) =
    column_local_geometry(
        Spaces.grid(space),
        idx isa PlusHalf ? Grids.CellFace() : Grids.CellCenter(),
        level_index(space, idx),
    )

"""
    VerticalBoundaryCondition <: AbstractBoundaryCondition

Supertype for the boundary conditions of the vertical (column)
[`FiniteDifferenceOperator`](@ref)s, e.g. [`SetValue`](@ref) and
[`Extrapolate`](@ref).
"""
abstract type VerticalBoundaryCondition <: AbstractBoundaryCondition end

# x with first as its first field (the bcs of an operator or the value of a condition).
@inline with_first_field(x, first) = unionall_type(typeof(x))(
    first,
    ntuple(n -> getfield(x, n + 1), Val(fieldcount(typeof(x)) - 1))...,
)

Adapt.adapt_structure(to, bc::VerticalBoundaryCondition) =
    hasfield(typeof(bc), :val) ? with_first_field(bc, Adapt.adapt(to, bc.val)) : bc

Base.@propagate_inbounds column(bc::VerticalBoundaryCondition, inds...) =
    hasfield(typeof(bc), :val) && bc.val isa MaybeLazyField ?
    with_first_field(
        bc,
        column(bc.val, Fields.arg_slice_indices(column, bc.val, inds)...),
    ) : bc

has_mutable_registers(bc::VerticalBoundaryCondition) =
    hasfield(typeof(bc), :val) && has_mutable_registers(bc.val)
@inline freeze_registers(bc::VerticalBoundaryCondition) =
    has_mutable_registers(bc) ? with_first_field(bc, freeze_registers(bc.val)) : bc

promote_bc(bc::VerticalBoundaryCondition, ::Type{FT}) where {FT} =
    hasfield(typeof(bc), :val) ? with_first_field(bc, promote_val(bc.val, FT)) : bc

promote_val(val, _) = val
# Plain numbers take the type of the space, but other values (e.g., Duals) are kept.
promote_val(val::Union{Integer, AbstractFloat}, ::Type{FT}) where {FT} = FT(val)
promote_val(val::AbstractArray{<:Union{Integer, AbstractFloat}}, ::Type{FT}) where {FT} =
    map(x -> FT(x), val)

"""
    SetValue(val)

Set the value at the boundary to be `val`, which can also be a function of the type of the
values that it replaces (e.g., `zero`). In the case of gradient operators, this sets the
input value from which the gradient is computed.
"""
struct SetValue{S} <: VerticalBoundaryCondition
    val::S
end

"""
    SetGradient(val)

Set the gradient at the boundary to be `val`. In the case of gradient operators
this sets the output value of the gradient.
"""
struct SetGradient{S} <: VerticalBoundaryCondition
    val::S
end

"""
    SetDivergence(val)

Set the divergence at the boundary to be `val`.
"""
struct SetDivergence{S} <: VerticalBoundaryCondition
    val::S
end

"""
    SetCurl(val)

Set the curl at the boundary to be `val`.
"""
struct SetCurl{S} <: VerticalBoundaryCondition
    val::S
end

"""
    Extrapolate{N}()
    Extrapolate(N = 0)

Evaluate the same stencil as the interior, padding every ghost point that it reaches with
one value extrapolated by a polynomial of order `N` (`0 <= N <= 2`) from the `N + 1`
interior points closest to the boundary. For example, a stencil of
`x[i-3/2], x[i-1/2], x[i+1/2], x[i+3/2]` at the face `i = 3/2` pads `x[0]` with

| N | x[1] | x[2] | x[3] |
|:- |:---- |:---- |:---- |
| 0 | 1    | 0    | 0    |
| 1 | 2    | -1   | 0    |
| 2 | 3    | -3   | 1    |

`N` is reduced to fit the interior points that the stencil reaches: at the face `i = 1/2`,
`N = 2` pads `x[-1] = x[0] = 2 * x[1] - x[2]`.
"""
struct Extrapolate{N} <: VerticalBoundaryCondition
    function Extrapolate{N}() where {N}
        N isa Integer && 0 <= N <= 2 ||
            error("Extrapolate only supports orders 0 <= N <= 2; got N = $N")
        return new{N}()
    end
end
Extrapolate(N::Integer = 0) = Extrapolate{N}()

"""
    Outflow(; order = 0)

The outflow (zero-normal-gradient family) boundary condition,
[`Extrapolate{order}()`](@ref Extrapolate).
"""
Outflow(; order = 0) = Extrapolate{order}()

# The value of every ghost point, extrapolated from the interior points given (outwards from
# the boundary) with the order reduced to fit them. It keeps the type of the inputs
# (AutoBroadcasters for tuple-valued fields), since a Stencil substitutes it for some of its
# values, and a type mismatch would dispatch dynamically.
@inline (::Extrapolate{N})(x₁, x₂) where {N} =
    extrapolate_ghost_value(Val(min(N, 1)), x₁, x₂, x₂)
@inline (::Extrapolate{N})(x₁, x₂, x₃) where {N} =
    extrapolate_ghost_value(Val(min(N, 2)), x₁, x₂, x₃)
@inline extrapolate_ghost_value(::Val{0}, x₁, x₂, x₃) = x₁
@inline extrapolate_ghost_value(::Val{1}, x₁, x₂, x₃) =
    2 * add_auto_broadcasters(x₁) - add_auto_broadcasters(x₂)
# Grouped as 3(x₁ - x₂) + x₃ rather than 3x₁ - 3x₂ + x₃ so that constant data
# is reconstructed exactly
@inline extrapolate_ghost_value(::Val{2}, x₁, x₂, x₃) =
    3 * (add_auto_broadcasters(x₁) - add_auto_broadcasters(x₂)) +
    add_auto_broadcasters(x₃)

"""
    FiniteDifferenceOperator

Supertype of the finite difference operators, which act along the vertical
(column) direction. Subtypes define [`return_space`](@ref) and lower their broadcasts to
pointwise functions of [`Stencil`](@ref)s of their arguments.
"""
abstract type FiniteDifferenceOperator <: AbstractOperator end

@inline function map_bcs(f::F, op) where {F}
    hasfield(typeof(op), :bcs) || return op
    @assert Base.fieldindex(typeof(op), :bcs) == 1
    return with_first_field(op, f(op.bcs))
end

# The boundary conditions bc in bcs for which f(bc) is true.
function filter_bcs(f::F, bcs::NamedTuple) where {F}
    kept = unrolled_filter(name -> f(bcs[name]), keys(bcs))
    return NamedTuple{kept}(unrolled_map(name -> bcs[name], kept))
end

Adapt.adapt_structure(to, op::FiniteDifferenceOperator) =
    map_bcs(bcs -> Adapt.adapt(to, bcs), op)

Base.@propagate_inbounds column(op::FiniteDifferenceOperator, inds...) =
    map_bcs(bcs -> column(bcs, inds...), op)

# Boundary values can be broadcasts over operators with boundary conditions of their own
# (e.g., a SetValue of a stencil expression), whose bcs are mapped and sliced by nested calls.
@drop_recursion_limits map_bcs, Fields.sliced_function
@static if hasfield(Method, :recursion_relation)
    for T in (FiniteDifferenceOperator, VerticalBoundaryCondition)
        which(column, Tuple{T, Vararg{Any}}).recursion_relation = Returns(true)
    end
end

# Boundary values can be register temporaries of a slice loop body (e.g., boundary levels).
has_mutable_registers(op::FiniteDifferenceOperator) =
    hasfield(typeof(op), :bcs) && unrolled_any(has_mutable_registers, op.bcs)
@inline freeze_registers(op::FiniteDifferenceOperator) =
    has_mutable_registers(op) ? map_bcs(bcs -> unrolled_map(freeze_registers, bcs), op) : op

@inline promote_bcs(op::FiniteDifferenceOperator, ::Type{FT}) where {FT} =
    map_bcs(bcs -> unrolled_map(Base.Fix2(promote_bc, FT), bcs), op)

struct StencilStyle <: OperatorStyle end

OperatorStyle(::FiniteDifferenceOperator) = StencilStyle()
slice_operator(::StencilStyle) = column

const StencilBroadcasted{F} = Broadcast.Broadcasted{StencilStyle, <:Any, F}
const StencilOperatorBroadcasted{Op <: FiniteDifferenceOperator} = StencilBroadcasted{Op}

# How an expression reads each of its arguments: at the point it evaluates (Val(false)), or
# at neighboring points (Val(true)), as a Stencil does.
arg_neighbor_reads(bc) = unrolled_map(Returns(Val(false)), bc.args)
reads_neighbor(reads) = !(reads isa Val{false})

# Whether an expression has operators that read their arguments at other points than theirs.
has_stencils(arg) = false
has_stencils(bc::StencilBroadcasted) =
    bc.f isa FiniteDifferenceOperator && !(bc.f isa SetBoundaryOperator) ||
    unrolled_any(has_stencils, bc.args)

# Whether a broadcast passes through its only argument's value (like adjoint), except maybe
# at boundaries; it is read from a cache of that argument, so cached values share a type.
passes_through(_) = false
passes_through(bc::Broadcast.Broadcasted) =
    bc.f isa Union{typeof(adjoint), typeof(add_auto_broadcasters), SetBoundaryOperator}

"""
    recomputable(arg)

Whether an argument read at neighboring points is cheaper to recompute at every read than
to cache (see `stencil_arg`): a [`Stencil`](@ref) (a cached Stencil would take as many
buffer reads per point and more memory), an expression that reads no values but local
geometry (like the rows of most operator matrices; see `MatrixFields`), or a pointwise
expression of at most `MAX_RECOMPUTED_DEPTH` nested broadcasts over constants and
thread-readable `Field`s, without projections that read the local geometry (`ProjectForMul`,
which costs more than a buffer read).
"""
recomputable(arg) =
    !reads_values(typeof(arg)) || recomputable(arg, Val(MAX_RECOMPUTED_DEPTH))
recomputable(_, _) = true
recomputable(field::Field, _) = !DataLayouts.stored_in_registers(Fields.field_values(field))
recomputable(::LazyField, _) = false
recomputable(bc::Fields.PointwiseBroadcasted, ::Val{depth}) where {depth} =
    depth > 0 &&
    !(bc.f isa ProjectForMul) &&
    unrolled_all(arg -> recomputable(arg, Val(depth - 1)), bc.args)
recomputable(bc::StencilOperatorBroadcasted, _) = bc.f isa Stencil
const MAX_RECOMPUTED_DEPTH = 2

# Whether f is true for any type in the tuple type A (like the argument types of a
# broadcast), by a recursion through types, so that the check folds where it is used.
any_type(_, ::Type{Tuple{}}) = false
any_type(f::F, ::Type{A}) where {F, A <: Tuple} =
    f(Base.tuple_type_head(A)) || any_type(f, Base.tuple_type_tail(A))

# Whether an expression of type T reads values other than local geometry.
reads_values(::Type) = false
reads_values(::Type{F}) where {F <: Field} = !(eltype(F) <: Geometry.LocalGeometry)
reads_values(::Type{<:Broadcast.Broadcasted{<:Any, <:Any, <:Any, A}}) where {A} =
    any_type(reads_values, A)

# Whether an argument read at neighboring points is cached when buffers are shared. A Field
# in registers always is, since registers only hold the values at the points of their own
# threads. A lazy expression, or an operator evaluated where it is read, is cached if its
# buffer fits (and fits after the buffers before it; see stencil_arg), and is otherwise
# recomputed at every read (e.g., on very tall columns), while the Fields in registers that
# it reads are cached on their own (see caches_at_neighbors).
is_cached_arg(arg) =
    passes_through(arg) ? is_cached_arg(arg.args[1]) :
    is_cached(arg) && !recomputable(arg) &&
    (arg isa Field || fits_buffers(arg, cached_bytes))

# Whether reading an argument at neighboring points caches any values: its own, or those of
# the arguments of an expression that is recomputed, which are read at neighboring points too.
caches_at_neighbors(arg) =
    is_cached_arg(arg) ||
    arg isa LazyField && unrolled_any(caches_at_neighbors, arg.args)

# A Stencil read at its point is evaluated in its reader's pass, and its reader caches what
# it caches: the reader and such Stencils form a caching group, which takes the place of an
# operator in every caching decision (operators are groups without Stencils).
member(arg) = arg isa StencilBroadcasted && arg.f isa Stencil

caches_args(bc) =
    !has_private_buffers(bc) &&
    unrolled_any(
        identity,
        unrolled_map(bc.args, arg_neighbor_reads(bc)) do arg, reads
            reads_neighbor(reads) ? caches_at_neighbors(arg) :
            member(arg) && caches_args(arg)
        end,
    )

# How each argument of an expression is read where the expression is read with reads (at
# neighboring points if the expression is).
nested_reads(::Val{false}, bc) = arg_neighbor_reads(bc)
nested_reads(::Val{true}, bc) = unrolled_map(Returns(Val(true)), bc.args)

# Whether an operator or caching group is evaluated where its result is read, not over a
# column: with private buffers, if its arguments (a group's Stencils' arguments) have no
# stencils (recomputed per read); otherwise, if it caches no arguments (one that does is
# applied on its own before the pass that reads it, so that its cached arguments are retired
# before the pass allocates any buffers).
is_fused(bc) =
    !has_private_buffers(bc) ? !caches_args(bc) :
    bc isa StencilOperatorBroadcasted ?
    bc.f isa SetBoundaryOperator || !unrolled_any(has_stencils, bc.args) :
    !unrolled_any(arg -> member(arg) && unrolled_any(has_stencils, arg.args), bc.args)

fused_stencil(bc, reads = Val(false)) = Broadcast.Broadcasted(
    bc.style,
    bc.f,
    unrolled_map(operator_arg, bc.args, nested_reads(reads, bc)),
    bc.axes,
)

# An operator argument that is read with reads (see arg_neighbor_reads). An operator or caching group
# read at neighboring points stays lazy even when it caches arguments, so that the pass
# reading it decides whether to cache its result after the buffers before it or to recompute
# it (see stencil_arg and applied_arg). A rebuilt pointwise expression keeps its space, since
# the spaces of a slice's arguments need not be comparable (see Fields.shared_space).
@noconsts function operator_arg(bc::StencilBroadcasted, reads = Val(false))
    reads_neighbor(reads) || member(bc) || is_fused(bc) || return apply_operators(bc)
    bc isa StencilOperatorBroadcasted && return fused_stencil(bc, reads)
    args = unrolled_map(operator_arg, bc.args, nested_reads(reads, bc))
    bc′ = Broadcast.broadcasted(bc.f, args...)
    return Broadcast.Broadcasted(bc′.style, bc′.f, bc′.args, bc.axes)
end

# A pointwise expression over stencil operators is evaluated in one pass, which
# also evaluates the operators that it reads at the same point, as long as at most
# one of them caches its arguments. An operator is instead applied on its own (see
# operator_arg) if it caches arguments when other operators do too.
pointwise_stencil(bc, fuse = Val(num_caching_operators(bc) <= 1)) = Broadcast.Broadcasted(
    bc.style,
    bc.f,
    unrolled_map(bc.args, pass_reads(bc)) do arg, reads
        reads isa Val{:same_pass} ? pointwise_arg(arg, fuse) : operator_arg(arg, reads)
    end,
    bc.axes,
)

# How each argument is read (see arg_neighbor_reads), or Val(:same_pass) if it is evaluated in the
# pass that reads it, as are those that operators read at their points with shared buffers.
pass_reads(bc) = unrolled_map(Returns(Val(:same_pass)), bc.args)
pass_reads(bc::StencilOperatorBroadcasted) =
    has_private_buffers(bc) ? arg_neighbor_reads(bc) :
    unrolled_map(
        reads -> reads isa Val{false} ? Val(:same_pass) : reads,
        arg_neighbor_reads(bc),
    )
@noconsts pointwise_arg(arg, _) = operator_arg(arg)
@noconsts pointwise_arg(bc::StencilBroadcasted, fuse_caching) =
    member(bc) || fuse_caching isa Val{true} || !caches_args(bc) ?
    pointwise_stencil(bc, fuse_caching) : apply_operators(bc)
num_caching_operators(_) = 0
num_caching_operators(bc::StencilBroadcasted) =
    Int(caches_args(bc)) + unrolled_sum(
        unrolled_map(bc.args, pass_reads(bc)) do arg, reads
            reads isa Val{:same_pass} && !member(arg) ? num_caching_operators(arg) : 0
        end,
    )

# On GPUs, every operator in a pass allocates a shared buffer per cached argument, placed
# after the buffers before it (see stencil_args), and an argument that does not fit after
# them is recomputed instead. So a finite difference expression always fits in its scope,
# except for Fields in registers (see is_cached_arg), which fail to compile when they do not.
buffer_bytes(::StencilOperatorBroadcasted) = 0

# Whether a pass over a stencil expression allocates any shared buffer (see
# uses_shared_buffers), following stencil_arg: an argument read at neighboring points is
# cached in a buffer when it caches values that are not kept in registers and its buffer fits
# at the start of the pass's memory (an argument placed after others is allocated only if
# they are), or, when it is recomputed instead, if any of the arguments it reads is; an
# argument applied on its own before it is cached (see applied_arg) allocates the buffers of
# its own pass.
uses_shared_buffers(bc::StencilBroadcasted) = allocates_shared_buffer(bc, Val(false))
allocates_shared_buffer(arg, reads) = false
allocates_shared_buffer(arg::MaybeLazyField, reads) =
    has_private_buffers(arg) || reads_neighbor(reads) && !caches_at_neighbors(arg) ? false :
    reads_neighbor(reads) && passes_through(arg) ?
    allocates_shared_buffer(arg.args[1], reads) :
    reads_neighbor(reads) && is_cached_arg(arg) &&
    (arg isa Field || fits_after(arg, Val(0))) ?
    cached_bytes(arg) > 0 || allocates_shared_buffer(arg, Val(false)) :
    (reads_neighbor(reads) ? arg isa LazyField : arg isa StencilBroadcasted) &&
    unrolled_any(
        identity,
        unrolled_map(allocates_shared_buffer, arg.args, nested_reads(reads, arg)),
    )

# Whether a statement reads Fields that are not in registers at the points of other threads,
# which can have written them in the statements of a slice loop before it: a Field read at
# neighboring points, directly or through an expression recomputed where it is read (a cached
# expression is evaluated at its own points, where its operators read their arguments), or a
# single point that every thread reads, like a level of a column (see reads_shared_points).
# Local geometry is never written in slice loops.
reads_fields_at_neighbors(_, _) = false
reads_fields_at_neighbors(field::Field, reads) =
    reads_neighbor(reads) && !DataLayouts.stored_in_registers(Fields.field_values(field)) &&
    !(eltype(field) <: Geometry.LocalGeometry) ||
    DataLayouts.reads_shared_points(Fields.field_values(field))
reads_fields_at_neighbors(bc::LazyField, reads) =
    reads_fields_at_neighbors(bc.f, reads) || unrolled_any(
        identity,
        unrolled_map(
            reads_fields_at_neighbors,
            bc.args,
            nested_reads(
                reads_neighbor(reads) && is_cached_arg(bc) ? Val(false) : reads,
                bc,
            ),
        ),
    )

# The boundary values of an operator are read by the threads at the boundaries.
reads_fields_at_neighbors(op::FiniteDifferenceOperator, _) =
    hasfield(typeof(op), :bcs) && unrolled_any(op.bcs) do bc
        hasfield(typeof(bc), :val) && reads_fields_at_neighbors(bc.val, Val(true))
    end

@drop_recursion_limits has_stencils, recomputable, is_cached_arg, caches_at_neighbors,
caches_args, is_fused, reads_fields_at_neighbors, nested_reads, operator_arg, fused_stencil,
pointwise_stencil, pointwise_arg, num_caching_operators, uses_shared_buffers,
allocates_shared_buffer, any_type, reads_values

# Value of an argument or boundary value at idx, with newindex to handle
# horizontal and point spaces. Implemented as a generated function for
# StencilBroadcasted, since an unrolled_map over a closure would add two method
# instances per pointwise node (see DataLayouts.slice_every_arg).
Base.@propagate_inbounds @noconsts column_value(arg::MaybeLazyField, space, idx) =
    arg[Broadcast.newindex(arg, level_index(space, idx))]
@noconsts @generated function column_value(bc::StencilBroadcasted, space, idx)
    N = length(bc.parameters[4].parameters)
    return quote
        Base.@_propagate_inbounds_meta
        args = getfield(bc, :args)
        return getfield(bc, :f)(
            Base.Cartesian.@ntuple($N, n -> column_value(getfield(args, n), space, idx))...,
        )
    end
end
Base.@propagate_inbounds @noconsts function column_value(
    bc::StencilOperatorBroadcasted,
    space,
    idx,
)
    space = idx isa PlusHalf ? Spaces.face_space(space) : Spaces.center_space(space)
    return stencil_value(bc.f, space, idx, bc.args...)
end
@inline @noconsts column_value(arg::Union{Ref, Broadcast.Broadcasted}, _, _) =
    add_auto_broadcasters(arg[])
@inline @noconsts column_value(arg::Tuple{Any}, _, _) = add_auto_broadcasters(arg[1])
@inline @noconsts column_value(arg, _, _) = add_auto_broadcasters(arg)

# The values of an operator other than a Stencil are inferred at the first point of a column,
# where they can have other types than in its interior (see stencil_value), as in a pointwise
# broadcast (see Utilities.unsafe_eltype).
function return_eltype(op::FiniteDifferenceOperator, args...)
    space = return_space(op, args...)
    idx = Spaces.staggering(space) isa Spaces.CellFace ? half : 1
    return Core.Compiler.return_type(
        stencil_value,
        Tuple{typeof(op), typeof(space), typeof(idx), map(typeof, args)...},
    )
end

apply_pointwise_operators(::StencilStyle, bc) = apply_stencil(pointwise_stencil(bc))

# An application keeps its stored axes (see Fields.shared_space).
@inline @noconsts apply_operators(bc::StencilOperatorBroadcasted) =
    apply_stencil(fused_stencil(bc))
@noconsts apply_operators!(dest, bc::StencilBroadcasted, finish = Val(true)) =
    apply_stencil!(dest, pointwise_stencil(bc), finish)

@inline function vertical_index(space, index)
    v = isempty(Tuple(index)) ? 1 : index[1]
    return Spaces.staggering(space) isa Spaces.CellFace ? v - half : v
end

# With shared buffers, each argument that an operator reads at neighboring points is cached
# (see cached_arg), unless it is recomputed at every read. All of the arguments that a pass
# caches are live at once, so each one is placed in a buffer after those of the arguments
# before it, starting at the byte offset of the pass. A lazy expression whose buffer does not
# fit after the ones before it is recomputed at every read, and so are the expressions that it
# reads, except for the Fields in registers, which are cached even if they do not fit (see
# DataLayouts.scoped_static_array).
@inline stencil_arg(arg, reads, offset = Val(0)) = arg
@inline stencil_arg(arg::MaybeLazyField, reads, offset = Val(0)) =
    has_private_buffers(arg) || reads_neighbor(reads) && !caches_at_neighbors(arg) ? arg :
    reads_neighbor(reads) && passes_through(arg) ?
    Broadcast.Broadcasted(
        StencilStyle(),
        arg.f,
        (stencil_arg(arg.args[1], reads, offset),),
        arg.axes,
    ) :
    reads_neighbor(reads) && is_cached_arg(arg) &&
    (arg isa Field || fits_after(arg, offset)) ?
    cached_arg(applied_arg(arg, offset), offset) :
    (reads_neighbor(reads) ? arg isa LazyField : arg isa StencilBroadcasted) ?
    Broadcast.Broadcasted(
        arg.style,
        arg.f,
        stencil_args(arg.args, nested_reads(reads, arg), offset),
        arg.axes,
    ) : arg
# Unrolled with the offset accumulated over the arguments (each one is prepared at the offset
# after the buffers of the ones before it), so that inference does not recurse over them. The
# step is a named function, since it is part of the recursion through nested expressions
# (see stencil_arg) whose inference limits are dropped below; a closure cannot be listed.
@inline stencil_args(args::Tuple, reads::Tuple, offset::Val) = unrolled_map(
    last,
    unrolled_accumulate(
        stencil_arg_after,
        unrolled_map(tuple, args, reads);
        init = (offset, nothing),
    ),
)
@inline function stencil_arg_after((offset, _), (arg, reads))
    arg′ = stencil_arg(arg, reads, offset)
    return (add_bytes(offset, shared_buffer_bytes(arg′)), arg′)
end
@inline function fits_after(arg, ::Val{offset}) where {offset}
    limit = DataLayouts.total_buffer_limit(DataLayouts.DataScope(arg))
    return limit == typemax(Int) || offset + cached_bytes(arg) <= limit
end
# An operator that caches arguments, including one inside a pointwise expression, is applied
# into registers before its result is cached, with its pass's buffers at the offset, which
# the result's buffer then retires: only the inputs of operators are in shared memory, and
# one buffer is live along a chain of nested operators (evaluating the operator inline would
# read its cached arguments while writing the buffer, stacking the buffers of nested
# expressions). An operator that caches nothing stays lazy and is evaluated by the pass that
# fills its reader's buffer: applied on its own, it would be evaluated at boundary points that
# only its reader's conditions cover, where its values can be undefined or of another type.
# The same holds for caching groups.
@inline applied_arg(arg, _) = arg
@inline applied_arg(bc::LazyField, offset) =
    caches_args(bc) ? apply_stencil(bc, offset) :
    Broadcast.Broadcasted(
        bc.style,
        bc.f,
        unrolled_map(Base.Fix2(applied_arg, offset), bc.args),
        bc.axes,
    )
@inline applied_arg(bc::StencilOperatorBroadcasted, offset) =
    caches_args(bc) ? apply_stencil(bc, offset) : bc

# A cached expression is evaluated by a pass that starts after its own buffer, so that the
# buffer cannot be overwritten even if the pass caches arguments.
@inline @noconsts function materialize_buffer(
    bc::StencilBroadcasted,
    ::Val{offset} = Val(0),
) where {offset}
    buffer = buffer_similar(destination_template(bc), eltype(bc), Val(offset))
    pass_offset = add_bytes(Val(offset), shared_buffer_bytes(buffer))
    return constant_field(apply_stencil!(buffer, bc, Val(false), pass_offset))
end
@inline register_values(bc::StencilBroadcasted, offset = Val(0)) =
    apply_stencil(bc, offset, Val(false))

# Evaluate a stencil expression over a column into dest, each point on its own thread (in
# rounds of the whole scope where cached reads need every thread; see update_points!). The
# first synchronization publishes the cached values the pass reads (a cached argument's
# reader synchronizes instead), and the last one publishes dest when it is a buffer that a
# later pass may read at other threads' points. Neither retires a buffer: the allocation
# that next overlaps one synchronizes (see the buffer reuse invariant in apply_operator),
# so a pass that caches no arguments into a result in registers has no barriers.
@inline @noconsts function apply_stencil!(dest, bc, finish, offset = Val(0))
    scope = DataLayouts.DataScope(bc)
    space = Fields.shared_space(bc)
    stencil_bc = stencil_arg(bc, Val(false), offset)
    num_caching_operators(bc) > 0 && DataLayouts.synchronize(scope)
    dest_data = Fields.field_values(dest)
    if has_private_buffers(bc)
        # One thread owns the column (as on CPUs): entering update_points!'s loop directly
        # avoids two method instances per expression, each with the whole stencil inlined.
        DataLayouts.scoped_slice_loop(
            DataLayouts.ThisThread(),
            DataLayouts.ThisThread(),
            view,
            StencilPointUpdate(stencil_bc, space),
            DataLayouts.NoMask(),
            Val(true),
            dest_data,
        )
    else
        DataLayouts.update_points!(nothing, dest_data, view) do index
            @noconsts
            @inbounds column_value(stencil_bc, space, vertical_index(space, index))
        end
    end
    finish isa Val{true} &&
        !DataLayouts.stored_in_registers(dest_data) &&
        DataLayouts.synchronize(scope)
    return dest
end

# Evaluate stencil expressions that cache no arguments into Fields in registers, given pairs
# of them. Expressions over columns of one size share a loop over points (see
# apply_stencil!), so that all of their loads are issued together; otherwise, each statement
# would wait for its own loads. The loop of the first Field stores the others at every point
# it visits (a thread without a point only writes its own registers).
@inline function apply_stencils!(pairs)
    isempty(pairs) && return nothing
    size_of(pair) = DataLayouts.inferred_size(Fields.field_values(pair[1]))
    (loop_pairs, other_pairs) =
        unrolled_split(pair -> size_of(pair) == size_of(pairs[1]), pairs)
    datas = unrolled_map(pair -> Fields.field_values(pair[1]), loop_pairs)
    updates = unrolled_map(loop_pairs) do (_, bc)
        StencilPointUpdate(
            stencil_arg(pointwise_stencil(bc), Val(false)),
            Fields.shared_space(bc),
        )
    end
    DataLayouts.update_points!(nothing, datas[1], view) do index
        @noconsts
        unrolled_foreach(Base.tail(updates), Base.tail(datas)) do update, data
            @inline
            (point,) = @inbounds DataLayouts.slice_every_arg(view, index, data)
            @inline update(index, point)
        end
        (; stencil_bc, space) = updates[1]
        @inbounds column_value(stencil_bc, space, vertical_index(space, index))
    end
    return apply_stencils!(other_pairs)
end

# Point update of apply_stencil! (see above); constant propagation would re-infer its body.
struct StencilPointUpdate{B, S}
    stencil_bc::B
    space::S
end
@inline @noconsts function (update::StencilPointUpdate)(index, point)
    (; stencil_bc, space) = update
    @inbounds point[] = column_value(stencil_bc, space, vertical_index(space, index))
    return nothing
end
@inline @noconsts apply_stencil(bc, offset = Val(0), finish = Val(true)) = constant_field(
    apply_stencil!(
        register_similar(destination_template(bc), eltype(bc)),
        bc,
        finish,
        offset,
    ),
)

function assert_no_bcs(op, kwargs)
    length(kwargs) == 0 && return nothing
    error("$op does not accept boundary conditions.")
end

function assert_valid_bcs(op, kwargs, ::Type{ValidBCs}) where {ValidBCs}
    unrolled_foreach(values(kwargs)) do bc
        @assert bc isa ValidBCs "$op only supports boundary conditions:\n\n\t $ValidBCs.\n\n BCs given:\n\n\t $(values(kwargs))"
    end
    return nothing
end

check_staggering(arg, ::Type{S}) where {S} = check_staggering(Fields.shared_space(arg), S)
function check_staggering(space::Union{Nothing, Spaces.AbstractSpace}, ::Type{S}) where {S}
    staggering = Spaces.staggering(space)
    staggering isa S && return true
    throw(DimensionMismatch("Expected $S argument, got $(typeof(staggering))"))
end
check_centers(args...) = unrolled_all(Base.Fix2(check_staggering, Spaces.CellCenter), args)
check_faces(args...) = unrolled_all(Base.Fix2(check_staggering, Spaces.CellFace), args)
# The result space of an operator from faces to centers or from centers to faces.
f2c_space(args...) =
    check_faces(args...) && Spaces.center_space(Fields.shared_space(last(args)))
c2f_space(args...) =
    check_centers(args...) && Spaces.face_space(Fields.shared_space(last(args)))

abstract type InterpolationOperator <: FiniteDifferenceOperator end

"""
    InterpolateF2C()

Interpolate from face to center mesh. No boundary conditions are supported.
"""
struct InterpolateF2C{BCS <: @NamedTuple{}} <: InterpolationOperator
    bcs::BCS
end
function InterpolateF2C(; kwargs...)
    assert_no_bcs("InterpolateF2C", kwargs)
    InterpolateF2C((NamedTuple()))
end

return_space(::InterpolateF2C, arg) = f2c_space(arg)

"""
    I = InterpolateC2F(;boundaries..)
    I.(x)

Interpolate a center-valued field `x` to faces, using the stencil

```math
I(x)[i] = \\frac{1}{2} (x[i+\\tfrac{1}{2}] + x[i-\\tfrac{1}{2}])
```

Supported boundary conditions are [`SetValue(x₀)`](@ref), which sets the boundary face to
`x₀`, and [`Extrapolate`](@ref) (with `I(x)[½] = x[1]` for `Extrapolate(0)`).
"""
struct InterpolateC2F{BCS} <: InterpolationOperator
    bcs::BCS
    function InterpolateC2F(; kwargs...)
        assert_valid_bcs(
            "InterpolateC2F",
            kwargs,
            Union{SetValue, Extrapolate},
        )
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    InterpolateC2F(bcs) = InterpolateC2F(; bcs...)
end

return_space(::InterpolateC2F, arg) = c2f_space(arg)

"""
    B = BottomBiasedC2F(;boundaries)
    B.(x)

Interpolate a center-valued field to a face-valued field from below.

```math
B(x)[i] = x[i-\\tfrac{1}{2}]
```

The only supported boundary condition is [`SetValue(x₀)`](@ref) at the bottom:
``B(x)[\\tfrac{1}{2}] = x_0``.
"""
struct BottomBiasedC2F{BCS} <: InterpolationOperator
    bcs::BCS
    function BottomBiasedC2F(; kwargs...)
        assert_valid_bcs("BottomBiasedC2F", kwargs, SetValue)
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    BottomBiasedC2F(bcs) = BottomBiasedC2F(; bcs...)
end

return_space(::BottomBiasedC2F, arg) = c2f_space(arg)

"""
    B = BottomBiasedF2C(;boundaries)
    B.(x)

Interpolate a face-valued field to a center-valued field from below.

```math
B(x)[i] = x[i-\\tfrac{1}{2}]
```

The only supported boundary condition is [`SetValue(x₀)`](@ref) at the bottom:
``B(x)[1] = x_0``.
"""
struct BottomBiasedF2C{BCS} <: InterpolationOperator
    bcs::BCS
    function BottomBiasedF2C(; kwargs...)
        assert_valid_bcs("BottomBiasedF2C", kwargs, SetValue)
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    BottomBiasedF2C(bcs) = BottomBiasedF2C(; bcs...)
end

return_space(::BottomBiasedF2C, arg) = f2c_space(arg)

"""
    T = TopBiasedC2F(;boundaries)
    T.(x)

Interpolate a center-valued field to a face-valued field from above.

```math
T(x)[i] = x[i+\\tfrac{1}{2}]
```

The only supported boundary condition is [`SetValue(x₀)`](@ref) at the top:
``T(x)[n+\\tfrac{1}{2}] = x_0``.
"""
struct TopBiasedC2F{BCS} <: InterpolationOperator
    bcs::BCS
    function TopBiasedC2F(; kwargs...)
        assert_valid_bcs("TopBiasedC2F", kwargs, SetValue)
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    TopBiasedC2F(bcs) = TopBiasedC2F(; bcs...)
end

return_space(::TopBiasedC2F, arg) = c2f_space(arg)

"""
    T = TopBiasedF2C(;boundaries)
    T.(x)

Interpolate a face-valued field to a center-valued field from above.

```math
T(x)[i] = x[i+\\tfrac{1}{2}]
```

The only supported boundary condition is [`SetValue(x₀)`](@ref) at the top:
``T(x)[n] = x_0``.
"""
struct TopBiasedF2C{BCS} <: InterpolationOperator
    bcs::BCS
    function TopBiasedF2C(; kwargs...)
        assert_valid_bcs("TopBiasedF2C", kwargs, SetValue)
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    TopBiasedF2C(bcs) = TopBiasedF2C(; bcs...)
end

return_space(::TopBiasedF2C, arg) = f2c_space(arg)

abstract type WeightedInterpolationOperator <: InterpolationOperator end

"""
    WI = WeightedInterpolateF2C(; boundaries)
    WI.(w, x)

Interpolate a face-valued field `x` to centers, weighted by a face-valued field
`w`, using the stencil

```math
WI(w, x)[i] = \\frac{
        w[i+\\tfrac{1}{2}] x[i+\\tfrac{1}{2}] +  w[i-\\tfrac{1}{2}] x[i-\\tfrac{1}{2}]
    }{
        w[i+\\tfrac{1}{2}] + w[i-\\tfrac{1}{2}]
    }
```

No boundary conditions are supported.
"""
struct WeightedInterpolateF2C{BCS <: @NamedTuple{}} <:
       WeightedInterpolationOperator
    bcs::BCS
end

function WeightedInterpolateF2C(; kwargs...)
    assert_no_bcs("WeightedInterpolateF2C", kwargs)
    WeightedInterpolateF2C(NamedTuple(kwargs))
end

return_space(::WeightedInterpolateF2C, weight, arg) = f2c_space(weight, arg)

"""
    WI = WeightedInterpolateC2F(; boundaries)
    WI.(w, x)

Interpolate a center-valued field `x` to faces, weighted by a center-valued field
`w`, using the stencil

```math
WI(w, x)[i] = \\frac{
    w[i+\\tfrac{1}{2}] x[i+\\tfrac{1}{2}] +  w[i-\\tfrac{1}{2}] x[i-\\tfrac{1}{2}]
}{
    w[i+\\tfrac{1}{2}] + w[i-\\tfrac{1}{2}]
}
```

Boundary conditions are those of [`InterpolateC2F`](@ref).
"""
struct WeightedInterpolateC2F{BCS} <: WeightedInterpolationOperator
    bcs::BCS
    function WeightedInterpolateC2F(; kwargs...)
        assert_valid_bcs(
            "WeightedInterpolateC2F",
            kwargs,
            Union{SetValue, Extrapolate},
        )
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    WeightedInterpolateC2F(bcs) = WeightedInterpolateC2F(; bcs...)
end

return_space(::WeightedInterpolateC2F, weight, arg) = c2f_space(weight, arg)

"""
    AdvectionOperator

Supertype of the advection operators, e.g. [`UpwindBiasedProductC2F`](@ref) and
[`FCTZalesak`](@ref). Given a face-valued velocity field `v` and a center-valued field `x`,
an advection operator computes at each face `i` a contravariant3 component from
`f(v[i], x[i-3/2], x[i-1/2], x[i+1/2], x[i+3/2])` or
`f(v[i-1], v[i], v[i+1], x[i-3/2], x[i-1/2], x[i+1/2], x[i+3/2])`.

Every face uses the interior stencil. The velocity's face indices are clamped to the
column, and the values of `x` beyond a boundary are padded by its [`Extrapolate`](@ref)
([`Outflow`](@ref)) condition, which is `Extrapolate{0}` by default and the only supported
condition except for the [`SetValue`](@ref) of [`UpwindBiasedProductC2F`](@ref).

!!! note

    The padding continues the field along the third coordinate line, which is not the
    boundary's normal on a terrain-following grid. The flux through the boundary is
    imposed by the enclosing operator.

Subtypes are callable as `(::SomeAdvectionOperator)(v, x⁻⁻, x⁻, x⁺, x⁺⁺, extra_params...)`,
or as `(::SomeAdvectionOperator)(v⁻, v, v⁺, x⁻⁻, x⁻, x⁺, x⁺⁺, extra_params...)` if they
define `Operators.advection_velocity_width(::SomeAdvectionOperator) = Val(:neighboring)`
(the default is `Val(:current)`). The velocities are contravariant3 components, and
`extra_params` are the broadcast arguments after `x` (e.g. `dt`) at the face, passed as
they are (a vector needed in contravariant form, as in [`TVDLimitedFluxC2F`](@ref), must be
given as contravariant data). An operator of several center-valued quantities (e.g.
[`FCTZalesak`](@ref)) takes a field of tuples of them, like `op.(v, tuple.(x, y))`.
[`UpwindBiasedProductC2F`](@ref) is called with the two values `x⁻, x⁺` around each face.
"""
abstract type AdvectionOperator <: FiniteDifferenceOperator end

const default_advection_bcs = (; bottom = Extrapolate(), top = Extrapolate())
advection_bcs(kwargs) =
    isempty(kwargs) ? default_advection_bcs : NamedTuple(kwargs)

# A condition named after neither boundary of the space would be ignored, so it is an error
# (except in the default conditions, which pad any boundary alike).
@inline function assert_valid_advection_bc_names(op::AdvectionOperator, space)
    op.bcs === default_advection_bcs && return nothing
    Topologies.isperiodic(space) && return nothing
    names =
        (Spaces.left_boundary_name(space), Spaces.right_boundary_name(space))
    unrolled_all(in(names), keys(op.bcs)) ||
        error(invalid_advection_bc_names_string(op, Val(names)))
    return nothing
end
@generated invalid_advection_bc_names_string(
    op,
    ::Val{space_names},
) where {
    space_names,
} = "Every boundary condition of $(op.name.name) must be named after a boundary \
     of the space ($(join(space_names, ", "))); \
     got ($(join(fieldnames(fieldtype(op, :bcs)), ", ")))"

function return_space(op::AdvectionOperator, V, arg, extra_params...)
    assert_valid_advection_bc_names(op, axes(V))
    return check_faces(V) && check_centers(arg) &&
           Fields.shared_space_ignoring_staggering((V, arg))
end

advection_velocity_width(::AdvectionOperator) = Val(:current)

"""
    U = UpwindBiasedProductC2F(;boundaries)
    U.(v, x)

Compute the product of the face-valued vector field `v` and a center-valued
field `x` at cell faces by upwinding `x` according to the sign of the 3rd contravariant
component of `v`, as a `Contravariant3Vector`:

```math
U(\\boldsymbol{v},x)[i] = \\begin{cases}
  v^3[i] x[i-\\tfrac{1}{2}]\\boldsymbol{e}_3 \\textrm{, if } v^3[i] > 0 \\\\
  v^3[i] x[i+\\tfrac{1}{2}]\\boldsymbol{e}_3 \\textrm{, if } v^3[i] < 0
  \\end{cases}
```

where ``\\boldsymbol{e}_3`` is the 3rd covariant basis vector.

The following boundary conditions are supported:

  - [`Extrapolate`](@ref) ([`Outflow`](@ref)), the default: the boundary faces are
    ``v^3[i] x_b \\boldsymbol{e}_3``, where ``x_b`` is the value at the center closest
    to the boundary.
  - [`SetValue(x₀)`](@ref): set the value of `x` on the outside of the boundary
    to be `x₀`. On the left boundary the stencil is
    ```math
    U(\\boldsymbol{v},x)[\\tfrac{1}{2}] = \\begin{cases}
      v^3[\\tfrac{1}{2}] x_0 \\boldsymbol{e}_3 \\textrm{, if } v^3[\\tfrac{1}{2}] > 0 \\\\
      v^3[\\tfrac{1}{2}] x[1] \\boldsymbol{e}_3 \\textrm{, if } v^3[\\tfrac{1}{2}] < 0
      \\end{cases}
    ```
"""
struct UpwindBiasedProductC2F{BCS} <: AdvectionOperator
    bcs::BCS
    function UpwindBiasedProductC2F(; kwargs...)
        assert_valid_bcs("UpwindBiasedProductC2F", kwargs, Union{SetValue, Extrapolate})
        bcs = advection_bcs(kwargs)
        new{typeof(bcs)}(bcs)
    end
    UpwindBiasedProductC2F(bcs) = UpwindBiasedProductC2F(; bcs...)
end


"""
    LVL = LinVanLeerC2F(; constraint)
    LVL.(v, x, dt)

Compute the product of the face-valued vector field `v` and a center-valued
field `x` at cell faces using a slope-limited reconstruction of `x`, following
the van Leer class of limiters of [Lin1994](@cite). `dt` is the time step,
which enters the limiter through the local upwind CFL number. Four limiter
`constraint` options are provided:

  - `AlgebraicMean()`: Algebraic mean, which guarantees neither positivity nor
    monotonicity (eq. 2, `avg`).
  - `PositiveDefinite()`: Positive-definite with implicit diffusion based on
    local stencil extrema (eqs. 3b, 3c, 5a, 5b, `posd`).
  - `MonotoneHarmonic()`: Monotonicity-preserving harmonic mean, which implies a
    strong monotonicity constraint (eq. 4, `mono4`).
  - `MonotoneLocalExtrema()`: Monotonicity-preserving, with extrema bounded by
    the edge cells in the stencil (eq. 5, `mono5`).

The implied diffusion is proportional to the local upwind CFL number, and the mismatch
Δ𝜙 = 0 returns the first-order upwind method. The special cases of [Lin1994](@cite), such
as 𝜙_min = 0, are replaced by the local extrema of eqs. (5a, 5b). Boundary conditions are
those of every [`AdvectionOperator`](@ref).
"""
struct LinVanLeerC2F{BCS, C} <: AdvectionOperator
    bcs::BCS
    constraint::C
end
function LinVanLeerC2F(; constraint, kwargs...)
    assert_valid_bcs("LinVanLeerC2F", kwargs, Extrapolate)
    LinVanLeerC2F(advection_bcs(kwargs), constraint)
end

@inline (op::LinVanLeerC2F)(v, a⁻⁻, a⁻, a⁺, a⁺⁺, dt) =
    slope_limited_product(v, a⁻, a⁻⁻, a⁺, a⁺⁺, dt, op.constraint)

"""
    LimiterConstraint

Supertype of the `constraint` options of [`LinVanLeerC2F`](@ref), which select how
the slope of the reconstructed field is limited: [`AlgebraicMean`](@ref),
[`PositiveDefinite`](@ref), [`MonotoneHarmonic`](@ref), [`MonotoneLocalExtrema`](@ref).
"""
abstract type LimiterConstraint end

"""
    AlgebraicMean()

[`LimiterConstraint`](@ref) for [`LinVanLeerC2F`](@ref): the slope is the algebraic
mean of the two one-sided differences, scaled by `1 - |CFL|`. It guarantees neither
positivity nor monotonicity (eq. 2, `avg`, of [Lin1994](@cite)).
"""
struct AlgebraicMean <: LimiterConstraint end

"""
    PositiveDefinite()

[`LimiterConstraint`](@ref) for [`LinVanLeerC2F`](@ref): the mean slope is bounded by
twice the distance from the topmost stencil value to the local minimum and maximum,
which keeps the reconstruction positive with implicit diffusion (eqs. 3b, 3c, 5a, 5b,
`posd`, of [Lin1994](@cite)).
"""
struct PositiveDefinite <: LimiterConstraint end

"""
    MonotoneHarmonic()

[`LimiterConstraint`](@ref) for [`LinVanLeerC2F`](@ref): the slope is the harmonic
mean of the two one-sided differences when they have the same sign and zero
otherwise, a strong monotonicity constraint (eq. 4, `mono4`, of [Lin1994](@cite)).
"""
struct MonotoneHarmonic <: LimiterConstraint end

"""
    MonotoneLocalExtrema()

[`LimiterConstraint`](@ref) for [`LinVanLeerC2F`](@ref): the mean slope is bounded so
that the reconstructed values stay within the minimum and maximum of the three-cell
stencil, preserving monotonicity (eq. 5, `mono5`, of [Lin1994](@cite)).
"""
struct MonotoneLocalExtrema <: LimiterConstraint end

function compute_Δ𝛼_linvanleer(a⁻, a⁰, a⁺, v, dt, ::MonotoneLocalExtrema)
    Δ𝜙_avg = ((a⁰ - a⁻) + (a⁺ - a⁰)) / 2
    min𝜙 = min(a⁻, a⁰, a⁺)
    max𝜙 = max(a⁻, a⁰, a⁺)
    𝛼 = min(abs(Δ𝜙_avg), 2 * (a⁰ - min𝜙), 2 * (max𝜙 - a⁰))
    return sign(Δ𝜙_avg) * 𝛼 * (1 - sign(v) * v * dt)
end

function compute_Δ𝛼_linvanleer(a⁻, a⁰, a⁺, v, dt, ::MonotoneHarmonic)
    Δ𝜙_avg = ((a⁰ - a⁻) + (a⁺ - a⁰)) / 2
    c = sign(v) * v * dt
    if sign(a⁰ - a⁻) == sign(a⁺ - a⁰) && Δ𝜙_avg != 0
        return ((a⁰ - a⁻) * (a⁺ - a⁰)) / (Δ𝜙_avg) * (1 - c)
    else
        return zero(v)
    end
end

function compute_Δ𝛼_linvanleer(a⁻, a⁰, a⁺, v, dt, ::PositiveDefinite)
    Δ𝜙_avg = ((a⁰ - a⁻) + (a⁺ - a⁰)) / 2
    min𝜙 = min(a⁻, a⁰, a⁺)
    max𝜙 = max(a⁻, a⁰, a⁺)
    return sign(Δ𝜙_avg) *
           min(abs(Δ𝜙_avg), 2 * max(a⁺ - min𝜙, zero(a⁺)), 2 * max(max𝜙 - a⁺, zero(a⁺))) *
           (1 - sign(v) * v * dt)
end

function compute_Δ𝛼_linvanleer(a⁻, a⁰, a⁺, v, dt, ::AlgebraicMean)
    return ((a⁰ - a⁻) + (a⁺ - a⁰)) / 2 * (1 - sign(v) * v * dt)
end

function slope_limited_product(v, a⁻, a⁻⁻, a⁺, a⁺⁺, dt, constraint)
    # Following Lin et al. (1994)
    # https://doi.org/10.1175/1520-0493(1994)122<1575:ACOTVL>2.0.CO;2
    if v >= 0
        # Eqn (2,5a,5b,5c)
        Δ𝛼 = compute_Δ𝛼_linvanleer(a⁻⁻, a⁻, a⁺, v, dt, constraint)
        return v * (a⁻ + Δ𝛼 / 2)
    else
        # Eqn (2,5a,5b,5c)
        Δ𝛼 = compute_Δ𝛼_linvanleer(a⁻, a⁺, a⁺⁺, v, dt, constraint)
        return v * (a⁺ - Δ𝛼 / 2)
    end
end

"""
    U = Upwind3rdOrderBiasedProductC2F(;boundaries)
    U.(v, x)

Compute the product of a face-valued vector field `v` and a center-valued field
`x` at cell faces by upwinding `x`, to third order of accuracy, according to `v`:

```math
U(v,x)[i] = \\begin{cases}
  v[i] \\left(-2 x[i-\\tfrac{3}{2}] + 10 x[i-\\tfrac{1}{2}] + 4 x[i+\\tfrac{1}{2}] \\right) / 12  \\textrm{, if } v[i] > 0 \\\\
  v[i] \\left(4 x[i-\\tfrac{1}{2}] + 10 x[i+\\tfrac{1}{2}] -2 x[i+\\tfrac{3}{2}]  \\right) / 12  \\textrm{, if } v[i] < 0
  \\end{cases}
```

This stencil is based on [WickerSkamarock2002](@cite), eq. 4(a).

Boundary conditions are those of every [`AdvectionOperator`](@ref).
"""
struct Upwind3rdOrderBiasedProductC2F{BCS} <: AdvectionOperator
    bcs::BCS
    function Upwind3rdOrderBiasedProductC2F(; kwargs...)
        assert_valid_bcs(
            "Upwind3rdOrderBiasedProductC2F",
            kwargs,
            Extrapolate,
        )
        bcs = advection_bcs(kwargs)
        new{typeof(bcs)}(bcs)
    end
    Upwind3rdOrderBiasedProductC2F(bcs) =
        Upwind3rdOrderBiasedProductC2F(; bcs...)
end

# The linear advection operators are their coefficients times the advected values.
const LinearAdvectionOperator =
    Union{UpwindBiasedProductC2F, Upwind3rdOrderBiasedProductC2F}
@inline (op::LinearAdvectionOperator)(v, a...) =
    unrolled_sum(map(*, upwind_coefficients(op, v), a))
upwind_coefficients(::UpwindBiasedProductC2F, v) = ((v + abs(v)) / 2, (v - abs(v)) / 2)
upwind_coefficients(::Upwind3rdOrderBiasedProductC2F, v) =
    ((-v - abs(v)) / 12, (7v + 3abs(v)) / 12, (7v - 3abs(v)) / 12, (-v + abs(v)) / 12)

# The contravariant3 components of the vectors v.
contravariant3_broadcasted(v) = components_broadcasted(
    Geometry.contravariant3,
    Geometry.Contravariant(),
    v,
    Fields.local_geometry_field(axes(v)),
)

"""
    U = FCTBorisBook()
    U.(v, x)

Correct the flux using the flux-corrected transport formulation by Boris and
Book [BorisBook1973](@cite).

# Arguments

  - `v`: A face-valued vector field.
  - `x`: A center-valued field.

```math
Ac(v,x)[i] =
  s[i] \\max \\left\\{0, \\min \\left[ |v[i] |, s[i] \\left( x[i+\\tfrac{3}{2}] - x[i+\\tfrac{1}{2}]  \\right) ,  s[i] \\left( x[i-\\tfrac{1}{2}] - x[i-\\tfrac{3}{2}]  \\right) \\right] \\right\\},
```

where ``s[i] = +1`` if ``v[i] \\geq 0`` and ``s[i] = -1`` if ``v[i] \\leq 0``,
and ``Ac`` represents the resulting corrected antidiffusive flux. This
formulation is based on [BorisBook1973](@cite), as reported in
[durran2010](@cite) section 5.4.1.

Boundary conditions are those of every [`AdvectionOperator`](@ref); with the default, the
corrected flux is zero at the two faces nearest each boundary.
"""
struct FCTBorisBook{BCS} <: AdvectionOperator
    bcs::BCS
end
function FCTBorisBook(; kwargs...)
    assert_valid_bcs("FCTBorisBook", kwargs, Extrapolate)
    FCTBorisBook(advection_bcs(kwargs))
end

fct_boris_book(v, a⁻⁻, a⁻, a⁺, a⁺⁺) =
    ifelse(
        iszero(v),
        max(v, min(v, a⁺⁺ - a⁺, a⁻ - a⁻⁻)),
        sign(v) *
        max(zero(v), min(abs(v), sign(v) * (a⁺⁺ - a⁺), sign(v) * (a⁻ - a⁻⁻))),
    )

@inline (op::FCTBorisBook)(v, a⁻⁻, a⁻, a⁺, a⁺⁺) =
    fct_boris_book(v, a⁻⁻, a⁻, a⁺, a⁺⁺)

"""
    U = FCTZalesak()
    U.(A, tuple.(Φ, Φᵗᵈ))

Correct the flux using the flux-corrected transport formulation by Zalesak
[zalesak1979fully](@cite).

# Arguments

  - `A`: A face-valued vector field, the antidiffusive flux.
  - `tuple.(Φ, Φᵗᵈ)`: A center-valued field whose elements are 2-tuples of the
    field `Φ` and its transported-diffused value `Φᵗᵈ`.

```math
Φ_j^{n+1} = Φ_j^{td} - (C_{j+\\frac{1}{2}}A_{j+\\frac{1}{2}} - C_{j-\\frac{1}{2}}A_{j-\\frac{1}{2}})
```

This stencil is based on [zalesak1979fully](@cite), as reported in
[durran2010](@cite) section 5.4.2, where ``C`` denotes the corrected
antidiffusive flux.

Boundary conditions are those of every [`AdvectionOperator`](@ref), applied to each of `Φ`
and `Φᵗᵈ`.
"""
struct FCTZalesak{BCS} <: AdvectionOperator
    bcs::BCS
end
function FCTZalesak(; kwargs...)
    assert_valid_bcs("FCTZalesak", kwargs, Extrapolate)
    FCTZalesak(advection_bcs(kwargs))
end

advection_velocity_width(::FCTZalesak) = Val(:neighboring)

@inline function (op::FCTZalesak)(A₋₁, A, A₊₁, x₋₃₂, x₋₁₂, x₊₁₂, x₊₃₂)
    # each stencil value is a 2-tuple of (Φ, Φᵗᵈ)
    (ϕ₋₃₂, ϕ₋₃₂ᵗᵈ) = x₋₃₂
    (ϕ₋₁₂, ϕ₋₁₂ᵗᵈ) = x₋₁₂
    (ϕ₊₁₂, ϕ₊₁₂ᵗᵈ) = x₊₁₂
    (ϕ₊₃₂, ϕ₊₃₂ᵗᵈ) = x₊₃₂
    # 1/dt is in ϕ₋₃₂, ϕ₋₁₂, ϕ₊₁₂, ϕ₊₃₂, ϕ₋₃₂ᵗᵈ, ϕ₋₁₂ᵗᵈ, ϕ₊₁₂ᵗᵈ, ϕ₊₃₂ᵗᵈ

    # 𝒮5.4.2 (1)  Durran (5.32)  Zalesak's cosmetic correction
    # which is usually omitted but used in Durran's textbook
    # implementation of the flux corrected transport method.
    # (Textbook suggests mixed results in 3 reported scenarios)
    A = ifelse(
        max(
            A * (ϕ₊₁₂ᵗᵈ - ϕ₋₁₂ᵗᵈ),
            min(A * (ϕ₊₃₂ᵗᵈ - ϕ₊₁₂ᵗᵈ), A * (ϕ₋₁₂ᵗᵈ - ϕ₋₃₂ᵗᵈ)),
        ) >= 0,
        A,
        zero(A),
    )

    P₋₁₂⁻ = max(0, A) - min(0, A₋₁)
    P₋₁₂⁺ = max(0, A₋₁) - min(0, A)
    P₊₁₂⁻ = max(0, A₊₁) - min(0, A)
    P₊₁₂⁺ = max(0, A) - min(0, A₊₁)

    # 𝒮5.4.2 (2)
    # If flow is nondivergent, ϕᵗᵈ are not needed in the formulae below
    ϕ₋₁₂ᵐᵃˣ = max(ϕ₋₃₂, ϕ₋₁₂, ϕ₊₁₂, ϕ₋₃₂ᵗᵈ, ϕ₋₁₂ᵗᵈ, ϕ₊₁₂ᵗᵈ)
    ϕ₋₁₂ᵐⁱⁿ = min(ϕ₋₃₂, ϕ₋₁₂, ϕ₊₁₂, ϕ₋₃₂ᵗᵈ, ϕ₋₁₂ᵗᵈ, ϕ₊₁₂ᵗᵈ)
    ϕ₊₁₂ᵐᵃˣ = max(ϕ₋₁₂, ϕ₊₁₂, ϕ₊₃₂, ϕ₋₁₂ᵗᵈ, ϕ₊₁₂ᵗᵈ, ϕ₊₃₂ᵗᵈ)
    ϕ₊₁₂ᵐⁱⁿ = min(ϕ₋₁₂, ϕ₊₁₂, ϕ₊₃₂, ϕ₋₁₂ᵗᵈ, ϕ₊₁₂ᵗᵈ, ϕ₊₃₂ᵗᵈ)

    # Zalesak also requires, in equation (5.33) Δx/Δt, which for the
    # reference element we may assume Δζ = 1 between interfaces
    R₋₁₂⁻ = ifelse(P₋₁₂⁻ > 0, min(1, (ϕ₋₁₂ᵗᵈ - ϕ₋₁₂ᵐⁱⁿ) / P₋₁₂⁻), zero(A))
    R₋₁₂⁺ = ifelse(P₋₁₂⁺ > 0, min(1, (ϕ₋₁₂ᵐᵃˣ - ϕ₋₁₂ᵗᵈ) / P₋₁₂⁺), zero(A))
    R₊₁₂⁻ = ifelse(P₊₁₂⁻ > 0, min(1, (ϕ₊₁₂ᵗᵈ - ϕ₊₁₂ᵐⁱⁿ) / P₊₁₂⁻), zero(A))
    R₊₁₂⁺ = ifelse(P₊₁₂⁺ > 0, min(1, (ϕ₊₁₂ᵐᵃˣ - ϕ₊₁₂ᵗᵈ) / P₊₁₂⁺), zero(A))

    A_fct = ifelse(A >= 0, min(R₊₁₂⁺, R₋₁₂⁻), min(R₋₁₂⁺, R₊₁₂⁻)) * A
    return A_fct
end

"""
    AbstractTVDSlopeLimiter

Supertype of the TVD slope limiters of [`TVDLimitedFluxC2F`](@ref), which define the
multiplicative limiter `C(r)` of the slope ratio `r`.
"""
abstract type AbstractTVDSlopeLimiter end


"""
    RZeroLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = 0`, which returns the low-order
flux.
"""
struct RZeroLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::RZeroLimiter) = zero(r)

"""
    RHalfLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = 1/2`.
"""
struct RHalfLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::RHalfLimiter) = one(r) / 2

"""
    RMaxLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = 1`, which returns the high-order
flux.
"""
struct RMaxLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::RMaxLimiter) = one(r)

"""
    MinModLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = max(0, min(1, r))`.
"""
struct MinModLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::MinModLimiter) = max(0, min(1, r))

"""
    KorenLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = max(0, min(2r, (1 + 2r) / 3, 2))`.
"""
struct KorenLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::KorenLimiter) = max(0, min(2r, (1 + 2r) / 3, 2))

"""
    SuperbeeLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = max(0, min(1, r), min(2, r))`.
"""
struct SuperbeeLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::SuperbeeLimiter) = max(0, min(1, r), min(2, r))

"""
    MonotonizedCentralLimiter()

[`AbstractTVDSlopeLimiter`](@ref) with `C(r) = max(0, min(2r, (1 + r) / 2, 2))`.
"""
struct MonotonizedCentralLimiter <: AbstractTVDSlopeLimiter end
limiter_coeff(r, ::MonotonizedCentralLimiter) = max(0, min(2r, (1 + r) / 2, 2))

"""
    U = TVDLimitedFluxC2F(; method)
    U.(𝒜, Φ, 𝓊)

Limit the face-valued antidiffusive flux `𝒜` with a TVD slope limiter `method`,
using the center-valued field `Φ` to compute the slope ratio and the face-valued
velocity `𝓊` to determine the upwind direction.

Following the notation of [durran2010](@cite), `𝒜 = ℱʰ - ℱˡ` is the
antidiffusive flux, where the superscripts h and l denote the high- and
low-order (monotone) fluxes. The TVD limiter adjusts the flux to

```math
F_{j+1/2} = F^{l}_{j+1/2} + C_{j+1/2} (F^{h}_{j+1/2} - F^{l}_{j+1/2}),
```

where ``C_{j+1/2}`` is the multiplicative limiter, a function of the ratio `r`
of the upwind slope of `Φ` to the slope across the cell interface. `C = 1`
recovers the high-order flux and `C = 0` the low-order flux. The operator
returns ``C_{j+1/2} 𝒜_{j+1/2}``.

The `method`s are the subtypes of [`AbstractTVDSlopeLimiter`](@ref). The velocity `𝓊`
must be contravariant data: a `Contravariant3Vector` field, or a field of contravariant3
components (e.g. `Geometry.contravariant3.(u, Fields.local_geometry_field(face_space))`).
Boundary conditions are those of every [`AdvectionOperator`](@ref).
"""
struct TVDLimitedFluxC2F{BCS, M} <: AdvectionOperator
    bcs::BCS
    method::M
end
function TVDLimitedFluxC2F(; method, kwargs...)
    assert_valid_bcs("TVDLimitedFluxC2F", kwargs, Extrapolate)
    TVDLimitedFluxC2F(advection_bcs(kwargs), method)
end

@inline (op::TVDLimitedFluxC2F)(
    A,
    ϕ₋₃₂,
    ϕ₋₁₂,
    ϕ₊₁₂,
    ϕ₊₃₂,
    𝓊::Geometry.Contravariant3Vector,
) = op(A, ϕ₋₃₂, ϕ₋₁₂, ϕ₊₁₂, ϕ₊₃₂, 𝓊.u³)
@inline function (op::TVDLimitedFluxC2F)(A, ϕ₋₃₂, ϕ₋₁₂, ϕ₊₁₂, ϕ₊₃₂, 𝓊)
    Δϕ = ϕ₊₁₂ - ϕ₋₁₂ + eps(typeof(ϕ₋₁₂))
    Δϕ_upwind = ifelse(𝓊 >= 0, ϕ₋₁₂ - ϕ₋₃₂, ϕ₊₃₂ - ϕ₊₁₂)

    # r = 0 for a zero upwind slope, even if Δϕ is zero (ϕ₊₁₂ - ϕ₋₁₂ can be exactly -eps)
    r = ifelse(Δϕ_upwind == 0, zero(Δϕ_upwind), Δϕ_upwind / Δϕ)
    return limiter_coeff(r, op.method) * A
end

abstract type BoundaryOperator <: FiniteDifferenceOperator end

"""
    SetBoundaryOperator(;boundaries...)

Return the argument unchanged, except at each boundary point (face or center, on the
argument's space) with a condition:

  - [`SetValue(val)`](@ref) and [`SetDivergence(val)`](@ref) set the value to `val`.
  - [`SetGradient(val)`](@ref) sets it to `val` projected onto the `Covariant3` axis.
  - [`SetCurl(val)`](@ref) sets it to `val` projected onto the `Contravariant12` axis.
"""
struct SetBoundaryOperator{BCS} <: BoundaryOperator
    bcs::BCS
    function SetBoundaryOperator(; kwargs...)
        assert_valid_bcs(
            "SetBoundaryOperator",
            kwargs,
            ValueFixingBoundaryCondition,
        )
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    SetBoundaryOperator(bcs) = SetBoundaryOperator(; bcs...)
end
# The boundary conditions that fix an operator's value at a boundary.
const ValueFixingBoundaryCondition = Union{SetValue, SetGradient, SetCurl, SetDivergence}

return_space(::SetBoundaryOperator, arg) = Fields.shared_space(arg)


abstract type GradientOperator <: FiniteDifferenceOperator end

"""
    G = GradientF2C(;boundaryname=boundarycondition...)
    G.(x)

Compute the gradient of a face-valued field `x`, returning a center-valued
`Covariant3` vector field, using the stencil:

```math
G(x)[i]^3 = x[i+\\tfrac{1}{2}] - x[i-\\tfrac{1}{2}]
```

The division by ``\\Delta z`` happens in the conversion to a local basis, so the output must
be cast to a `UVector`, `VVector` or `WVector`. Supported boundary conditions:

  - [`SetValue(x₀)`](@ref): the value at the boundary face is `x₀`, e.g.
    ``G(x)[1]^3 = x[1+\\tfrac{1}{2}] - x₀``. Without a condition, it is `x` there.
  - [`SetGradient(v₀)`](@ref): ``G(x)[1] = v₀``, projected onto the covariant 3 axis.
"""
struct GradientF2C{BCS} <: GradientOperator
    bcs::BCS
    function GradientF2C(; kwargs...)
        assert_valid_bcs("GradientF2C", kwargs, Union{SetValue, SetGradient})
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    GradientF2C(bcs) = GradientF2C(; bcs...)
end

return_space(::GradientF2C, arg) = f2c_space(arg)

"""
    G = GradientC2F(;boundaryname=boundarycondition...)
    G.(x)

Compute the gradient of a center-valued field `x`, returning a face-valued
`Covariant3` vector field, using the stencil:

```math
G(x)[i]^3 = x[i+\\tfrac{1}{2}] - x[i-\\tfrac{1}{2}]
```

Supported boundary conditions:

  - [`SetValue(x₀)`](@ref): the value at the boundary is `x₀`, e.g.
    ``G(x)[\\tfrac{1}{2}]^3 = 2 (x[1] - x₀)``.
  - [`SetGradient(v₀)`](@ref): ``G(x)[\\tfrac{1}{2}] = v₀``.

!!! note

    `v₀` is projected onto the covariant 3 axis, so it prescribes
    ``\\partial x / \\partial \\xi^3``. On a terrain-following grid, the normal
    derivative is ``g^{31} \\partial_1 x + g^{32} \\partial_2 x + g^{33} \\partial_3 x``,
    which is zero for ``v₀ = -(g^{31} \\partial_1 x + g^{32} \\partial_2 x) / g^{33}``.
"""
struct GradientC2F{BC} <: GradientOperator
    bcs::BC
    function GradientC2F(; kwargs...)
        assert_valid_bcs("GradientC2F", kwargs, Union{SetValue, SetGradient})
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    GradientC2F(bcs) = GradientC2F(; bcs...)
end

return_space(::GradientC2F, arg) = c2f_space(arg)

abstract type DivergenceOperator <: FiniteDifferenceOperator end

"""
    D = DivergenceF2C(;boundaryname=boundarycondition...)
    D.(v)

Compute the vertical contribution to the divergence of a face-valued field
vector `v`, returning a center-valued scalar field, using the stencil

```math
D(v)[i] = (Jv³[i+\\tfrac{1}{2}] - Jv³[i-\\tfrac{1}{2}]) / J[i]
```

where `Jv³` is the Jacobian multiplied by the third contravariant component of
`v`.

Supported boundary conditions:

  - [`SetValue(v₀)`](@ref): the value at the boundary face is `v₀`, e.g.
    ``D(v)[1] = (Jv³[1+\\tfrac{1}{2}] - Jv³₀) / J[1]``. Without a condition, it is `v`
    there.
  - [`SetDivergence(d₀)`](@ref SetDivergence): ``D(v)[1] = d₀``.
  - [`Extrapolate()`](@ref Extrapolate) ([`Outflow()`](@ref)), deprecated:
    ``D(v)[1] = D(v)[2]``.
"""
struct DivergenceF2C{BCS} <: DivergenceOperator
    bcs::BCS
    function DivergenceF2C(bcs)
        assert_valid_bcs("DivergenceF2C", bcs, Union{SetValue, SetDivergence, Extrapolate})
        new{typeof(NamedTuple(bcs))}(NamedTuple(bcs))
    end
end
function DivergenceF2C(; kwargs...)
    unrolled_any(Base.Fix2(isa, Extrapolate), values(kwargs)) && Base.depwarn(
        "The Extrapolate (Outflow) condition of DivergenceF2C is deprecated",
        :DivergenceF2C,
    )
    return DivergenceF2C(NamedTuple(kwargs))
end

return_space(::DivergenceF2C, arg) = f2c_space(arg)

"""
    D = DivergenceC2F(;boundaryname=boundarycondition...)
    D.(v)

Compute the vertical contribution to the divergence of a center-valued field
vector `v`, returning a face-valued scalar field, using the stencil

```math
D(v)[i] = (Jv³[i+\\tfrac{1}{2}] - Jv³[i-\\tfrac{1}{2}]) / J[i]
```

where `Jv³` is the Jacobian multiplied by the third contravariant component of
`v`.

Supported boundary conditions:

  - [`SetValue(v₀)`](@ref): the value at the boundary is `v₀`, e.g.
    ``D(v)[\\tfrac{1}{2}] = 2 (Jv³[1] - Jv³₀) / J[\\tfrac{1}{2}]``.
  - [`SetDivergence(x)`](@ref): ``D(v)[\\tfrac{1}{2}] = x``.
"""
struct DivergenceC2F{BC} <: DivergenceOperator
    bcs::BC
    function DivergenceC2F(; kwargs...)
        assert_valid_bcs("DivergenceC2F", kwargs, Union{SetValue, SetDivergence})
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    DivergenceC2F(bcs) = DivergenceC2F(; bcs...)
end

return_space(::DivergenceC2F, arg) = c2f_space(arg)

abstract type CurlFiniteDifferenceOperator <: FiniteDifferenceOperator end

"""
    C = CurlC2F(;boundaryname=boundarycondition...)
    C.(v)

Compute the vertical-derivative contribution to the curl of a center-valued
covariant vector field `v` from its components ``v₁`` and ``v₂``, as a face-valued
horizontal contravariant vector field:

```math
\\begin{align*}
C(v)^1 &= -\\frac{1}{J} \\frac{\\partial v_2}{\\partial \\xi^3}  \\\\
C(v)^2 &= \\frac{1}{J} \\frac{\\partial v_1}{\\partial \\xi^3} \\\\
\\end{align*}
```

using the stencils

```math
\\begin{align*}
C(v)[i]^1 &= - \\frac{1}{J[i]} (v₂[i+\\tfrac{1}{2}] - v₂[i-\\tfrac{1}{2}]) \\\\
C(v)[i]^2 &= \\frac{1}{J[i]}  (v₁[i+\\tfrac{1}{2}] - v₁[i-\\tfrac{1}{2}])
\\end{align*}
```

where ``J`` is the Jacobian determinant. Supported boundary conditions:

  - [`SetValue(v₀)`](@ref): the value of ``v`` at the boundary is `v₀`, e.g.
    ```math
    \\begin{align*}
    C(v)[\\tfrac{1}{2}]^1 &= -\\frac{2}{J[\\tfrac{1}{2}]} (v₂[1] - (v₀)₂) \\\\
    C(v)[\\tfrac{1}{2}]^2 &= \\frac{2}{J[\\tfrac{1}{2}]} (v₁[1] - (v₀)₁)
    \\end{align*}
    ```
  - [`SetCurl(v⁰)`](@ref): the curl at the boundary is the contravariant vector `v⁰`.
"""
struct CurlC2F{BC} <: CurlFiniteDifferenceOperator
    bcs::BC
    function CurlC2F(; kwargs...)
        assert_valid_bcs("CurlC2F", kwargs, Union{SetValue, SetCurl})
        new{typeof(NamedTuple(kwargs))}(NamedTuple(kwargs))
    end
    CurlC2F(bcs) = CurlC2F(; bcs...)
end

return_space(::CurlC2F, arg) = c2f_space(arg)

# A linear operator is its coefficients (see coefficient_row) times the values of the
# Stencil of its operand (see operand_stencil), as in its matrix (see FDOperatorMatrix),
# with the conditions that fix its result imposed afterwards. Divergences and curls multiply
# projected operands (see projected_operand). The deprecated Extrapolate conditions of
# DivergenceF2C copy the values next to the boundary centers.
const LinearOperator =
    Union{InterpolationOperator, GradientOperator, DivergenceOperator, CurlC2F}
@noconsts function operator_broadcasted(_, op::LinearOperator, args)
    space = Fields.shared_space(last(args))
    axes = projection_axes(op)
    x = set_boundaries(fixed_bcs(op), last(args))
    x = isnothing(axes) ? x : projected_operand(axes, Fields.local_geometry_field(space), x)
    paddings =
        isnothing(axes) || op isa DivergenceF2C ? op.bcs :
        projected_setvalues(axes, op, space)
    (lg, a...) = row_args(op, space, Base.front(args)...)
    result = stencil_broadcasted(
        linear_value,
        (op,),
        stencil_broadcasted(operand_stencil(op, paddings), x),
        isnothing(axes) ? (one(Spaces.undertype(space)),) : lg,
        a...,
    )
    op isa DivergenceF2C &&
        (result = copied_boundaries(op, result, Spaces.center_space(space)))
    return set_boundaries(result_bcs(op), result)
end
projection_axes(_) = nothing
projection_axes(::DivergenceOperator) = Geometry.Contravariant3Axis()
projection_axes(::CurlC2F) = Geometry.Covariant12Axis()

# The contravariant3 velocity is projected lazily: caching it would let more Stencils share
# compiled code, but it makes fused kernels slower.
@noconsts function operator_broadcasted(_, op::AdvectionOperator, args)
    (v, x) = args
    v³ = contravariant3_broadcasted(v)
    velocity =
        advection_velocity_width(op) isa Val{:neighboring} ?
        stencil_broadcasted(Stencil{-1, 1}(Extrapolate()), v³) : v³
    advected = stencil_broadcasted(operand_stencil(op, op.bcs), x)
    return stencil_broadcasted(
        (op,),
        velocity,
        advected,
        Base.tail(Base.tail(args))...,
    ) do op, v³, x, params...
        @inline
        @noconsts
        v³s = advection_velocity_width(op) isa Val{:neighboring} ? (v³...,) : (v³,)
        xs = (x...,)

        # A velocity component times an advected one, whatever the extra parameters.
        T = typeof(first(v³s) * (op isa FCTZalesak ? first(first(xs)) : first(xs)))
        return Geometry.Contravariant3Vector(1) * convert(T, op(v³s..., xs..., params...))
    end
end

# The coefficients of op times the values x of its Stencil, as in a band matrix product,
# with the adjoints of the values for a gradient (whose rows hold vectors) and of the
# product for a divergence (whose rows hold covectors).
@inline linear_value(op, x, a...) = row_product(coefficient_row(op, a...), x)
@inline linear_value(op::GradientOperator, x, a...) =
    row_product(coefficient_row(op, a...), map(adjoint, x))
@inline linear_value(op::DivergenceOperator, x, a...) =
    adjoint(row_product(coefficient_row(op, a...), x))
@inline row_product(row, x) = +(map(*, row, x)...)

# The arguments of the coefficients of op after args on the operand space space: the local
# geometry of its result space, and the Stencil of its weights, the contravariant3 velocity,
# the Stencil of the Jacobians (0 beyond the SetValue conditions of DivergenceC2F), or a
# Stencil that is false beyond the ends for GradientC2F and CurlC2F with SetValue conditions.
@noconsts row_args(op, space, args...) = (
    Fields.local_geometry_field(coefficient_space(op, space)),
    other_row_args(op, space, args...)...,
)
coefficient_space(_, space) =
    Spaces.staggering(space) isa Spaces.CellCenter ? Spaces.face_space(space) :
    Spaces.center_space(space)
coefficient_space(::SetBoundaryOperator, space) = space
other_row_args(_, _) = ()
@noconsts other_row_args(op::WeightedInterpolationOperator, _, weights) =
    (stencil_broadcasted(operand_stencil(op, op.bcs), weights),)
@noconsts other_row_args(::LinearAdvectionOperator, _, velocity) =
    (contravariant3_broadcasted(velocity),)
@noconsts other_row_args(op::DivergenceOperator, space) = (
    stencil_broadcasted(
        with_first_field(Stencil{-half, half}(Extrapolate()), zeroed_setvalues(op)),
        Fields.local_geometry_field(space).J,
    ),
)
@noconsts other_row_args(op::Union{GradientC2F, CurlC2F}, space) =
    isempty(zeroed_setvalues(op)) ? () :
    (
        stencil_broadcasted(
            Stencil{-half, half}(SetValue(zero)),
            stencil_broadcasted(Returns(true), Fields.local_geometry_field(space)),
        ),
    )

# The SetValue conditions of op with zero values, which pad the Jacobians of DivergenceC2F.
zeroed_setvalues(_) = (;)
zeroed_setvalues(op::Union{GradientC2F, DivergenceC2F, CurlC2F}) =
    map(Returns(SetValue(zero)), filter_bcs(Base.Fix2(isa, SetValue), op.bcs))

# The coefficients of a linear operator op at a point with local geometry lg (or a number of
# its float type) and the values a of its other row_args.
@inline coefficient_row(::Union{BottomBiasedC2F, BottomBiasedF2C}, lg) =
    BandMatrixRow{-half}(one_coefficient(lg))
@inline coefficient_row(::Union{TopBiasedC2F, TopBiasedF2C}, lg) =
    BandMatrixRow{half}(one_coefficient(lg))
@inline coefficient_row(::InterpolationOperator, lg) =
    BidiagonalMatrixRow(one_coefficient(lg), one_coefficient(lg)) / 2
@inline coefficient_row(::WeightedInterpolationOperator, _, w) =
    BidiagonalMatrixRow(w[-half], w[half]) / (w[-half] + w[half])
@inline coefficient_row(::SetBoundaryOperator, lg) = DiagonalMatrixRow(one_coefficient(lg))
@inline coefficient_row(op::LinearAdvectionOperator, _, v³) =
    BandMatrixRow{op isa UpwindBiasedProductC2F ? -half : -half - 1}(
        map(Geometry.Contravariant3Vector, upwind_coefficients(op, v³))...,
    )
@inline function coefficient_row(op::GradientOperator, lg, a...)
    e³ = Geometry.Covariant3Vector(one_coefficient(lg))
    return doubled_at_setvalues(op, BidiagonalMatrixRow(-e³, e³), a...)
end
@inline coefficient_row(op::CurlC2F, lg, a...) =
    doubled_at_setvalues(op, BidiagonalMatrixRow(-εⁱʲ, εⁱʲ) * lg.invJ, a...)
@inline function coefficient_row(op::DivergenceOperator, lg, J)
    J′ = isempty(zeroed_setvalues(op)) ? J : map(j -> ifelse(iszero(j), lg.J, j), J)
    row =
        BidiagonalMatrixRow(
            -Geometry.Covariant3Vector(J′[-half])',
            Geometry.Covariant3Vector(J′[half])',
        ) * lg.invJ
    return doubled_at_setvalues(op, row, J)
end
@inline one_coefficient(lg::Number) = one(lg)
@inline one_coefficient(lg) = one(Geometry.undertype(typeof(lg)))

# A derivative from centers to faces with SetValue conditions has twice its coefficients at
# the boundary faces, half a cell from the closest centers, where the Stencil a is 0 beyond.
@inline doubled_at_setvalues(op, row, a...) =
    isempty(zeroed_setvalues(op)) ? row :
    (2 - (!iszero(a[1][-half]) & !iszero(a[1][half]))) * row

# The Stencil of the operand of a linear or advection operator op, padded by its conditions in
# bcs that are not fixed values of its result or operand (see result_bcs and fixed_bcs), and
# elsewhere by NaNs, or by zeros for a biased interpolation, which is 0 where it reads no value
# in the column (like its matrix product). Extrapolate{0} is the default padding of the
# advected values, so it is left out of their types.
@noconsts operand_stencil(op, bcs) =
    with_first_field(unpadded_stencil(op), filter_bcs(Base.Fix1(pads_operand, op), bcs))
unpadded_stencil(_) = Stencil{-half, half}()
unpadded_stencil(::Union{BottomBiasedC2F, BottomBiasedF2C}) =
    Stencil{-half, -half}(SetValue(zero))
unpadded_stencil(::Union{TopBiasedC2F, TopBiasedF2C}) = Stencil{half, half}(SetValue(zero))
unpadded_stencil(::AdvectionOperator) = Stencil{-half - 1, half + 1}(Extrapolate())
unpadded_stencil(::UpwindBiasedProductC2F) = Stencil{-half, half}(Extrapolate())
unpadded_stencil(::SetBoundaryOperator) = Stencil{0, 0}()
pads_operand(_, _) = false
pads_operand(::AdvectionOperator, bc) = !(bc isa Extrapolate{0})
pads_operand(::InterpolationOperator, bc) = bc isa Extrapolate
pads_operand(::Union{GradientC2F, DivergenceC2F, CurlC2F}, bc) = bc isa SetValue

# The conditions of a linear operator that fix its result, and those that fix its operand.
result_bcs(op) = filter_bcs(op.bcs) do bc
    bc isa Union{SetGradient, SetDivergence, SetCurl} ||
        bc isa SetValue && op isa Union{InterpolationOperator, SetBoundaryOperator}
end
fixed_bcs(_) = (;)
fixed_bcs(op::Union{GradientF2C, DivergenceF2C}) =
    filter_bcs(Base.Fix2(isa, SetValue), op.bcs)

# arg with its values at the boundaries fixed by the conditions bcs.
set_boundaries(bcs, arg) =
    isempty(bcs) ? arg : stencil_broadcasted(SetBoundaryOperator(bcs), arg)

# The values of D on the center space cspace, with the values at the boundary centers where
# op has Extrapolate conditions replaced by the values next to them, or the rows of the matrix
# that replaces them if D is nothing.
@noconsts function copied_boundaries(op, D, cspace)
    copied =
        map(Returns(SetValue(zero)), filter_bcs(Base.Fix2(isa, Extrapolate), op.bcs))
    isempty(copied) && return D
    in_column = stencil_broadcasted(
        with_first_field(Stencil{-1, 1}(Extrapolate()), copied),
        stencil_broadcasted(Returns(true), Fields.local_geometry_field(cspace)),
    )
    isnothing(D) && return stencil_broadcasted(in_column) do m
        @inline
        BandMatrixRow{-1}(m[-1] & !m[1], m[-1] == m[1], !m[-1] & m[1])
    end
    return stencil_broadcasted(
        in_column,
        stencil_broadcasted(Stencil{-1, 1}(Extrapolate()), D),
    ) do m, D
        @inline
        ifelse(m[-1], ifelse(m[1], D[0], D[-1]), D[1])
    end
end

# The Levi-Civita symbol of the horizontal contravariant axes.
const εⁱʲ = Geometry.Tensor(
    SMatrix{2, 2}(0, 1, -1, 0),
    (Geometry.Contravariant12Axis(), Geometry.Contravariant12Axis()),
)

# The SetValue conditions of op on an operand on space (none on a periodic column), with their
# values projected onto axes (see projected_operand) at their boundary faces.
@noconsts function projected_setvalues(axes, op, space)
    Topologies.isperiodic(space) && return (;)
    setvalues = filter_bcs(Base.Fix2(isa, SetValue), op.bcs)
    fspace = Spaces.face_space(space)
    mapped = unrolled_map(keys(setvalues)) do name
        idx =
            name == Spaces.left_boundary_name(fspace) ? left_idx(fspace) : right_idx(fspace)
        lg = Fields.local_geometry_field(Spaces.level(fspace, idx))
        val = setvalues[name].val
        val isa Function && return setvalues[name]
        value = projected_operand(axes, lg, val isa MaybeLazyField ? val : (val,))
        SetValue(value isa MaybeLazyField ? value : only(Base.materialize(value)))
    end
    return NamedTuple{keys(setvalues)}(mapped)
end

"""
    projected_operand(axes, lg, arg)

Return `arg` with its values projected by `Geometry.project_for_mul` onto `axes` (once per
evaluation), reading only the metric that they need from the local geometry field `lg`, or
`arg` itself if no value changes its type, unless `arg` imposes values on a cached argument
with a `SetBoundaryOperator`, which then imposes them once instead of at every read.
"""
@inline function projected_operand(axes, lg, arg)
    et_arg = eltype(Base.Broadcast.broadcastable(arg))
    et_arg == Union{} && return arg
    metric = Geometry.projection_metric(axes, projected_type(et_arg), lg)
    projected_arg =
        isnothing(metric) ?
        Base.Broadcast.broadcasted(Base.Fix2(ProjectForMul(axes), nothing), arg) :
        Base.Broadcast.broadcasted(ProjectForMul(axes), arg, metric)
    imposes_on_cache =
        arg isa Broadcast.Broadcasted && arg.f isa SetBoundaryOperator && is_cached_arg(arg)
    return eltype(projected_arg) == et_arg && !imposes_on_cache ? arg : projected_arg
end

# The type of the values that a projection maps in a value of type T: T, or the type of the
# entries of a row of a matrix field, which products of matrix fields project.
projected_type(::Type{T}) where {T} = T
projected_type(::Type{<:BandMatrixRow{<:Any, <:Any, T}}) where {T} = T

# Projection of every value of an operand, or of every entry of a row of a matrix field.
struct ProjectForMul{A}
    axes::A
end
@inline (f::ProjectForMul)(value, lg) = Geometry.project_for_mul(f.axes, value, lg)
@inline (f::ProjectForMul)(row::BandMatrixRow, lg) = map(value -> f(value, lg), row)

# The boundary names of space and the values at them, checking the names.
@inline function dirichlet_boundary_values(f, space, boundary_values)
    names =
        (Spaces.left_boundary_name(space), Spaces.right_boundary_name(space))
    unrolled_all(in(names), keys(boundary_values)) ||
        error(invalid_dirichlet_names_string(f, Val(keys(boundary_values)), Val(names)))
    (names..., get(boundary_values, names[1], nothing),
        get(boundary_values, names[2], nothing))
end
@generated invalid_dirichlet_names_string(
    f,
    ::Val{bc_names},
    ::Val{space_names},
) where {bc_names, space_names} = "$(nameof(f.instance)): every boundary value \
    must be named after a boundary of the space ($(join(space_names, ", "))); \
    got $(join(filter(!in(space_names), bc_names), ", "))"

# Apply the operator of a Dirichlet helper with a SetValue for each boundary value that is
# not a boundary condition. The divergence and upwind helpers impose conditions on the
# result instead of giving them to the operator (see their docstrings).
dirichlet_helper(f, ::Type{Op}, args...; boundary_values...) where {Op} =
    Base.Broadcast.materialize(dirichlet_broadcasted(f, Op, args...; boundary_values...))
function dirichlet_broadcasted(f, ::Type{Op}, args...; boundary_values...) where {Op}
    (lname, rname, x_bot, x_top) =
        dirichlet_boundary_values(f, axes(last(args)), NamedTuple(boundary_values))
    imposes = Op <: Union{DivergenceC2F, UpwindBiasedProductC2F}
    op_bcs = merge(dirichlet_bc(lname, x_bot, imposes), dirichlet_bc(rname, x_top, imposes))
    result = Base.Broadcast.broadcasted(Op(; op_bcs...), args...)
    imposed_bcs =
        merge(imposed_bc(lname, x_bot, imposes), imposed_bc(rname, x_top, imposes))
    isempty(imposed_bcs) && return result
    return Base.Broadcast.broadcasted(SetBoundaryOperator(; imposed_bcs...), result)
end
dirichlet_bc(name, val, imposes) =
    isnothing(val) || imposes && val isa VerticalBoundaryCondition ? (;) :
    NamedTuple{(name,)}((val isa VerticalBoundaryCondition ? val : SetValue(val),))
imposed_bc(name, val, imposes) =
    imposes && val isa VerticalBoundaryCondition ? NamedTuple{(name,)}((val,)) : (;)

"""
    gradient_c2f_dirichlet(x; <boundary_name> = x₀...)

Return the vertical gradient of the center-valued field `x` at faces, with the
value of `x` prescribed to be `x₀` at each named boundary face: the same as
`GradientC2F(<boundary_name> = SetValue(x₀)...).(x)`, materialized on the face
space.

`x` must have a scalar eltype. Each boundary value may be a number, a `Field` on the
boundary level or on a whole space (read at the boundary), or a lazy broadcast of such
fields. A [`VerticalBoundaryCondition`](@ref) (e.g. a `SetGradient`) is applied as given.
"""
gradient_c2f_dirichlet(x; boundary_values...) =
    dirichlet_helper(gradient_c2f_dirichlet, GradientC2F, x; boundary_values...)

"""
    divergence_c2f_dirichlet(v; <boundary_name> = v₀...)

Return the vertical contribution to the divergence of the center-valued vector
field `v` at faces, with the value of `v` prescribed to be `v₀` at each named
boundary face: the same as `DivergenceC2F(<boundary_name> = SetValue(v₀)...).(v)`,
materialized on the face space.

Each boundary value may be an axis tensor such as `Geometry.WVector(0.0)`, a `Field` of
them on the boundary level or on a whole space (read at the boundary), or a lazy broadcast
of such fields. A [`VerticalBoundaryCondition`](@ref) (e.g. a `SetDivergence`) is imposed
on the result with a [`SetBoundaryOperator`](@ref).
"""
divergence_c2f_dirichlet(v; boundary_values...) =
    dirichlet_helper(divergence_c2f_dirichlet, DivergenceC2F, v; boundary_values...)

"""
    curl_c2f_dirichlet(u; <boundary_name> = u₀...)

Return the vertical-derivative contribution to the curl of the center-valued
covariant vector field `u` at faces, with the value of `u` prescribed to be
`u₀` at each named boundary face: the same as
`CurlC2F(<boundary_name> = SetValue(u₀)...).(u)`, materialized on the face
space.

Each boundary value must have the covariant 1 and 2 components of `eltype(u)` (e.g. a
`Geometry.Covariant12Vector`), and may be an axis tensor, a `Field` of them on the boundary
level or on a whole space (read at the boundary), or a lazy broadcast of such fields. A
[`VerticalBoundaryCondition`](@ref) (e.g. a `SetCurl`) is applied as given.
"""
curl_c2f_dirichlet(u; boundary_values...) =
    dirichlet_helper(curl_c2f_dirichlet, CurlC2F, u; boundary_values...)

"""
    upwind_biased_product_c2f_dirichlet(v, x; <boundary_name> = x₀...)

Return the first-order upwind product of the face-valued vector field `v` and
the center-valued field `x`, with the value of `x` on the outside of each named
boundary prescribed to be `x₀`: the same as
`UpwindBiasedProductC2F(<boundary_name> = SetValue(x₀)...).(v, x)`,
materialized on the face space.

Each boundary value may be a number, a `Field` on the boundary level or on a whole space
(read at the boundary), or a lazy broadcast of such fields. A
[`VerticalBoundaryCondition`](@ref) (e.g. a `SetValue` of the flux) is imposed on the
result with a [`SetBoundaryOperator`](@ref).
"""
upwind_biased_product_c2f_dirichlet(v, x; boundary_values...) = dirichlet_helper(
    upwind_biased_product_c2f_dirichlet,
    UpwindBiasedProductC2F,
    v,
    x;
    boundary_values...,
)

"""
    DirichletOperator{Op}(bcs)

Operator that applies the Dirichlet helper of `Op` (one of [`GradientC2F`](@ref),
[`DivergenceC2F`](@ref), [`CurlC2F`](@ref) or [`UpwindBiasedProductC2F`](@ref)): applying
it with `.` gives the unmaterialized broadcast of [`gradient_c2f_dirichlet`](@ref),
[`divergence_c2f_dirichlet`](@ref), [`curl_c2f_dirichlet`](@ref) or
[`upwind_biased_product_c2f_dirichlet`](@ref), with each `SetValue(x₀)` in `bcs` unwrapped
to its value `x₀` and every other boundary condition passed through as given.

!!! warning

    `DirichletOperator` is only kept for backward compatibility, and it can be removed in
    a future breaking release. The constructors of these operators no longer return it for
    a [`SetValue`](@ref), since the operators have `SetValue` boundary stencils of their
    own.

# Fields

  - `bcs`: `NamedTuple` of boundary values and conditions, keyed by boundary name.
"""
struct DirichletOperator{Op, BCS}
    bcs::BCS
    DirichletOperator{Op}(kwargs) where {Op} = (
        bcs = map(dirichlet_bc_value, NamedTuple(kwargs));
        new{Op, typeof(bcs)}(bcs)
    )
end
dirichlet_bc_value(bc::SetValue) = bc.val
dirichlet_bc_value(bc) = bc

dirichlet_helper_function(::DirichletOperator{GradientC2F}) = gradient_c2f_dirichlet
dirichlet_helper_function(::DirichletOperator{DivergenceC2F}) = divergence_c2f_dirichlet
dirichlet_helper_function(::DirichletOperator{CurlC2F}) = curl_c2f_dirichlet
dirichlet_helper_function(::DirichletOperator{UpwindBiasedProductC2F}) =
    upwind_biased_product_c2f_dirichlet

Base.Broadcast.broadcasted(op::DirichletOperator{Op}, args...) where {Op} =
    dirichlet_broadcasted(dirichlet_helper_function(op), Op, args...; op.bcs...)

"""
    FaceDifferenceF2C()

Finite-difference operator returning, at each cell center, the difference
`ᶠx[k + 1/2] - ᶠx[k - 1/2]` of the scalar or `SVector`-valued face `Fields.Field` `ᶠx`
across the cell, without metric factors or boundary conditions. Applied to an extensive
face flux `JF`, it gives the flux divergence times the cell Jacobian. For a scalar field,
it is the covariant component of [`GradientF2C`](@ref).
"""
struct FaceDifferenceF2C <: FiniteDifferenceOperator end

return_space(::FaceDifferenceF2C, ᶠx) = f2c_space(ᶠx)

@noconsts operator_broadcasted(_, ::FaceDifferenceF2C, (ᶠx,)) =
    stencil_broadcasted(difference, stencil_broadcasted(Stencil{-half, half}(), ᶠx))

# The difference of the two values around a point. On a boundary face, both are the value of
# the boundary cell (constant extrapolation), so it is zero.
@inline difference(x) = x[half] - x[-half]

"""
    CenterDifferenceC2F()

Finite-difference operator returning, at each interior face, the difference
`ᶜx[f + 1/2] - ᶜx[f - 1/2]` of the scalar or `SVector`-valued center `Fields.Field` `ᶜx`
across the face (`0` on boundary faces), without metric factors. For a scalar field, it is
the covariant component of [`GradientC2F`](@ref) with zero `SetGradient` conditions.
"""
struct CenterDifferenceC2F <: FiniteDifferenceOperator end

return_space(::CenterDifferenceC2F, ᶜx) = c2f_space(ᶜx)

@noconsts operator_broadcasted(_, ::CenterDifferenceC2F, (ᶜx,)) =
    stencil_broadcasted(
        difference,
        stencil_broadcasted(Stencil{-half, half}(Extrapolate()), ᶜx),
    )

# These recurse per operator, alternating center and face spaces, which limits would widen.
@drop_recursion_limits column_value, stencil_arg, stencil_args, stencil_arg_after,
applied_arg, cached_arg, materialize_buffer, register_values, apply_stencil!,
shared_buffer_bytes

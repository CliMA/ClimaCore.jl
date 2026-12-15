"""
    Stencil{d, u}([default]; boundary_name = padding...)

Finite difference operator whose value at a point `i` is the
[`BandMatrixRow{d}`](@ref BandMatrixRow) of its argument's values at
`i + d, i + d + 1, …, i + u`, with the value at `i + o` on its diagonal `o` (`row[o]`), so
that a field of them is a band matrix field (e.g., `Stencil{d, u}().(x) .* y` is a product).
Two `Int`s give a result on the argument's staggering, and two `PlusHalf`s a result on the
other staggering. For example, at each face `i`, `Stencil{-half, 1 + half}()` of a center
field `x` holds `x[i - ½], x[i + ½], x[i + 1 + ½]`.

Points beyond an end of the column are padded by the padding named after that end, or by
`default`:

  - [`Extrapolate{N}()`](@ref Extrapolate): one value extrapolated from the stencil's points
    in the column closest to that end, with the order reduced to one less than their number
    if they are fewer than `N + 1`.
  - [`SetValue(v)`](@ref SetValue): `v`, which can be a constant, a `Field` on that boundary
    level or on a whole space (read at that end), a lazy broadcast of such values, or a
    function of the type of the argument's values, like `zero` (the only values of a
    default `SetValue`). The default pads with `NaN`s.

Padding values of another type than the argument's (like `NaN`s for an integer field)
promote every stencil value. Periodic columns have no ends.
"""
struct Stencil{d, u, BCS, D} <: FiniteDifferenceOperator
    bcs::BCS
    default::D
end
function Stencil{d, u}(default = SetValue(nan); bcs...) where {d, u}
    d isa Union{Int, PlusHalf{Int}} && typeof(u) == typeof(d) && d <= u ||
        throw(ArgumentError("Stencil{d, u} needs two Ints or two PlusHalfs with d <= u"))
    default isa Union{Extrapolate, ConstantPadding} ||
        throw(ArgumentError("The default padding of a Stencil cannot have a value"))
    assert_valid_bcs("Stencil", bcs, Union{Extrapolate, SetValue})
    return Stencil{d, u, typeof(NamedTuple(bcs)), typeof(default)}(NamedTuple(bcs), default)
end

with_first_field(op::Stencil{d, u}, bcs) where {d, u} =
    Stencil{d, u, typeof(bcs), typeof(op.default)}(bcs, op.default)

map_bcs(_, op::Stencil{<:Any, <:Any, @NamedTuple{}}) = op

# The conditions of op at the left and right ends of the column of space, or default.
@inline end_bcs(op, space, default) = (
    get(op.bcs, Spaces.left_boundary_name(space), default),
    get(op.bcs, Spaces.right_boundary_name(space), default),
)

# The level of idx in the column of space, the first and last indices of the column on the
# staggering of idx, and whether idx is in the column.
@inline function level_index(space, idx)
    v = idx isa PlusHalf ? idx + half : idx
    return Topologies.isperiodic(space) ? mod1(v, right_center_boundary_idx(space)) : v
end
@inline first_index(space, idx) =
    idx isa PlusHalf ? left_face_boundary_idx(space) : left_center_boundary_idx(space)
@inline last_index(space, idx) =
    idx isa PlusHalf ? right_face_boundary_idx(space) : right_center_boundary_idx(space)
@inline is_valid_column_index(space, idx) =
    Topologies.isperiodic(space) || first_index(space, idx) <= idx <= last_index(space, idx)

# The numbers of the points of a stencil at offsets ld:ud beyond the left and right ends of the
# column (ghost points) at the first and last points, respectively.
@inline function max_ghost_counts(space, idx, ld, ud)
    offset = first_index(space, idx + ld) - first_index(space, idx)
    return (offset - ld, ud + offset)
end

# Whether a padding changes the values of windows that reach m points beyond an end of the
# column.
reaches(_, m) = m > 0
reaches(::Extrapolate{0}, _) = false

# The type of the values of a Stencil of values of type T at the points of space, promoted
# with the types of the values that its paddings impose.
function padded_type(op::Stencil{d, u}, ::Type{T}, space) where {d, u, T}
    Topologies.isperiodic(space) && return T
    (mleft, mright) = max_ghost_counts(space, left_idx(space), d, u)
    (left, right) = end_bcs(op, space, op.default)
    T′ = promote_type(
        T,
        reaches(left, mleft) ? padding_type(left, T, space) : T,
        reaches(right, mright) ? padding_type(right, T, space) : T,
    )
    isconcretetype(T′) || T′ == T ||
        throw(
            ArgumentError(
                "Stencil pads values of type $T with values of another type ($T′)",
            ),
        )
    return T′
end

padding_type(bc, ::Type{T}, space) where {T} = Utilities.return_type(
    padding_value,
    Tuple{typeof(bc), Type{T}, typeof(space), typeof(half), Val{:left}},
)
padding_type(bc::Extrapolate, ::Type{T}, _) where {T} = promote_type(
    Utilities.return_type(bc, Tuple{T, T}),
    Utilities.return_type(bc, Tuple{T, T, T}),
)

const ConstantPadding = SetValue{<:Function}

# NaN in every component of a value of type T, of the first floating-point type in T (found
# by recursion over Vals of field types, which folds), the default padding of a Stencil.
function nan(::Type{T}) where {T}
    FT = float_type(Val(T))
    isnothing(FT) && error("Values padded with NaN must have a floating-point component")
    return zero(T) * FT(NaN)
end
@inline float_type(::Val{T}) where {T} =
    T <: AbstractFloat ? T :
    Base.issingletontype(T) || iszero(fieldcount(T)) ? nothing :
    unrolled_mapreduce(
        float_type,
        (FT1, FT2) -> isnothing(FT1) ? FT2 : FT1,
        Utilities.fieldtype_vals(T),
    )

# Indices beyond the ends are clamped into the column, so that no read branches, and their
# values are replaced by the paddings (m = 0 at compile time on sides never reached).
Base.@propagate_inbounds @noconsts function stencil_value(
    op::Stencil{d, u},
    space,
    idx,
    arg,
) where {d, u}
    w = Int(u - d) + 1
    R = band_matrix_row_type(d, u, padded_type(op, eltype(arg), space))
    periodic = Topologies.isperiodic(space)
    (mleft, mright) = periodic ? (0, 0) : min.(max_ghost_counts(space, idx, d, u), w)
    values = unrolled_map(StaticOneTo(w)) do k
        Base.@_propagate_inbounds_meta
        i = idx + d + (k - 1)
        i =
            k <= mleft || w - k < mright ?
            clamp(i, first_index(space, i), last_index(space, i)) : i
        convert(eltype(R), column_value(arg, space, i))
    end
    periodic && return R(values)
    (left, right, nin) = end_paddings(op, space, idx)
    pads(left) | pads(right) || return R(values)
    pads(right) &&
        (values = reverse(padded(right, reverse(values), nin, space, Val(:right))))
    pads(left) && (values = padded(left, values, nin, space, Val(:left)))
    return R(values)
end

# The paddings of op at the left and right ends of the column of space for the window at idx,
# each with the number n of its ghost points (at most the static m), and the number of points
# of the window in the column. The left end is padded last, so it takes precedence on a column
# too short to separate the ends.
@inline function end_paddings(op::Stencil{d, u}, space, idx) where {d, u}
    w = Int32(Int(u - d) + 1)
    (max_left, max_right) = max_ghost_counts(space, idx, d, u)
    (mleft, mright) = min.((max_left, max_right), Int(w))
    (left, right) = end_bcs(op, space, op.default)
    (below, above) =
        ((idx - first_index(space, idx)) % Int32, (last_index(space, idx) - idx) % Int32)
    nleft = max_left > 0 ? min(max(max_left % Int32 - below, Int32(0)), w) : Int32(0)
    nright = max_right > 0 ? min(max(max_right % Int32 - above, Int32(0)), w) : Int32(0)
    return ((left, nleft, Val(mleft)), (right, nright, Val(mright)), w - nleft - nright)
end

# Whether a padding changes a value of a window, or, if transposed, a coefficient of a row
# (see FDOperatorMatrix). Constant paddings and the transposed Extrapolate{0} are selected
# without branches; most points skip other paddings in one branch, each end in its own.
@inline pads((bc, n, _)::Tuple{Any, Any, Val{m}}, transposed = false) where {m} =
    (reaches(bc, m) || transposed && m > 0) &&
    (bc isa ConstantPadding || transposed && bc isa Extrapolate{0} || n > 0)

# The operator giving the rows of the matrix of a linear operator op (see operator_matrix):
# its coefficients rows, with those of the ghost points of its Stencil folded into the
# points in the column (see transposed), those of the points where its conditions fix its
# operand dropped, and zero where they fix its result.
struct FDOperatorMatrix{O <: FiniteDifferenceOperator} <: FiniteDifferenceOperator
    op::O
end
return_space(::FDOperatorMatrix, rows) = Fields.shared_space(rows)
return_eltype(::FDOperatorMatrix, rows) = eltype(rows)
Base.@propagate_inbounds function stencil_value(matrix::FDOperatorMatrix, space, idx, rows)
    (; op) = matrix
    row = column_value(rows, space, idx)
    Topologies.isperiodic(space) && return row
    (left, right, nin) = end_paddings(operand_stencil(op, op.bcs), space, idx)
    c = row.entries
    c′ = pads(left, true) ? transposed(left, c, nin, space) : c
    c″ = pads(right, true) ? reverse(transposed(right, reverse(c′), nin, space)) : c′
    @inline function fixes(bcs, i)
        (left_bc, right_bc) = end_bcs((; bcs), space, nothing)
        return !isnothing(left_bc) && i == first_index(space, i) ||
               !isnothing(right_bc) && i == last_index(space, i)
    end
    d = first(outer_diagonals(typeof(row)))
    return typeof(row)(
        ntuple(Val(length(c))) do k
            @inline
            drops = fixes(result_bcs(op), idx) || fixes(fixed_bcs(op), idx + d + (k - 1))
            ifelse(drops, zero(c″[k]), c″[k])
        end,
    )
end

# The values from the side end (reversed from the right end) with their first n ghost points
# (at most m) padded by bc, given the number nin of values in the column.
Base.@propagate_inbounds @noconsts function padded(
    (bc, n, m)::Tuple{SetValue, Any, Any},
    values,
    _,
    space,
    side,
)
    face =
        side isa Val{:left} ? left_face_boundary_idx(space) : right_face_boundary_idx(space)
    value = padding_value(bc, eltype(values), space, face, side)
    return with_ghosts(value, values, n, m)
end
@inline @noconsts function padded(
    (bc, n, _)::Tuple{Extrapolate, Any, Val{m}},
    values::NTuple{w},
    nin,
    _...,
) where {w, m}

    # One value for every ghost point, extrapolated from the values in the column after the
    # n ghost points (at most 3 and nin), which are selected before the extrapolation.
    x = ntuple(Val(3)) do i
        @inline
        unrolled_reduce(StaticOneTo(m); init = values[min(1 + i, w)]) do value, n′
            ifelse(n == n′, values[min(n′ + i, w)], value)
        end
    end
    ghost = ifelse(nin >= 3, bc(x...), ifelse(nin >= 2, bc(x[1], x[2]), x[1]))
    return with_ghosts(ghost, values, n, Val(m))
end

# The transpose of a padding: the coefficients of the values from the side end, with those
# of the first n ghost points moved to the values that an extrapolation reads (its order
# reduced to nin - 1), or dropped for a constant (except NaN, which every one takes).
@inline transposed((_, n, m)::Tuple{SetValue, Any, Any}, coefficients, _, _) =
    with_ghosts(zero(eltype(coefficients)), coefficients, n, m)
@inline transposed(
    (_, n, _)::Tuple{SetValue{typeof(nan)}, Any, Any},
    coefficients,
    _,
    _,
) = map(c -> ifelse(n > 0, c + nan(typeof(c)), c), coefficients)
@inline function transposed(
    (bc, n, _)::Tuple{Extrapolate{N}, Any, Val{m}},
    coefficients::NTuple{w},
    nin,
    space,
) where {N, w, m}
    (o, z) = (one(Spaces.undertype(space)), zero(Spaces.undertype(space)))
    weights =
        nin >= 3 ? (bc(o, z, z), bc(z, o, z), bc(z, z, o)) :
        nin >= 2 ? (bc(o, z), bc(z, o), z) : (o, z, z)
    sums = unrolled_accumulate(+, coefficients)
    folded = unrolled_reduce(StaticOneTo(m); init = coefficients) do folded, n′
        ntuple(Val(w)) do k
            @inline
            n′ < k <= n′ + min(N, 2) + 1 ?
            ifelse(n == n′, coefficients[k] + sums[n′] * weights[k - n′], folded[k]) :
            folded[k]
        end
    end
    return with_ghosts(zero(eltype(coefficients)), folded, n, Val(m))
end

# values with their first n ghost points (at most m) replaced by ghost, without branches.
@inline with_ghosts(ghost, values::NTuple{w}, n, ::Val{m}) where {w, m} =
    ntuple(Val(w)) do k
        @inline
        k <= m ? ifelse(k <= n, convert(eltype(values), ghost), values[k]) : values[k]
    end

# The value that bc imposes in place of values of type T at point, at the side end.
Base.@propagate_inbounds padding_value(bc, ::Type{T}, space, point, side) where {T} =
    imposed_value(T, boundary_value(bc.val, space, point, side isa Val{:left}))
padding_value(bc::ConstantPadding, ::Type{T}, _, _, _) where {T} = bc.val(T)

# The value val of a condition at point, at the left end of the column if left and at its
# right end otherwise: a column-wide value is read at that end, and a stencil expression is
# evaluated at its own point at that end.
Base.@propagate_inbounds boundary_value(val, space, point, _) =
    column_value(val, space, point)
Base.@propagate_inbounds boundary_value(val::MaybeLazyField, _, _, left) =
    val[Broadcast.newindex(val, left || iszero(ndims(val)) ? 1 : size(val)[1])]
Base.@propagate_inbounds function boundary_value(val::StencilBroadcasted, _, _, left)
    val_space = Fields.shared_space(val)
    return column_value(val, val_space, left ? left_idx(val_space) : right_idx(val_space))
end

# A value imposed in place of a value of type T. For a tuple-valued T (an AutoBroadcaster),
# as in AutoBroadcaster arithmetic, a value that is not tuple-valued is copied into every
# component, and a tuple-valued one is paired with the components.
@inline imposed_value(::Type, value) = value
@inline imposed_value(::Type{T}, value) where {T <: AutoBroadcaster} =
    nested_broadcast((_, component) -> component, new(T), add_auto_broadcasters(value))

return_space(::Stencil{d}, arg) where {d} =
    !(d isa PlusHalf) ? Fields.shared_space(arg) :
    Spaces.staggering(Fields.shared_space(arg)) isa Spaces.CellCenter ? c2f_space(arg) :
    f2c_space(arg)

return_eltype(op::Stencil{d, u}, arg) where {d, u} =
    band_matrix_row_type(d, u, padded_type(op, eltype(arg), return_space(op, arg)))

arg_neighbor_reads(::StencilOperatorBroadcasted{<:Stencil}) = (Val(true),)

# A broadcast of an operator f, or of a pointwise function f of Stencils (and of arguments
# read at its point), which form one caching group. A pointwise f must not be an operator;
# pass an operator that it needs in a 1-tuple, which is read as a scalar.
@inline @noconsts stencil_broadcasted(f, args...) =
    Broadcast.Broadcasted(StencilStyle(), f, args)

# The value of a SetBoundaryOperator: its argument's value, replaced at each end where it
# has a condition by the condition's value (see Stencil), projected with the local geometry
# at the end for SetGradient and SetCurl. The left end is replaced last, so that it takes
# precedence on a column of one point. An argument that does not allow branching is read at
# every point, as is one that can be read at the ends (see read_at_ends) when only values of
# its type are selected, so that a reader issues the reads of its band together; others are
# only read in the interior, which skips their evaluation at the ends.
Base.@propagate_inbounds @noconsts function stencil_value(
    op::SetBoundaryOperator,
    space,
    idx,
    arg,
)
    Topologies.isperiodic(space) && return column_value(arg, space, idx)
    (left, right) = end_bcs(op, space, nothing)
    at_left = idx == left_idx(space)
    at_right = idx == right_idx(space)
    if !allows_branching(arg) ||
       read_at_ends(arg) && selects(left, arg, space) && selects(right, arg, space)
        value = column_value(arg, space, idx)
        value = imposed_or(right, at_right, value, space, Val(:right), arg)
        return imposed_or(left, at_left, value, space, Val(:left), arg)
    end
    at_left && !isnothing(left) &&
        return end_value(left, eltype(arg), space, Val(:left))
    at_right && !isnothing(right) &&
        return end_value(right, eltype(arg), space, Val(:right))
    return column_value(arg, space, idx)
end

# Whether a SetBoundaryOperator can read arg at the ends without branching: values without
# stencils can, and with private buffers (where it pays off) so can values that read no NaN
# paddings, which some functions reject (as transform does), and values of linear operators,
# which only multiply and add them.
read_at_ends(arg) = !has_stencils(arg) || has_private_buffers(arg) && !reads_nans(arg)
read_at_ends(arg::StencilBroadcasted{typeof(linear_value)}) = has_private_buffers(arg)

# Whether arg may read NaN paddings at the ends, where a Stencil pads by default and a
# SetBoundaryOperator with conditions at both ends replaces its argument.
reads_nans(_) = false
reads_nans(bc::Broadcast.Broadcasted) = unrolled_any(reads_nans, bc.args)
reads_nans(
    bc::StencilBroadcasted{<:Stencil{d, u, BCS, SetValue{typeof(nan)}}},
) where {d, u, BCS} =
    fieldcount(BCS) < 2 || unrolled_any(reads_nans, bc.args)
reads_nans(bc::StencilBroadcasted{<:SetBoundaryOperator}) =
    length(bc.f.bcs) < 2 && reads_nans(bc.args[1])

# Whether bc imposes no value, or a value of the type of the values of arg that is plain (or,
# with private buffers, projected), so that it can be selected without branches.
@inline selects(::Nothing, _, _) = true
@inline selects(bc, arg, space) =
    (bc isa Union{SetValue, SetDivergence} || has_private_buffers(arg)) &&
    Utilities.return_type(
        end_value,
        Tuple{typeof(bc), Type{eltype(arg)}, typeof(space), Val{:left}},
    ) == eltype(arg)

# value, or the value that bc imposes at the side end if at_end, selected without branches
# when bc selects it (see selects).
@inline imposed_or(::Nothing, _, value, _...) = value
Base.@propagate_inbounds function imposed_or(bc, at_end, value, space, side, arg)
    selects(bc, arg, space) ||
        return at_end ? end_value(bc, typeof(value), space, side) : value
    return ifelse(at_end, end_value(bc, typeof(value), space, side), value)
end

# The value that bc imposes at the side end in place of values of type T, converted to T
# where a conversion is defined (other values, like Duals imposed on Float64s or vectors in
# another basis, keep their types).
Base.@propagate_inbounds function end_value(bc, ::Type{T}, space, side) where {T}
    idx = side isa Val{:left} ? left_idx(space) : right_idx(space)
    value = padding_value(SetValue(bc.val), T, space, idx, side)
    axis =
        bc isa SetGradient ? Geometry.Covariant3Axis() :
        bc isa SetCurl ? Geometry.Contravariant12Axis() : nothing
    value =
        isnothing(axis) || bc.val isa Function ? value :
        Geometry.project(axis, value, Geometry.LocalGeometry(space, idx))
    converts = Utilities.return_type(convert, Tuple{Type{T}, typeof(value)}) == T
    return converts ? convert(T, value) : value
end

@drop_recursion_limits stencil_value, padded, padding_value, reads_nans

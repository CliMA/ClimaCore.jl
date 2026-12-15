# The operators with operator matrices that take center values.
const CenterInputOperator = Union{
    Operators.InterpolateC2F,
    Operators.BottomBiasedC2F,
    Operators.TopBiasedC2F,
    Operators.WeightedInterpolateC2F,
    Operators.GradientC2F,
    Operators.DivergenceC2F,
    Operators.CurlC2F,
    Operators.AdvectionOperator,
}

# The matrix of a one-argument operator has no arguments, so it is a lazy operator, which
# takes its space from the other arguments of its broadcast.
struct LazyOneArgFDOperatorMatrix{O} <: AbstractLazyOperator
    op::O
end

replace_lazy_operator(space, op_matrix::LazyOneArgFDOperatorMatrix) =
    op_matrix_rows(op_matrix.op, (), space)

@noconsts Base.Broadcast.broadcasted(op_matrix::FDOperatorMatrix, args...) =
    op_matrix_rows(op_matrix.op, args, axes(last(args)))

# The rows of the matrix that op applies to its last argument after args, on a space of the
# column of that argument (see Operators.FDOperatorMatrix). The rows of DivergenceF2C with
# its deprecated Extrapolate conditions are products of the rows that copy values next to
# its boundary centers and its other rows.
function op_matrix_rows(op, args, space)
    rows = Operators.stencil_broadcasted(
        Operators.coefficient_row,
        (op,),
        Operators.row_args(op, operand_space(op, space), args...)...,
    )
    matrix = Operators.stencil_broadcasted(FDOperatorMatrix(op), rows)
    op isa Operators.DivergenceF2C || return matrix
    copies = Operators.copied_boundaries(op, nothing, Spaces.center_space(space))
    return isnothing(copies) ? matrix : Base.Broadcast.broadcasted(*, copies, matrix)
end
operand_space(_, space) = Spaces.face_space(space)
operand_space(::CenterInputOperator, space) = Spaces.center_space(space)
operand_space(::Operators.SetBoundaryOperator, space) = space

"""
    operator_matrix(op)

Construct a new operator (or operator-like object) that generates the matrix
applied by `op` to its final argument. If `op_matrix = operator_matrix(op)`, the
following identities hold:

  - When `op` takes one argument, `@. op(arg) == @. op_matrix() * arg`.
  - When `op` takes multiple arguments,
    `@. op(args..., arg) == @. op_matrix(args...) * arg`.

A gradient operator matrix has vector-valued entries and a divergence operator matrix has
covector-valued entries, so `@. op_matrix() * arg` is `adjoint.(@. op(arg))` for a
divergence. This is the same as `@. op(arg)` for a scalar result. For a higher-rank tensor
argument, its components are transposed, so it does not fit a destination of the operator's
element type.

When `op` takes one argument, `operator_matrix(op)` is an `AbstractLazyOperator`, whose
space and element type are inferred from the other arguments of its broadcast; otherwise,
it is a `FiniteDifferenceOperator`.

For example, `InterpolateF2C()` on a space with ``n`` cell centers applies an
``n \\times (n + 1)`` bidiagonal matrix:

```math
\\textrm{interp}(arg) = \\begin{bmatrix}
    0.5 &     0.5 &       0 & \\cdots &       0 &       0 &       0 \\\\
      0 &     0.5 &     0.5 & \\cdots &       0 &       0 &       0 \\\\
      0 &       0 &     0.5 & \\cdots &       0 &       0 &       0 \\\\
\\vdots & \\vdots & \\vdots & \\ddots & \\vdots & \\vdots & \\vdots \\\\
      0 &       0 &       0 & \\cdots &     0.5 &     0.5 &       0 \\\\
      0 &       0 &       0 & \\cdots &       0 &     0.5 &     0.5
\\end{bmatrix} * arg
```

The `GradientF2C()` operator applies a similar matrix, but with different
entries:

```math
\\textrm{grad}(arg) = \\begin{bmatrix}
-\\textbf{e}^3 &  \\textbf{e}^3 &              0 & \\cdots &              0 &              0 &             0 \\\\
             0 & -\\textbf{e}^3 &  \\textbf{e}^3 & \\cdots &              0 &              0 &             0 \\\\
             0 &              0 & -\\textbf{e}^3 & \\cdots &              0 &              0 &             0 \\\\
       \\vdots &        \\vdots &        \\vdots & \\ddots &        \\vdots &        \\vdots &       \\vdots \\\\
             0 &              0 &              0 & \\cdots & -\\textbf{e}^3 &  \\textbf{e}^3 &             0 \\\\
             0 &              0 &              0 & \\cdots &              0 & -\\textbf{e}^3 & \\textbf{e}^3
\\end{bmatrix} * arg
```

The unit vector ``\\textbf{e}^3``, which can also be thought of as the
differential along the third coordinate axis (``\\textrm{d}\\xi^3``), is
implemented as a `Geometry.Covariant3Vector(1)`.

When nonzero boundary conditions make `op` affine (e.g. a nonzero `SetGradient`),
`operator_matrix(op)` prints a warning and zeros them out. When `op` is nonlinear,
`operator_matrix(op)` throws an error.
"""
function operator_matrix(op::Operators.AbstractOperator)
    op isa Union{
        Operators.LinearOperator,
        Operators.SetBoundaryOperator,
        Operators.UpwindBiasedProductC2F,
        Operators.Upwind3rdOrderBiasedProductC2F,
    } || error(
        op isa Operators.AdvectionOperator ?
        "$(typeof(op).name.name) applies a nonlinear transformation to its argument \
         (in its interior stencil or through a boundary condition), so it cannot be \
         represented by a matrix" :
        "operator_matrix has not been defined for $(typeof(op).name.name)",
    )

    # Values are compared without AutoBroadcasters, whose != is elementwise.
    unrolled_any(op.bcs) do bc
        bc isa Operators.ValueFixingBoundaryCondition && bc.val !== zero &&
            (
                bc.val isa Union{Function, Fields.MaybeLazyField} ||
                drop_auto_broadcasters(bc.val) !=
                drop_auto_broadcasters(zero(add_auto_broadcasters(bc.val)))
            )
    end &&
        @warn "$(typeof(op).name.name) applies an affine transformation because of the \
               boundary conditions it has been assigned; in order to be represented by \
               an operator matrix, it must be converted into a linear operator, so its \
               boundary conditions will be zeroed out"
    linear_op = Operators.map_bcs(op) do bcs
        map(bcs) do bc
            bc isa Operators.ValueFixingBoundaryCondition ?
            Operators.with_first_field(bc, zero) : bc
        end
    end
    return op isa
           Union{Operators.WeightedInterpolationOperator, Operators.AdvectionOperator} ?
           FDOperatorMatrix(linear_op) : LazyOneArgFDOperatorMatrix(linear_op)
end

# Additional aliases for CenterToFace or FaceToCenter matrix rows
"""
    LowerDiagonalMatrixRow{T}
    LowerDiagonalMatrixRow(entry)

Alias for `BandMatrixRow{-1 + half, 1, T}`: a row of a [`BandMatrixRow`](@ref) matrix
field with a single entry on the diagonal `-1/2`. Together with
`UpperDiagonalMatrixRow`, it is used for the one-sided rows of center-to-face and
face-to-center operator matrices, e.g. the rows generated by
[`operator_matrix`](@ref) for the biased interpolation operators.
"""
const LowerDiagonalMatrixRow = BandMatrixRow{-1 + half, 1}    # -0.5

"""
    UpperDiagonalMatrixRow{T}
    UpperDiagonalMatrixRow(entry)

Alias for `BandMatrixRow{half, 1, T}`: a row of a [`BandMatrixRow`](@ref) matrix
field with a single entry on the diagonal `+1/2`. Together with
`LowerDiagonalMatrixRow`, it is used for the one-sided rows of center-to-face and
face-to-center operator matrices, e.g. the rows generated by
[`operator_matrix`](@ref) for the biased interpolation operators.
"""
const UpperDiagonalMatrixRow = BandMatrixRow{half, 1}         #  0.5

const LowerTridiagonalMatrixRow = BandMatrixRow{-2 + half, 3} # -1.5, -0.5, 0.5
const UpperTridiagonalMatrixRow = BandMatrixRow{-1 + half, 3} # -0.5,  0.5, 1.5

"""
    MultiplyColumnwiseBandMatrixField()

Operator that multiplies a `ColumnwiseBandMatrixField` by another `Field`, i.e.,
matrix-vector or matrix-matrix multiplication, in each column.

With ``ld_1, ud_1`` and ``ld_2, ud_2`` the outer diagonals of ``M_1`` and ``M_2``, and
``M[i][d]`` the entry of the `BandMatrixRow` ``M[i]`` on the diagonal ``d``,

```math
\\begin{gather*}
(M_1 * V)[i] = \\sum_{d = ld_1}^{ud_1} M_1[i][d] * V[i + d], \\\\[0.5em]
(M_1 * M_2)[i][d_{prod}] =
    \\sum_{
        d\\ =\\ \\text{max}(ld_1, d_{prod} - ud_2)
    }^{\\text{min}(ud_1, d_{prod} - ld_2)}
    M_1[i][d] * M_2[i + d][d_{prod} - d], \\quad
    ld_1 + ld_2 \\leq d_{prod} \\leq ud_1 + ud_2.
\\end{gather*}
```

Terms with an index ``i + d`` outside of the column are zero, whatever the entries of
``M_1`` that multiply them, and so are the entries of ``M_1 * M_2`` in columns outside of
the matrix.
"""
struct MultiplyColumnwiseBandMatrixField <: Operators.FiniteDifferenceOperator end

# The message is built at generation time, since GPU kernels cannot build strings.
@generated invalid_matrix_eltype_error(::Type{T}) where {T} =
    :(error($("The first argument of MultiplyColumnwiseBandMatrixField must have \
               elements of type BandMatrixRow, but the given argument has $T")))

# A product is on the staggering of matrix1, over the larger of the spaces of its arguments
# (e.g., a matrix on one column multiplies every column of an extruded field). A matrix band
# with half-integer offsets maps values from the other staggering.
@noconsts function Operators.return_space(::MultiplyColumnwiseBandMatrixField, matrix1, arg)
    eltype(matrix1) <: BandMatrixRow || invalid_matrix_eltype_error(eltype(matrix1))
    space1 = Fields.shared_space(matrix1)
    staggering = Spaces.staggering(space1)
    isnothing(staggering) && return space1
    staggers = first(outer_diagonals(eltype(matrix1))) isa PlusHalf
    arg_staggering =
        staggers == (staggering isa Spaces.CellCenter) ? Spaces.CellFace : Spaces.CellCenter
    Operators.check_staggering(arg, arg_staggering)
    space2 = Fields.staggered_like(Fields.shared_space(arg), space1)
    return Spaces.maybe_issubspace(space1, space2) ? space2 : space1
end

# The values of a product (see its stencil_value), without inferring the values of its
# arguments, which GPU kernels infer again for their own types.
function Operators.return_eltype(::MultiplyColumnwiseBandMatrixField, matrix1, arg)
    (T1, T2) = (eltype(matrix1), eltype(arg))
    T1 <: BandMatrixRow || invalid_matrix_eltype_error(T1)
    T2 <: BandMatrixRow || return return_type(*, Tuple{eltype(T1), T2})
    (ld1, ud1) = outer_diagonals(T1)
    (ld2, ud2) = outer_diagonals(T2)
    T = return_type(*, Tuple{eltype(T1), eltype(T2)})
    return band_matrix_row_type(ld1 + ld2, ud1 + ud2, T)
end

# Rows read only their own row of matrix1, and the second argument at fixed offsets without
# branches (only at their own point if matrix1 is diagonal).
Operators.arg_neighbor_reads(
    bc::Operators.StencilOperatorBroadcasted{MultiplyColumnwiseBandMatrixField},
) = (Val(false), eltype(bc.args[1]) <: DiagonalMatrixRow ? Val(false) : Val(true))

# Every row of a product spans the full bands of its factors, with zeros outside of the
# matrices. Each entry of the row of matrix1 multiplies the value of the second argument at
# its offset (a row of matrix2 for a matrix product), read without branches. Products at
# offsets outside the column are zeroed afterwards, since matrix1 can have NaNs there.
Base.@propagate_inbounds @noconsts function Operators.stencil_value(
    ::MultiplyColumnwiseBandMatrixField,
    space,
    idx,
    matrix1,
    arg,
)
    row1 = Operators.column_value(matrix1, space, idx)
    (ld1, ud1) = outer_diagonals(eltype(matrix1))
    values = Operators.stencil_value(
        Operators.Stencil{ld1, ud1}(Operators.Extrapolate()),
        space,
        idx,
        arg,
    )
    eltype(arg) <: BandMatrixRow ||
        return unrolled_sum((ld1:ud1...,); init = zero(row1[ld1] * values[ld1])) do d
            Base.@_propagate_inbounds_meta
            term = row1[d] * values[d]
            ifelse(Operators.is_valid_column_index(space, idx + d), term, zero(term))
        end
    (ld2, ud2) = outer_diagonals(eltype(arg))
    zero_value = zero(return_type(*, Tuple{eltype(eltype(matrix1)), eltype(eltype(arg))}))
    prod_entries = unrolled_map(((ld1 + ld2):(ud1 + ud2)...,)) do prod_d
        Base.@_propagate_inbounds_meta
        prod_entry = zero_value
        for d in max(ld1, prod_d - ud2):min(ud1, prod_d - ld2)
            term = row1[d] * values[d][prod_d - d]
            prod_entry +=
                ifelse(Operators.is_valid_column_index(space, idx + d), term, zero(term))
        end
        ifelse(Operators.is_valid_column_index(space, idx + prod_d), prod_entry, zero_value)
    end
    return BandMatrixRow{ld1 + ld2}(prod_entries...)
end

using Test
import ClimaComms
import ClimaCore: DataLayouts
ClimaComms.@import_required_backends

# Regression tests for the broadcast argument traversal functions layout_args,
# equal_layout_shapes, and f_dim, which are called from GPU kernels. Their
# implementations must not trigger inference's recursion-widening heuristics,
# since widened code requires dynamic dispatch and heap allocation, neither of
# which can be compiled for GPUs. The heuristics are only triggered during GPU
# compilation of wide or complexly typed broadcast expressions, like the
# parameterization broadcasts in ClimaAtmos (CPU inference checks like JET do
# not detect them, even for the argument tuples that break GPU compilation), so
# the wide broadcasts below are materialized at the original failure's scale
# and this file is run in a 1-GPU Buildkite job. The implementation pattern
# itself is guarded by the "Kernel-reachable unrolled functions" test in
# test/aqua.jl.

device = ClimaComms.device()
context = ClimaComms.context(device)
ClimaComms.init(context)

# Structural test: what matters is the diversity of layout types in the
# argument tuples, not the float width, so this stays at a single precision
# (cf. `unit_scopes.jl`). The FT/CT pair supplies the heterogeneity.
FT = Float64
CT = Complex{FT}
A = ClimaComms.array_type(device){FT}
(Nv, Nij, Nh) = (4, 3, 5)

new_data(::Type{T} = FT) where {T} =
    DataLayouts.VIJFH{T, Nv, Nij, Nij, nothing}(A, Nh)
new_point_data(::Type{T} = FT) where {T} = DataLayouts.DataF{T}(A)

@testset "broadcast arg traversal" begin
    wide_args = (
        ntuple(_ -> new_data(), 8)...,
        new_point_data(),
        FT(1),
        Base.broadcasted(*, new_point_data(), new_data()),
        ntuple(_ -> new_data(), 8)...,
    )
    wide_bc = Base.broadcasted(+, wide_args...)
    nested_bc = Base.broadcasted(
        +,
        new_data(),
        Base.broadcasted(
            *,
            FT(2),
            Base.broadcasted(-, new_data(), new_point_data()),
        ),
    )

    @testset "layout_args" begin
        @test length(DataLayouts.layout_args(wide_bc)) == 18
        @test length(DataLayouts.layout_args(nested_bc)) == 2
    end

    @testset "equal_layout_shapes" begin
        same_shape_args =
            (ntuple(_ -> new_data(), 16)..., new_point_data(), FT(1))
        mixed_shape_args = (
            same_shape_args...,
            DataLayouts.VIJFH{FT, Nv + 1, Nij, Nij, nothing}(A, Nh),
        )
        point_args = (new_point_data(), FT(1))
        @test DataLayouts.equal_layout_shapes(same_shape_args)
        @test !DataLayouts.equal_layout_shapes(mixed_shape_args)
        @test DataLayouts.equal_layout_shapes(point_args)
        @test DataLayouts.equal_layout_shapes(())
    end

    @testset "f_dim" begin
        @test DataLayouts.f_dim(wide_bc) ==
              DataLayouts.f_dim(typeof(new_data()))
        @test DataLayouts.f_dim(nested_bc) ==
              DataLayouts.f_dim(typeof(new_data()))
    end
end

# Materialize a wide broadcast expression whose arguments mix 0-dimensional
# and 3-dimensional layouts. GPU compilation of expressions like this one
# fails with an InvalidIRError when the broadcast argument traversal functions
# trigger inference's widening heuristics.
@testset "materialize wide broadcast with point and non-point args" begin
    args = (
        ntuple(_ -> fill!(new_data(), FT(1)), 8)...,
        fill!(new_point_data(), FT(2)),
        FT(1),
        Base.broadcasted(
            *,
            fill!(new_point_data(), FT(2)),
            fill!(new_data(), FT(1)),
        ),
        ntuple(_ -> fill!(new_data(), FT(1)), 8)...,
    )
    dest = new_data()
    Base.materialize!(dest, Base.broadcasted(+, args...))
    @test all(==(FT(16 + 2 + 1 + 2)), parent(dest))
end

# Materialize wide broadcasts whose arguments mix 0-dimensional and
# 3-dimensional layouts of heterogeneous element types, mirroring the wide
# parameterization broadcasts in ClimaAtmos AMIP runs. Heterogeneous element
# types also guard against union-typed accumulators in the argument traversal
# functions, which only widen when the layout types differ, so each broadcast
# below mixes both element types across 0D and 3D layouts. The results are
# compared against step-by-step reference broadcasts so the expected values do
# not need to be hand-computed.
@testset "materialize wide heterogeneous broadcast" begin
    (a1, a2, a3, a4, a5, a6, a7, a8) =
        ntuple(i -> fill!(new_data(), FT(i)), 8)
    (c1, c2, c3, c4) = ntuple(i -> fill!(new_data(CT), CT(i, 2i)), 4)
    pf = fill!(new_point_data(), FT(2))
    pc = fill!(new_point_data(CT), CT(1, 1))
    (dc1, dc2) = ntuple(_ -> new_data(CT), 2)
    (rf1, rf2) = ntuple(_ -> new_data(), 2)
    (rc1, rc2) = ntuple(_ -> new_data(CT), 2)

    @. dc1 =
        (a1 + pf * a2 - a3 + a4 * a5 - a6 + a7 * a8) + (c1 + pc * c2 - c3 * c4)
    @. dc2 =
        ((a1 - a2) * (a3 - a4) + (a5 - a6) * (a7 - a8) + pf) +
        (c2 * c3 - pc + c1 - c4)

    @. rf1 = a1 + pf * a2 - a3 + a4 * a5 - a6 + a7 * a8
    @. rc1 = rf1 + (c1 + pc * c2 - c3 * c4)
    @. rf2 = (a1 - a2) * (a3 - a4) + (a5 - a6) * (a7 - a8) + pf
    @. rc2 = rf2 + (c2 * c3 - pc + c1 - c4)

    for (dest, reference_dest) in ((dc1, rc1), (dc2, rc2))
        @test Array(parent(dest)) == Array(parent(reference_dest))
    end
end

# The messages for these errors interpolate the scope types on the host; the
# GPU-compiled throw sites only reference singleton exception types.
@testset "scope error messages" begin
    scope1 = DataLayouts.ThisThread()
    scope2 = DataLayouts.ThisThreadPool()
    @test sprint(showerror, DataLayouts.InvalidSubscopeError(scope1, scope2)) ==
          "$(typeof(scope1)) is not a subset of $(typeof(scope2))"
    @test sprint(
        showerror,
        DataLayouts.NonOverlappingScopesError(scope1, scope2),
    ) ==
          "$(typeof(scope1)) and $(typeof(scope2)) do not overlap, so they \
           cannot be put in the same DataScope"
end

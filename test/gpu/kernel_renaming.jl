using ClimaCore
using ClimaCore.CommonSpaces
import ClimaComms
using Test
import ClimaCore.MatrixFields: NVTX # a dependency of ClimaCore, not of its tests
ClimaComms.@import_required_backends

const annotated_line = @__LINE__() + 2
NVTX.@annotate function annotated_double!(a, b)
    @. a = 2 * b
end

const operator_line = @__LINE__() + 2
function interpolate_to_faces!(face_field, ᶠinterp, center_field)
    @. face_field = ᶠinterp(center_field)
end

@testset "kernel renaming" begin
    ext = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
    @assert !isnothing(ext) # cuda must be loaded to test this extension
    old_flag = ext.NAME_KERNELS_FROM_STACK_TRACE[]
    ext.NAME_KERNELS_FROM_STACK_TRACE[] = true
    # Restore global setting on completion or failure to prevent state leakage
    # (e.g. stacktrace inspection overhead and kernel_names logging) into subsequent tests.
    try
        space = ExtrudedCubedSphereSpace(Float32;
            z_elem = 10,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 10,
            n_quad_points = 4,
            staggering = CellCenter(),
        )

        empty!(ext.kernel_names)
        scalar_field = fill(1.0f0, space)
        fill_kernel_name = iterate(ext.kernel_names)[1][2]
        @test occursin("fill", fill_kernel_name)
        @test occursin("src_Fields_Fields", fill_kernel_name)

        # A broadcast with an operator is named for the line that calls it.
        face_field = fill(0.0f0, ClimaCore.Spaces.face_space(space))
        ᶠinterp = ClimaCore.Operators.InterpolateC2F(;
            bottom = ClimaCore.Operators.Extrapolate(),
            top = ClimaCore.Operators.Extrapolate(),
        )
        empty!(ext.kernel_names)
        interpolate_to_faces!(face_field, ᶠinterp, scalar_field)
        operator_names = filter(!isnothing, collect(values(ext.kernel_names)))
        @test any(n -> occursin("kernel_renaming_jl_L$operator_line", n), operator_names)
        @test !any(n -> occursin("copyto_by_slices", n), operator_names)

        # So is a broadcast in a function that NVTX annotates.
        empty!(ext.kernel_names)
        annotated_double!(similar(scalar_field), scalar_field)
        annotated_name = only(values(ext.kernel_names))
        @test occursin("annotated_double", annotated_name)
        @test occursin("kernel_renaming_jl_L$annotated_line", annotated_name)
    finally
        ext.NAME_KERNELS_FROM_STACK_TRACE[] = old_flag
    end
end

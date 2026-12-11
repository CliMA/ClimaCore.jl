using ClimaCore
using ClimaCore.CommonSpaces
import ClimaComms
import ClimaCore: DataLayouts, Fields
import CUDA
using Test
ClimaComms.@import_required_backends
@isdefined(TU) || include(
    joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
)
import .TestUtilities as TU

const ext = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)
@assert !isnothing(ext) # cuda must be loaded to test this extension

# An A100's occupancy-relevant attributes, so the band arithmetic is checked
# against known hardware wherever these tests run.
const A100 = (;
    threads_per_warp = 32,
    max_threads_per_sm = 2048,
    max_regs_per_sm = 65536,
    regs_per_allocation = 256,
    max_regs_per_thread = 256,
    schedulers_per_sm = 4,
)

@testset "occupancy bands of register counts" begin
    warps(r) = ext.max_warps_per_sm_by_regs(r, A100)
    edge(r) = ext.band_edge_below(r, A100)
    @test warps(0) == 64
    @test warps(256) == 8
    @test warps(257) == 0
    @test all(warps(r + 1) <= warps(r) for r in 0:256)
    @test [r for r in 1:256 if warps(r + 1) < warps(r)] ==
          [32, 40, 48, 56, 64, 72, 80, 96, 128, 168, 256]
    @test isnothing(edge(32))
    # An edge buys warps, and nothing between it and the count does
    for r in 33:256
        e = edge(r)
        @test warps(e) > warps(r)
        @test all(warps(k) == warps(r) for k in (e + 1):r)
    end
end

# A pointwise broadcast over the cell centers of an extruded cubed sphere, the
# shape the cap fires on in the coupled model.
function amip_shaped_fields(::Type{FT}) where {FT}
    space = ExtrudedCubedSphereSpace(
        FT;
        z_elem = 10,
        z_min = 0,
        z_max = 1,
        radius = 10,
        h_elem = 4,
        n_quad_points = 4,
        staggering = CellCenter(),
    )
    ρ = fill(FT(1.2), space)
    return (; dest = similar(ρ), ρ, θ = fill(FT(290), space), q = fill(FT(0.01), space))
end

# N partial results live at once, consumed in reverse so none can be folded
# away; N is what moves the kernel's register count.
@inline function heavy_closure(ρ, θ, q, ::Val{N}) where {N}
    terms = ntuple(i -> muladd(θ, ρ^i, q / (i + one(q))), Val(N))
    s = zero(θ)
    @inbounds for i in 1:N
        s = muladd(terms[i], sqrt(abs(terms[N - i + 1])), s)
    end
    return s
end
heavy_8(ρ, θ, q) = heavy_closure(ρ, θ, q, Val(8))
heavy_16(ρ, θ, q) = heavy_closure(ρ, θ, q, Val(16))
heavy_24(ρ, θ, q) = heavy_closure(ρ, θ, q, Val(24))
heavy_32(ρ, θ, q) = heavy_closure(ρ, θ, q, Val(32))
light(ρ, θ, q) = ρ + 1

# Limits wide enough that the compiler, not the filters, decides
const OPEN = (; max_warps = 64, max_shed = 256, growth_pct = 1000, slack = 4096)

function with_policy(body, on, limits = ext.AUTO_REGISTER_CAP_LIMITS[])
    saved = (ext.AUTO_REGISTER_CAP[], ext.AUTO_REGISTER_CAP_LIMITS[])
    ext.AUTO_REGISTER_CAP[] = on
    ext.AUTO_REGISTER_CAP_LIMITS[] = limits
    empty!(ext.AUTO_REGISTER_CAPS)
    try
        return body()
    finally
        (ext.AUTO_REGISTER_CAP[], ext.AUTO_REGISTER_CAP_LIMITS[]) = saved
        empty!(ext.AUTO_REGISTER_CAPS)
    end
end

# Registers of the kernel that a broadcast of f launches, and what it wrote
function launch(f, fields)
    kernel = only(TU.recorded_kernels() do
        @. fields.dest = f(fields.ρ, fields.θ, fields.q)
    end)
    return (CUDA.registers(kernel), Array(parent(fields.dest)))
end

@testset "a register-heavy broadcast is capped at its band edge" begin
    fields = amip_shaped_fields(Float32)
    # Which level lands past an edge depends on the toolchain, so one must
    capped = map((heavy_8, heavy_16, heavy_24, heavy_32)) do f
        (regs, values) = with_policy(() -> launch(f, fields), false)
        (capped_regs, capped_values) = with_policy(() -> launch(f, fields), true, OPEN)
        # A register cap changes the schedule, not the arithmetic
        @test capped_values == values
        capped_regs == regs && return false
        @test capped_regs <= ext.band_edge_below(regs)
        return true
    end
    @test any(capped)
end

@testset "the limits decline the kernels they are for" begin
    fields = amip_shaped_fields(Float32)
    with_policy(false) do
        launch(heavy_32, fields)
        @test isempty(ext.AUTO_REGISTER_CAPS)
    end
    # Already resident above the default limit of warps
    with_policy(true) do
        launch(light, fields)
        @test only(values(ext.AUTO_REGISTER_CAPS)) === nothing
    end
    # No edge is close enough
    with_policy(true, (; OPEN..., max_shed = 0)) do
        foreach(f -> launch(f, fields), (heavy_8, heavy_16, heavy_24, heavy_32))
        @test all(isnothing, values(ext.AUTO_REGISTER_CAPS))
    end
end

@testset "a loop that names its own cap keeps it" begin
    fields = amip_shaped_fields(Float32)
    (dest, ρ) = map(Fields.field_values, (fields.dest, fields.ρ))
    with_policy(true, OPEN) do
        for cap in (Val(128), Val(:none))
            DataLayouts.foreach_point(dest, ρ; maxregs = cap) do dest_point, ρ_point
                @inbounds dest_point[] = ρ_point[] + 1
            end
            @test isempty(ext.AUTO_REGISTER_CAPS)
        end
        @test Array(parent(fields.dest)) == Array(parent(fields.ρ)) .+ 1
    end
end

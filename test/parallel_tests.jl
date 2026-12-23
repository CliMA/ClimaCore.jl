#=
Runs the filtered `unit_tests` from `runtests.jl` on a pool of worker
processes with ParallelTestRunner.jl. Enabled by `TEST_PARALLEL=true`.
`MatrixFields/gpu_matrix_field_broadcasting_parallel.jl` also uses it, through
`run_parallel_testsuite`.

Each test file runs in a fresh module on a worker, as `prevent_leaky_tests`
does in the serial harness. Workers are started with the parent's julia flags
(`Base.julia_cmd()`, so `--check-bounds` carries over) and inherit its
environment, so `CLIMACOMMS_DEVICE` and friends apply to every worker. Worker
processes share one GPU when `CLIMACOMMS_DEVICE=CUDA`.

Knobs (environment variables):
  - `PTR_NUM_JOBS`: number of workers. Without it, the count is
    `min(CPU threads, memory ÷ TEST_WORKER_MEMORY_GB)`, where memory is the
    Slurm allocation less 2 GB for the parent process when there is one
    (`Sys.free_memory()` reports the whole node).
  - `TEST_WORKER_MEMORY_GB` (default 8): assumed peak RSS per worker.
  - `JULIA_TEST_MAXRSS_MB` (default `TEST_WORKER_MEMORY_GB`): a worker that
    ends a test above this RSS is replaced. ParallelTestRunner's own default
    (3800 MB) is below what a worker reaches after loading ClimaCore and CUDA,
    which would restart workers after nearly every test and throw away their
    compiled code.
  - Workers run single-threaded (ParallelTestRunner sets
    `JULIA_NUM_THREADS=1`), and each test file starts from `Random.seed!(1)`.
  - `JULIA_CUDA_HARD_MEMORY_LIMIT` / `JULIA_CUDA_SOFT_MEMORY_LIMIT`: inherited
    by the workers; use them to split GPU memory between workers.
=#
import ClimaCore
using ParallelTestRunner: ParallelTestRunner

# The parent process loads ClimaCore too; keep this much of the allocation
# for it.
const PARENT_MEMORY = 2 * Int64(2)^30

# Memory of the Slurm allocation on this node in bytes, or `nothing` outside
# Slurm. Slurm reports it in MB, per node or (with `--mem-per-cpu`) per CPU.
function slurm_memory()
    MB = Int64(2)^20
    haskey(ENV, "SLURM_MEM_PER_NODE") &&
        return parse(Int, ENV["SLURM_MEM_PER_NODE"]) * MB
    if haskey(ENV, "SLURM_MEM_PER_CPU")
        cpus = parse(Int, get(ENV, "SLURM_CPUS_ON_NODE", "1"))
        return parse(Int, ENV["SLURM_MEM_PER_CPU"]) * MB * cpus
    end
    return nothing
end

function run_parallel_tests(unit_tests; fail_fast::Bool)
    testsuite = Dict{String, Expr}(
        test.name => :(include($(joinpath(@__DIR__, test.filename)))) for
        test in unit_tests
    )
    length(testsuite) == length(unit_tests) ||
        error("Test names must be unique to run tests in parallel.")
    run_parallel_testsuite(testsuite; fail_fast)
end

"""
    run_parallel_testsuite(testsuite; fail_fast, history_key)

Runs `testsuite` (test name => code to evaluate) on the worker pool described
above. `history_key` names the test-duration history used for scheduling.
"""
function run_parallel_testsuite(
    testsuite::Dict{String, Expr};
    fail_fast::Bool,
    history_key::String = get(ENV, "CLIMACOMMS_DEVICE", "CPU"),
)
    memory_per_worker =
        parse(Int, get(ENV, "TEST_WORKER_MEMORY_GB", "8")) * Int64(2)^30
    allocation = slurm_memory()
    max_default_jobs = if isnothing(allocation)
        typemax(Int)
    else
        (allocation - PARENT_MEMORY) ÷ memory_per_worker
    end
    # Replace a worker once it outgrows its share, so the workers together stay
    # inside the allocation.
    max_worker_rss = if haskey(ENV, "JULIA_TEST_MAXRSS_MB")
        parse(Int, ENV["JULIA_TEST_MAXRSS_MB"]) * Int64(2)^20
    else
        memory_per_worker
    end

    args = copy(ARGS)
    fail_fast && !("--quickfail" in args) && push!(args, "--quickfail")

    ParallelTestRunner.runtests(
        ClimaCore,
        args;
        testsuite,
        init_worker_code = quote
            import ClimaComms
            # Separate eval: the macro must expand after the import runs.
            @eval ClimaComms.@import_required_backends
        end,
        memory_per_worker,
        max_default_jobs = max(1, max_default_jobs),
        max_worker_rss,
        history_key,
    )
end

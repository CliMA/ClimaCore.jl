#=
Runs every case in `matrix_fields_broadcasting/` as its own ParallelTestRunner
test (see `test/parallel_tests.jl`), so each case compiles in a worker process
and a worker is replaced once it outgrows its memory share. Running every case
in one process starved ptxas, which was killed partway through
`test_scalar_15`; `gpu_matrix_field_broadcasting.jl` still runs one case, or
all of them in one process, for local use.

Workers inherit this process's julia flags, so run it with
`--check-bounds=yes` to match the Buildkite step. `TEST_FAIL_FAST=false`
keeps going after a failing case. Names of cases to run (or `!name` to skip)
can be passed as arguments.
=#
include(joinpath(@__DIR__, "..", "parallel_tests.jl"))

const CASE_DIR = joinpath(@__DIR__, "matrix_fields_broadcasting")
const CASES = filter(
    name -> occursin(r"^test_(non_)?scalar_\d+$", name),
    first.(splitext.(readdir(CASE_DIR))),
)
isempty(CASES) && error("No broadcasting cases found in $CASE_DIR")

testsuite = Dict{String, Expr}(
    case => :(include($(joinpath(CASE_DIR, case * ".jl")))) for case in CASES
)
run_parallel_testsuite(
    testsuite;
    fail_fast = get(ENV, "TEST_FAIL_FAST", "true") != "false",
    history_key = get(ENV, "CLIMACOMMS_DEVICE", "CPU") * "-broadcasting",
)

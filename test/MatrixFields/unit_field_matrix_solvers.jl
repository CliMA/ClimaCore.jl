import Logging
import Logging: Debug
import LinearAlgebra: I, norm, ldiv!, mul!
import ClimaComms
import ClimaCore.Utilities: half
import ClimaCore.MatrixFields: @name
import ClimaCore:
    Spaces, MatrixFields, Fields, Domains, Meshes, Topologies, Geometry, Grids, CommonSpaces

include("matrix_field_test_utils.jl")

# Measure allocations from within dedicated functions. Measuring inline in
# `test_field_matrix_solver` makes the result depend on how much of the
# optimizer's inlining/escape-analysis budget the rest of that (large) function
# has used up, which reports spurious allocations of a few tens of bytes.
@noinline mul_allocs(b, A, x) = @allocated mul!(b, A, x)
@noinline ldiv_allocs(x, A, b) = @allocated ldiv!(x, A, b)

function test_field_matrix_solver(; test_name, alg, A, b, use_rel_error = false)
    @testset "$test_name" begin
        x = similar(b)
        A′ = FieldMatrixWithSolver(A, b, alg)
        @test zero(A′) isa typeof(A′)
        if get(ENV, "CLIMACORE_BENCHMARK_SOLVERS", "false") == "true"
            solve_time =
                @benchmark ClimaComms.@cuda_sync comms_device ldiv!(x, A′, b)
            b_test = similar(b)
            @test zero(b) isa typeof(b)
            mul_time =
                @benchmark ClimaComms.@cuda_sync comms_device mul!(b_test, A′, x)
            solve_time_rounded = round(solve_time; sigdigits = 2)
            mul_time_rounded = round(mul_time; sigdigits = 2)
            time_ratio = solve_time_rounded / mul_time_rounded
            time_ratio_rounded = round(time_ratio; sigdigits = 2)
            timing_info = "\n\tSolve Time = $solve_time_rounded s, \
                   Multiplication Time = $mul_time_rounded s (Ratio = \
                   $time_ratio_rounded)"
        else
            if alg isa MatrixFields.StationaryIterativeSolve && alg.correlated_solves
                for _ in 1:40
                    ClimaComms.@cuda_sync comms_device ldiv!(x, A′, b)
                end
            else
                ClimaComms.@cuda_sync comms_device ldiv!(x, A′, b)
            end
            b_test = similar(b)
            @test zero(b) isa typeof(b)
            ClimaComms.@cuda_sync comms_device mul!(b_test, A′, x)
            timing_info = ""
        end

        error_vector = abs.(parent(b_test) .- parent(b))
        if use_rel_error
            rel_error = norm(error_vector) / norm(parent(b))
            rel_error_rounded = round(rel_error; sigdigits = 2)
            error_string = "Relative Error = $rel_error_rounded"
        else
            max_error = maximum(error_vector)
            max_eps_error = ceil(Int, max_error / eps(typeof(max_error)))
            error_string = "Maximum Error = $max_eps_error eps"
        end

        @debug "$test_name:$timing_info\n\t$error_string"

        if use_rel_error
            @test rel_error < 1e-5
        else
            @test max_eps_error <= 4
        end

        USING_CUDA ||
            JETConfig.@test_with_jet cuda_ext = true FieldMatrixWithSolver(A, b, alg)
        USING_CUDA ||
            JETConfig.@test_with_jet cuda_ext = true ldiv!(x, A′, b)
        JETConfig.@test_with_jet cuda_ext = true mul!(b_test, A′, x)

        # TODO: fix broken test when Nv is added to the type space
        USING_CUDA || @test ldiv_allocs(x, A′, b) ≤ 1536
        USING_CUDA || @test mul_allocs(b_test, A′, x) == 0
    end
end

@testset "FieldMatrixSolver Unit Tests" begin
    FT = Float64
    center_space, face_space = test_spaces(FT)
    surface_space = Spaces.level(face_space, half)

    seed!(1) # ensures reproducibility

    ᶜvec = random_field(FT, center_space)
    ᶠvec = random_field(FT, face_space)
    sfc_vec = random_field(FT, surface_space)

    # Make each random square matrix diagonally dominant in order to avoid large
    # large roundoff errors when computing its inverse. Scale the non-square
    # matrices by the same amount as the square matrices.
    λ = 10 # scale factor
    ᶜᶜmat1 = random_field(DiagonalMatrixRow{FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat1 = random_field(DiagonalMatrixRow{FT}, face_space) ./ λ .+ (I,)
    ᶜᶠmat2 = random_field(BidiagonalMatrixRow{FT}, center_space) ./ λ
    ᶠᶜmat2 = random_field(BidiagonalMatrixRow{FT}, face_space) ./ λ
    ᶜᶜmat3 = random_field(TridiagonalMatrixRow{FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat3 = random_field(TridiagonalMatrixRow{FT}, face_space) ./ λ .+ (I,)
    ᶜᶠmat4 = random_field(QuaddiagonalMatrixRow{FT}, center_space) ./ λ
    ᶠᶜmat4 = random_field(QuaddiagonalMatrixRow{FT}, face_space) ./ λ
    ᶜᶜmat5 = random_field(PentadiagonalMatrixRow{FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat5 = random_field(PentadiagonalMatrixRow{FT}, face_space) ./ λ .+ (I,)
    # Other band matrices are solved by the generic form of Gaussian elimination.
    ᶜᶜmat7 = random_field(MatrixFields.BandMatrixRow{-3, 7, FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat4 = random_field(MatrixFields.BandMatrixRow{-1, 4, FT}, face_space) ./ λ .+ (I,)
    # Asymmetric bands with as many entries as tri-diagonal rows also use the
    # generic form.
    ᶜᶜmat3_upper =
        random_field(MatrixFields.BandMatrixRow{0, 3, FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat3_lower =
        random_field(MatrixFields.BandMatrixRow{-2, 3, FT}, face_space) ./ λ .+ (I,)

    for (vector, matrix, string1, string2) in (
        (sfc_vec, I, "UniformScaling", "a single level"),
        (ᶜvec, I, "UniformScaling", "cell centers"),
        (ᶠvec, I, "UniformScaling", "cell faces"),
        (ᶜvec, ᶜᶜmat1, "diagonal matrix", "cell centers"),
        (ᶠvec, ᶠᶠmat1, "diagonal matrix", "cell faces"),
        (ᶜvec, ᶜᶜmat3, "tri-diagonal matrix", "cell centers"),
        (ᶠvec, ᶠᶠmat3, "tri-diagonal matrix", "cell faces"),
        (ᶜvec, ᶜᶜmat5, "penta-diagonal matrix", "cell centers"),
        (ᶠvec, ᶠᶠmat5, "penta-diagonal matrix", "cell faces"),
        (ᶜvec, ᶜᶜmat7, "hepta-diagonal matrix", "cell centers"),
        (ᶠvec, ᶠᶠmat4, "matrix with 1 lower and 2 upper diagonals", "cell faces"),
        (ᶜvec, ᶜᶜmat3_upper, "matrix with 2 upper diagonals", "cell centers"),
        (ᶠvec, ᶠᶠmat3_lower, "matrix with 2 lower diagonals", "cell faces"),
    )
        test_field_matrix_solver(;
            test_name = "$string1 solve on $string2",
            alg = MatrixFields.BlockDiagonalSolve(),
            A = MatrixFields.FieldMatrix((@name(_), @name(_)) => matrix),
            b = Fields.FieldVector(; _ = vector),
        )
    end

    # On GPUs, columns with more rows than a warp are divided among several
    # warps, and columns with more rows than a block's threads give each thread
    # several rows.
    for velem in (40, 79, 150)
        deep_center_space, deep_face_space = test_spaces(FT; velem)
        for (space, string) in
            ((deep_center_space, "cell centers"), (deep_face_space, "cell faces"))
            matrix = random_field(TridiagonalMatrixRow{FT}, space) ./ λ .+ (I,)
            test_field_matrix_solver(;
                test_name = "tri-diagonal solve on $velem $string",
                alg = MatrixFields.BlockDiagonalSolve(),
                A = MatrixFields.FieldMatrix((@name(_), @name(_)) => matrix),
                b = Fields.FieldVector(; _ = random_field(FT, space)),
                use_rel_error = true,
            )
        end
    end

    # In a loop over columns, GPUs store temporaries in the registers of the
    # threads that own their rows, which parallel cyclic reduction reads at
    # those rows, and which the one thread of a Gaussian elimination reads and
    # writes at every row through buffers.
    for velem in (20, 40), T_row in (TridiagonalMatrixRow{FT}, PentadiagonalMatrixRow{FT})
        space = test_spaces(FT; velem)[1]
        A = random_field(T_row, space) ./ λ .+ (I,)
        b = random_field(FT, space)
        (x, x_reference) = (similar(b), similar(b))
        MatrixFields.single_field_solve!(x_reference, A, 2 .* b)
        cache = MatrixFields.single_field_solver_cache(A, b)
        MatrixFields.single_field_solve!(cache, x, A, 2 .* b)
        @test parent(x) == parent(x_reference)
        DataLayouts.foreach_column(x, A, b) do x_column, A_column, b_column
            x_temp = @. 0 * b_column
            A_temp = @. identity(A_column)
            b_temp = @. 2 * b_column
            MatrixFields.single_field_solve!(x_temp, A_temp, b_temp)
            @. x_column = x_temp
        end
        @test parent(x) ≈ parent(x_reference)
    end

    # TODO: Add a simple test where typeof(x) != typeof(b).

    for alg in (
        MatrixFields.BlockDiagonalSolve(),
        MatrixFields.BlockLowerTriangularSolve(@name(c)),
        MatrixFields.BlockArrowheadSolve(@name(c)),
        MatrixFields.ApproximateBlockArrowheadIterativeSolve(@name(c)),
        MatrixFields.StationaryIterativeSolve(; n_iters = 28),
    )
        test_field_matrix_solver(;
            test_name = "$(typeof(alg).name.name) for a block diagonal matrix \
                         with diagonal and penta-diagonal blocks",
            alg,
            A = MatrixFields.FieldMatrix(
                (@name(c), @name(c)) => ᶜᶜmat1,
                (@name(f), @name(f)) => ᶠᶠmat5,
            ),
            b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
        )
    end

    test_field_matrix_solver(;
        test_name = "BlockDiagonalSolve for a block diagonal matrix with \
                     tri-diagonal and penta-diagonal blocks",
        alg = MatrixFields.BlockDiagonalSolve(),
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (@name(f), @name(f)) => ᶠᶠmat5,
        ),
        b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
    )

    column_space = Spaces.column(center_space, 1, 1, 1)
    test_field_matrix_solver(;
        test_name = "BlockDiagonalSolve for a block diagonal matrix with \
                     tri-diagonal blocks on extruded and column spaces",
        alg = MatrixFields.BlockDiagonalSolve(),
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (@name(z), @name(z)) =>
                random_field(TridiagonalMatrixRow{FT}, column_space) ./ λ .+ (I,),
        ),
        b = Fields.FieldVector(; c = ᶜvec, z = random_field(FT, column_space)),
    )

    # As in land models, a scaled identity block on a point space accompanies
    # the column blocks. On GPUs, the 11 tri-diagonal blocks are solved in one
    # loop.
    point_space = Spaces.level(Spaces.face_space(column_space), half)
    column_names = ntuple(n -> Symbol(:z, n), 11)
    ᶻᶻmat3 = random_field(TridiagonalMatrixRow{FT}, column_space) ./ λ .+ (I,)
    test_field_matrix_solver(;
        test_name = "BlockDiagonalSolve for a block diagonal matrix with \
                     tri-diagonal blocks on a column space and a scaled \
                     identity block on a point space",
        alg = MatrixFields.BlockDiagonalSolve(),
        A = MatrixFields.FieldMatrix(
            (
                (MatrixFields.FieldName(name), MatrixFields.FieldName(name)) => ᶻᶻmat3 for
                name in column_names
            )...,
            (@name(p), @name(p)) => FT(-1) * I,
        ),
        b = Fields.FieldVector(;
            (name => random_field(FT, column_space) for name in column_names)...,
            p = random_field(FT, point_space),
        ),
    )

    # As in land models, a block lower triangular solve has more than 32
    # entries, which are copied from shared buffers to x on GPUs, and its block
    # diagonal solve has more than 32 entries, whose evaluated right-hand sides
    # are not splatted. Unlike the other solves, it is not checked with JET,
    # which takes minutes for this many entries.
    @testset "BlockLowerTriangularSolve for a block diagonal matrix with \
              a tri-diagonal block and 40 scaled identity blocks on a surface" begin
        surface_names = ntuple(n -> Symbol(:s, n), 40)
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (
                (MatrixFields.FieldName(name), MatrixFields.FieldName(name)) =>
                    FT(-1) * I for name in surface_names
            )...,
        )
        b = Fields.FieldVector(;
            c = ᶜvec,
            (name => random_field(FT, surface_space) for name in surface_names)...,
        )
        A′ = FieldMatrixWithSolver(A, b, MatrixFields.BlockLowerTriangularSolve(@name(c)))
        x = similar(b)
        b_test = similar(b)
        ldiv!(x, A′, b)
        mul!(b_test, A′, x)
        @test parent(b_test) ≈ parent(b)
    end

    test_field_matrix_solver(;
        test_name = "BlockLowerTriangularSolve for a block lower triangular \
                     matrix with tri-diagonal, bi-diagonal, and penta-diagonal \
                     blocks",
        alg = MatrixFields.BlockLowerTriangularSolve(@name(c)),
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (@name(f), @name(c)) => ᶠᶜmat2,
            (@name(f), @name(f)) => ᶠᶠmat5,
        ),
        b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
    )

    test_field_matrix_solver(;
        test_name = "BlockArrowheadSolve for a block matrix with diagonal, \
                     quad-diagonal, bi-diagonal, and penta-diagonal blocks",
        alg = MatrixFields.BlockArrowheadSolve(@name(c)),
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat1,
            (@name(c), @name(f)) => ᶜᶠmat4,
            (@name(f), @name(c)) => ᶠᶜmat2,
            (@name(f), @name(f)) => ᶠᶠmat5,
        ),
        b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
    )

    # Since test_field_matrix_solver runs the solver many times with the same
    # values of x, A, and b for benchmarking, setting correlated_solves to true
    # is equivalent to setting n_iters to some very large number.
    test_field_matrix_solver(;
        test_name = "StationaryIterativeSolve with correlated_solves for a \
                     block matrix with tri-diagonal, quad-diagonal, \
                     bi-diagonal, and penta-diagonal blocks",
        alg = MatrixFields.StationaryIterativeSolve(; correlated_solves = true),
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (@name(c), @name(f)) => ᶜᶠmat4,
            (@name(f), @name(c)) => ᶠᶜmat2,
            (@name(f), @name(f)) => ᶠᶠmat5,
        ),
        b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
    )

    # Each of the scaled identity matrices below was chosen to minimize the
    # value of ρ(I - P⁻¹ * A), which was found by setting print_radius to true.
    # Each value of n_iters below was then chosen to be the smallest value for
    # which the relative error was less than 1e-6.
    scaled_identity_matrix(scalar) =
        MatrixFields.FieldMatrix((@name(), @name()) => scalar * I)
    for (P_name, alg) in (
        (
            "no (identity matrix)",
            MatrixFields.StationaryIterativeSolve(; n_iters = 14),
        ), # ρ(I - P⁻¹ * A) ≈ 0.3777
        (
            "Richardson (damped identity matrix)",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.CustomPreconditioner(
                    scaled_identity_matrix(FT(1.12)),
                ),
                n_iters = 9,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.2294
        (
            "Jacobi (diagonal)",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.MainDiagonalPreconditioner(),
                n_iters = 12,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.3241
        (
            "damped Jacobi (diagonal)",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.WeightedPreconditioner(
                    scaled_identity_matrix(FT(1.08)),
                    MatrixFields.MainDiagonalPreconditioner(),
                ),
                n_iters = 9,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.2249
        (
            "block Jacobi (diagonal)",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.BlockDiagonalPreconditioner(),
                n_iters = 7,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.1450
        (
            "damped block Jacobi (diagonal)",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.WeightedPreconditioner(
                    scaled_identity_matrix(FT(1.002)),
                    MatrixFields.BlockDiagonalPreconditioner(),
                ),
                n_iters = 7,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.1427
        (
            "block arrowhead",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.BlockArrowheadPreconditioner(@name(c)),
                n_iters = 6,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.1356
        (
            "damped block arrowhead",
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.BlockArrowheadPreconditioner(
                    @name(c);
                    P_alg₁ = MatrixFields.WeightedPreconditioner(
                        scaled_identity_matrix(FT(1.0001)),
                        MatrixFields.MainDiagonalPreconditioner(),
                    ),
                ),
                n_iters = 6,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.1355
        (
            "block arrowhead Schur complement",
            MatrixFields.ApproximateBlockArrowheadIterativeSolve(
                @name(c);
                n_iters = 3,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.0009
        (
            "damped block arrowhead Schur complement",
            MatrixFields.ApproximateBlockArrowheadIterativeSolve(
                @name(c);
                P_alg₁ = MatrixFields.WeightedPreconditioner(
                    scaled_identity_matrix(FT(1.09)),
                    MatrixFields.MainDiagonalPreconditioner(),
                ),
                n_iters = 2,
            ),
        ), # ρ(I - P⁻¹ * A) ≈ 0.000006
    )
        test_field_matrix_solver(;
            test_name = "approximate iterative solve with $P_name \
                         preconditioning for a block matrix with tri-diagonal, \
                         quad-diagonal, bi-diagonal, and penta-diagonal blocks",
            alg,
            A = MatrixFields.FieldMatrix(
                (@name(c), @name(c)) => ᶜᶜmat3,
                (@name(c), @name(f)) => ᶜᶠmat4,
                (@name(f), @name(c)) => ᶠᶜmat2,
                (@name(f), @name(f)) => ᶠᶠmat5,
            ),
            b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec),
            use_rel_error = true,
        )
    end

    # On GPUs, the columns of the other tests (20 levels) fit in one warp, while
    # columns of 63 levels, as in atmosphere models, are divided among two
    # warps. A Schur complement without a preconditioner is solved like the
    # identity matrix.
    @testset "Schur complement and iterative solves on 63 levels" begin
        deep_center_space, deep_face_space = test_spaces(FT; velem = 63)
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) =>
                random_field(TridiagonalMatrixRow{FT}, deep_center_space) ./ λ .+ (I,),
            (@name(c), @name(f)) =>
                random_field(QuaddiagonalMatrixRow{FT}, deep_center_space) ./ λ,
            (@name(f), @name(c)) =>
                random_field(BidiagonalMatrixRow{FT}, deep_face_space) ./ λ,
            (@name(f), @name(f)) =>
                random_field(PentadiagonalMatrixRow{FT}, deep_face_space) ./ λ .+ (I,),
        )
        b = Fields.FieldVector(;
            c = random_field(FT, deep_center_space),
            f = random_field(FT, deep_face_space),
        )
        for alg in (
            MatrixFields.ApproximateBlockArrowheadIterativeSolve(@name(c); n_iters = 3),
            MatrixFields.SchurComplementReductionSolve(
                @name(f);
                alg₂ = MatrixFields.StationaryIterativeSolve(; n_iters = 30),
            ),
            MatrixFields.StationaryIterativeSolve(;
                P_alg = MatrixFields.BlockDiagonalPreconditioner(),
                n_iters = 10,
            ),
        )
            x = similar(b)
            b_test = similar(b)
            A′ = FieldMatrixWithSolver(A, b, alg)
            ClimaComms.@cuda_sync comms_device ldiv!(x, A′, b)
            ClimaComms.@cuda_sync comms_device mul!(b_test, A′, x)
            @test norm(parent(b_test) .- parent(b)) / norm(parent(b)) < 1e-5
        end
    end

    @testset "iterative solve without iterations returns x[0] = 0" begin
        alg = MatrixFields.StationaryIterativeSolve(; n_iters = 0)
        A = MatrixFields.FieldMatrix((@name(c), @name(c)) => ᶜᶜmat3)
        b = Fields.FieldVector(; c = ᶜvec)
        x = similar(b)
        parent(x) .= 1
        ldiv!(x, FieldMatrixWithSolver(A, b, alg), b)
        @test iszero(parent(x))
    end

    # The block arrowhead preconditioner evaluates its Schur complement into
    # temporaries on every iteration, which take the same Fields from the pool
    # of the solver.
    @testset "iterations of an iterative solve share their temporaries" begin
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat3,
            (@name(c), @name(f)) => ᶜᶠmat4,
            (@name(f), @name(c)) => ᶠᶜmat2,
            (@name(f), @name(f)) => ᶠᶠmat5,
        )
        b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec)
        num_temporaries = map((2, 6)) do n_iters
            P_alg = MatrixFields.BlockArrowheadPreconditioner(@name(c))
            alg = MatrixFields.StationaryIterativeSolve(; P_alg, n_iters)
            A′ = FieldMatrixWithSolver(A, b, alg)
            ClimaComms.@cuda_sync comms_device ldiv!(similar(b), A′, b)
            length(A′.solver.pool.fields)
        end
        @test num_temporaries[1] == num_temporaries[2]
    end

    @testset "approximate iterative solve with debugging" begin
        Logging.with_logger(Logging.SimpleLogger(stderr, Logging.Debug)) do
            # Recreate the setup from the previous unit test.
            alg = MatrixFields.ApproximateBlockArrowheadIterativeSolve(
                @name(c);
                P_alg₁ = MatrixFields.WeightedPreconditioner(
                    scaled_identity_matrix(FT(1.09)),
                    MatrixFields.MainDiagonalPreconditioner(),
                ),
                n_iters = 2,
            )
            A = MatrixFields.FieldMatrix(
                (@name(c), @name(c)) => ᶜᶜmat3,
                (@name(c), @name(f)) => ᶜᶠmat4,
                (@name(f), @name(c)) => ᶠᶜmat2,
                (@name(f), @name(f)) => ᶠᶠmat5,
            )
            b = Fields.FieldVector(; c = ᶜvec, f = ᶠvec)

            x = similar(b)
            A′ = FieldMatrixWithSolver(A, b, alg)

            # Compare the debugging logs to RegEx strings. Note that debugging the
            # spectral radius is currently not possible on GPUs.
            spectral_radius_logs =
                USING_CUDA ? () : ((:debug, r"ρ\(I \- inv\(P\) \* A\) ≈"),)
            error_norm_logs = (
                (:debug, r"||x[0] - x'||₂ ≈"),
                (:debug, r"||x[1] - x'||₂ ≈"),
                (:debug, r"||x[2] - x'||₂ ≈"),
            )
            logs = (spectral_radius_logs..., error_norm_logs...)
            ldiv!(x, A′, b) # compile first, so that compiler logs are not compared
            @test_logs logs... min_level = Logging.Debug ldiv!(x, A′, b)
        end
    end
end

@testset "FieldMatrixSolver ClimaAtmos-Based Tests" begin
    FT = Float64
    center_space, face_space = test_spaces(FT)
    surface_space = Spaces.level(face_space, half)

    seed!(1) # ensures reproducibility

    ᶜvec = random_field(FT, center_space)
    ᶠvec = random_field(FT, face_space)
    sfc_vec = random_field(FT, surface_space)

    # Make each random square matrix diagonally dominant in order to avoid large
    # large roundoff errors when computing its inverse. Scale the non-square
    # matrices by the same amount as the square matrices.
    λ = 10 # scale factor
    ᶜᶜmat1 = random_field(DiagonalMatrixRow{FT}, center_space) ./ λ .+ (I,)
    ᶜᶠmat2 = random_field(BidiagonalMatrixRow{FT}, center_space) ./ λ
    ᶠᶜmat2 = random_field(BidiagonalMatrixRow{FT}, face_space) ./ λ
    ᶜᶜmat3 = random_field(TridiagonalMatrixRow{FT}, center_space) ./ λ .+ (I,)
    ᶠᶠmat3 = random_field(TridiagonalMatrixRow{FT}, face_space) ./ λ .+ (I,)

    e¹² = Geometry.Covariant12Vector(1, 1)
    e³ = Geometry.Covariant3Vector(1)
    e₃ = Geometry.Contravariant3Vector(1)

    ρχ_unit = (; ρq_tot = 1, ρq_liq = 1, ρq_ice = 1, ρq_rai = 1, ρq_sno = 1)
    ρaχ_unit =
        (; ρaq_tot = 1, ρaq_liq = 1, ρaq_ice = 1, ρaq_rai = 1, ρaq_sno = 1)

    dry_center_gs_unit = (; ρ = 1, ρe_tot = 1, uₕ = e¹²)
    center_gs_unit = (; dry_center_gs_unit..., ρatke = 1, ρχ = ρχ_unit)
    center_sgsʲ_unit = (; ρa = 1, ρae_tot = 1, ρaχ = ρaχ_unit)

    ᶠᶜmat2_u₃_scalar = ᶠᶜmat2 .* (e³,)
    ᶜᶠmat2_scalar_u₃ = ᶜᶠmat2 .* (e₃',)
    ᶠᶠmat3_u₃_u₃ = ᶠᶠmat3 .* (e³ * e₃',)
    ᶜᶠmat2_ρχ_u₃ = ᶜᶠmat2 .* (ρχ_unit,) .* (e₃',)

    b_dry_dycore = Fields.FieldVector(;
        c = ᶜvec .* (dry_center_gs_unit,),
        f = ᶠvec .* ((; u₃ = e³),),
    )

    b_moist_dycore_diagnostic_edmf = Fields.FieldVector(;
        c = ᶜvec .* (center_gs_unit,),
        f = ᶠvec .* ((; u₃ = e³),),
    )

    b_moist_dycore_prognostic_edmf_prognostic_surface = Fields.FieldVector(;
        sfc = sfc_vec .* ((; T = 1),),
        c = ᶜvec .* ((; center_gs_unit..., sgsʲs = (center_sgsʲ_unit,)),),
        f = ᶠvec .* ((; u₃ = e³, sgsʲs = ((; u₃ = e³),)),),
    )

    test_field_matrix_solver(;
        test_name = "similar solve to ClimaAtmos's dry dycore with implicit \
                     acoustic waves",
        alg = MatrixFields.BlockArrowheadSolve(@name(c)),
        A = MatrixFields.FieldMatrix(
            (@name(c.ρ), @name(c.ρ)) => I,
            (@name(c.ρe_tot), @name(c.ρe_tot)) => I,
            (@name(c.uₕ), @name(c.uₕ)) => I,
            (@name(c.ρ), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(c.ρe_tot), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(f.u₃), @name(c.ρ)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(c.ρe_tot)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(f.u₃)) => ᶠᶠmat3_u₃_u₃,
        ),
        b = b_dry_dycore,
    )

    test_field_matrix_solver(;
        test_name = "similar solve to ClimaAtmos's dry dycore with implicit \
                     acoustic waves and diffusion",
        alg = MatrixFields.ApproximateBlockArrowheadIterativeSolve(
            @name(c);
            n_iters = 6,
        ),
        A = MatrixFields.FieldMatrix(
            (@name(c.ρ), @name(c.ρ)) => I,
            (@name(c.ρe_tot), @name(c.ρe_tot)) => ᶜᶜmat3,
            (@name(c.uₕ), @name(c.uₕ)) => ᶜᶜmat3,
            (@name(c.ρ), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(c.ρe_tot), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(f.u₃), @name(c.ρ)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(c.ρe_tot)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(f.u₃)) => ᶠᶠmat3_u₃_u₃,
        ),
        b = b_dry_dycore,
    )

    test_field_matrix_solver(;
        test_name = "similar solve to ClimaAtmos's moist dycore + diagnostic \
                     EDMF with implicit acoustic waves and SGS fluxes",
        alg = MatrixFields.ApproximateBlockArrowheadIterativeSolve(
            @name(c);
            n_iters = 6,
        ),
        A = MatrixFields.FieldMatrix(
            (@name(c.ρ), @name(c.ρ)) => I,
            (@name(c.ρe_tot), @name(c.ρe_tot)) => ᶜᶜmat3,
            (@name(c.ρatke), @name(c.ρatke)) => ᶜᶜmat3,
            (@name(c.ρχ), @name(c.ρχ)) => ᶜᶜmat3,
            (@name(c.uₕ), @name(c.uₕ)) => ᶜᶜmat3,
            (@name(c.ρ), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(c.ρe_tot), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(c.ρatke), @name(f.u₃)) => ᶜᶠmat2_scalar_u₃,
            (@name(c.ρχ), @name(f.u₃)) => ᶜᶠmat2_ρχ_u₃,
            (@name(f.u₃), @name(c.ρ)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(c.ρe_tot)) => ᶠᶜmat2_u₃_scalar,
            (@name(f.u₃), @name(f.u₃)) => ᶠᶠmat3_u₃_u₃,
        ),
        b = b_moist_dycore_diagnostic_edmf,
    )
    (
        A_moist_dycore_prognostic_edmf_prognostic_surface,
        b_moist_dycore_prognostic_edmf_prognostic_surface,
    ) = dycore_prognostic_EDMF_FieldMatrix(FT)
    test_field_matrix_solver(;
        test_name = "similar solve to ClimaAtmos's moist dycore + prognostic \
                     EDMF + prognostic surface temperature with implicit \
                     acoustic waves and SGS fluxes",
        alg = MatrixFields.BlockLowerTriangularSolve(
            @name(c.sgsʲs),
            @name(f.sgsʲs);
            alg₁ = MatrixFields.BlockArrowheadSolve(@name(c)),
            alg₂ = MatrixFields.ApproximateBlockArrowheadIterativeSolve(
                @name(c);
                n_iters = 6,
            ),
        ),
        A = A_moist_dycore_prognostic_edmf_prognostic_surface,
        b = b_moist_dycore_prognostic_edmf_prognostic_surface,
    )
end

@testset "FieldMatrixSolver with CenterFiniteDifferenceSpace" begin
    # Set up FiniteDifferenceSpace
    FT = Float32
    zmax = FT(0)
    zmin = FT(-0.35)
    nelems = 5

    context = ClimaComms.context()
    z_domain = Domains.IntervalDomain(
        Geometry.ZPoint(zmin),
        Geometry.ZPoint(zmax);
        boundary_names = (:bottom, :top),
    )
    z_mesh = Meshes.IntervalMesh(z_domain, nelems = nelems)
    z_topology = Topologies.IntervalTopology(context, z_mesh)
    space = Spaces.CenterFiniteDifferenceSpace(z_topology)

    # Create a field containing a `TridiagonalMatrixRow` at each point
    tridiag_type = MatrixFields.TridiagonalMatrixRow{FT}
    tridiag_field = Fields.Field(tridiag_type, space)

    # Set up objects for matrix solve
    A = MatrixFields.FieldMatrix((@name(_), @name(_)) => tridiag_field)
    field = Fields.ones(space)
    b = Fields.FieldVector(; _ = field)
    x = similar(b)
    A′ = FieldMatrixWithSolver(A, b)

    # Run matrix solve
    ldiv!(x, A′, b)
end

@testset "FieldMatrixSolver Unit Tests" begin
    FT = Float64
    space = CommonSpaces.ExtrudedCubedSphereSpace(
        FT;
        z_elem = 15,
        z_min = 0,
        z_max = 1,
        radius = 10,
        h_elem = 10,
        n_quad_points = 1,
        staggering = Grids.CellCenter(),
        enable_mask = true,
        quad = ClimaCore.Quadratures.GL{1}(),
    )

    hcoords = Fields.coordinate_field(Spaces.horizontal_space(space))
    mask = Spaces.get_mask(space)
    is_active = similar(mask.is_active)
    parent(is_active) .= parent(hcoords.lat) .> 0.5
    Spaces.set_mask!(space, is_active)

    tridiag_type = MatrixFields.TridiagonalMatrixRow
    tridiag_field = fill(tridiag_type(0.0, -1.0, 0.0), space)

    # Set up objects for matrix solve
    A = MatrixFields.FieldMatrix((@name(_), @name(_)) => tridiag_field)
    field = Fields.ones(space)
    parent(field) .= 1.0
    b = Fields.FieldVector(; _ = field)
    x = similar(b)
    parent(x._) .= 0.0
    A′ = FieldMatrixWithSolver(A, b)

    # Run matrix solve
    ldiv!(x, A′, b)
    col_active = Array(parent(is_active))[:]
    col_inactive = .!col_active
    x_parent_host = Array(parent(x._))
    @test extrema(x_parent_host[:, 1, 1, 1, col_active]) == (-1.0, -1.0)
    @test extrema(x_parent_host[:, 1, 1, 1, col_inactive]) == (0.0, 0.0)
end

# Columnwise operations that each read values written by the operations before
# them at other levels of a column, which other threads write on GPUs. The
# accumulations and reductions use operators that the threads of a column can
# reorder and operators that one thread applies in order, the tri-diagonal solve
# uses parallel cyclic reduction on GPUs, and the block solve uses Gaussian
# elimination for a generic band matrix and a penta-diagonal matrix, which are
# coupled by a bi-diagonal block.
function columnwise_operations!(outputs, inputs, ops)
    (; ᶜtmp, ᶠacc, ᶜacc, sfc, ᶜsol, ᶜx, ᶠx, ᶠint) = outputs
    (; ᶜa, ᶠb, ᶜᶜtri, x, A, b) = inputs
    (; ᶜinterp, ᶠinterp, ᶠgrad, ᶜdiv, sub, init, alg) = ops
    lazy = Base.Broadcast.broadcasted
    @. ᶜtmp = ᶜa * ᶜinterp(ᶠb)
    Operators.column_accumulate!(sub, ᶠacc, ᶜtmp; init)
    Operators.column_accumulate!(+, ᶜacc, lazy(*, ᶠacc, lazy(ᶠinterp, ᶜa)); reverse = true)
    Operators.column_reduce!(max, sfc.a, ᶜacc)
    @. ᶜtmp = ᶜacc / sfc.a
    MatrixFields.single_field_solve!(ᶜsol, ᶜᶜtri, ᶜtmp)
    # As in field_matrix_solve!, whose host-side checks and annotations cannot
    # be in a kernel.
    MatrixFields.run_field_matrix_solver!(alg, x, A, b)
    Operators.column_reduce!(sub, sfc.b, ᶜx; reverse = true)
    Operators.column_reduce!(+, sfc.c, lazy(ᶜinterp, lazy(*, ᶠx, ᶠb)); init)
    ᶜdiv_grad_x = lazy(ᶜdiv, lazy(Geometry.WVector, lazy(ᶠgrad, ᶜx)))
    Operators.column_integral_definite!(sfc.d, ᶜdiv_grad_x)
    Operators.column_integral_indefinite!(ᶠint, lazy(ᶜinterp, ᶠx))
    return nothing
end

@testset "columnwise operations fused into one loop" begin
    FT = Float64
    ops = (;
        ᶜinterp = Operators.InterpolateF2C(),
        ᶠinterp = Operators.InterpolateC2F(;
            bottom = Operators.Extrapolate(),
            top = Operators.Extrapolate(),
        ),
        ᶠgrad = Operators.GradientC2F(;
            bottom = Operators.SetValue(FT(0)),
            top = Operators.SetValue(FT(1)),
        ),
        ᶜdiv = Operators.DivergenceF2C(),
        sub = (a, b) -> a - b,
        init = FT(1),
        alg = MatrixFields.BlockLowerTriangularSolve(@name(c)),
    )
    # On GPUs, the 17 faces of a column get one warp, and the 33 faces get two
    # warps, which every loop over the column's 16 or 32 centers keeps.
    for velem in (16, 32)
        center_space, face_space = test_spaces(FT; velem)
        seed!(1)
        ᶜa = random_field(FT, center_space)
        ᶠb = random_field(FT, face_space)
        ᶜᶜtri = random_field(TridiagonalMatrixRow{FT}, center_space) ./ 10 .+ (I,)
        ᶜᶜband = random_field(MatrixFields.BandMatrixRow{-1, 4, FT}, center_space)
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜband ./ 10 .+ (I,),
            (@name(f), @name(f)) =>
                random_field(PentadiagonalMatrixRow{FT}, face_space) ./ 10 .+ (I,),
            (@name(f), @name(c)) =>
                random_field(BidiagonalMatrixRow{FT}, face_space) ./ 10,
        )
        solver_b = Fields.FieldVector(; c = ᶜa, f = ᶠb)
        new_outputs() = (;
            ᶜtmp = similar(ᶜa),
            ᶠacc = similar(ᶠb),
            ᶜacc = similar(ᶜa),
            sfc = Fields.Field(
                NamedTuple{(:a, :b, :c, :d), NTuple{4, FT}},
                Spaces.level(face_space, half),
            ),
            ᶜsol = similar(ᶜa),
            ᶜx = similar(ᶜa),
            ᶠx = similar(ᶠb),
            ᶠint = similar(ᶠb),
        )
        # The vectors of the block solve are views of the other outputs.
        function new_inputs(outputs)
            (; ᶜsol, ᶠacc, ᶜx, ᶠx) = outputs
            x = MatrixFields.field_vector_view(Fields.FieldVector(; c = ᶜx, f = ᶠx))
            b = MatrixFields.field_vector_view(Fields.FieldVector(; c = ᶜsol, f = ᶠacc))
            return (;
                ᶜa,
                ᶠb,
                ᶜᶜtri,
                x,
                A = MatrixFields.replace_name_tree(A, keys(b).name_tree),
                b,
            )
        end
        outputs = new_outputs()
        columnwise_operations!(outputs, new_inputs(outputs), ops)
        # The same operations in one loop over columns, which is one kernel on
        # GPUs.
        fused_outputs = new_outputs()
        DataLayouts.foreach_column(
            values(fused_outputs)...,
            values(new_inputs(fused_outputs))...,
        ) do ᶜtmp, ᶠacc, ᶜacc, sfc, ᶜsol, ᶜx, ᶠx, ᶠint, ᶜa, ᶠb, ᶜᶜtri, x, A, b
            columnwise_operations!(
                (; ᶜtmp, ᶠacc, ᶜacc, sfc, ᶜsol, ᶜx, ᶠx, ᶠint),
                (; ᶜa, ᶠb, ᶜᶜtri, x, A, b),
                ops,
            )
        end
        for (fused_output, output) in zip(fused_outputs, outputs)
            @test parent(fused_output) ≈ parent(output)
        end
    end
end

# The last statement of a block arrowhead solve updates x₁ at each point, and
# the product after it in the same loop over columns reads x₁ at other levels,
# which other threads write on GPUs.
@testset "block arrowhead solve and product fused into one loop" begin
    FT = Float64
    center_space, face_space = test_spaces(FT; velem = 32)
    seed!(1)
    ᶠᶜmat = random_field(BidiagonalMatrixRow{FT}, face_space) ./ 10
    A = MatrixFields.FieldMatrix(
        (@name(c), @name(c)) =>
            random_field(DiagonalMatrixRow{FT}, center_space) ./ 10 .+ (I,),
        (@name(c), @name(f)) =>
            random_field(BidiagonalMatrixRow{FT}, center_space) ./ 10,
        (@name(f), @name(c)) => ᶠᶜmat,
        (@name(f), @name(f)) =>
            random_field(TridiagonalMatrixRow{FT}, face_space) ./ 10 .+ (I,),
    )
    b = Fields.FieldVector(;
        c = random_field(FT, center_space),
        f = random_field(FT, face_space),
    )
    alg = MatrixFields.BlockArrowheadSolve(@name(c))
    function solve_and_multiply!(ᶠy, ᶠᶜmat, x, A, b)
        MatrixFields.run_field_matrix_solver!(alg, x, A, b)
        @. ᶠy = ᶠᶜmat * x[@name(c)]
    end
    b_view = MatrixFields.field_vector_view(b)
    A_view = MatrixFields.replace_name_tree(A, keys(b_view).name_tree)
    args(x, ᶠy) = (ᶠy, ᶠᶜmat, MatrixFields.field_vector_view(x), A_view, b_view)
    (x, ᶠy, fused_x, fused_ᶠy) = (similar(b), similar(b.f), similar(b), similar(b.f))
    solve_and_multiply!(args(x, ᶠy)...)
    DataLayouts.foreach_column(solve_and_multiply!, args(fused_x, fused_ᶠy)...)
    @test parent(fused_x.c) ≈ parent(x.c)
    @test parent(fused_x.f) ≈ parent(x.f)
    @test parent(fused_ᶠy) ≈ parent(ᶠy)
end

# Band matrices other than tridiagonal ones are solved by one thread of each
# column. A solver with only such solves is not fused into one kernel, and its
# loop of band matrix solves gives each column one thread. A solver with a
# tridiagonal solve is fused into one kernel that gives each column a thread for
# every level.
USING_CUDA && @testset "kernels of solvers with and without parallel solves" begin
    @isdefined(TestUtilities) || include(
        joinpath(pkgdir(ClimaCore), "test", "TestUtilities", "TestUtilities.jl"),
    )
    FT = Float64
    center_space, face_space = test_spaces(FT; velem = 63)
    seed!(1)
    ᶜᶜmat = random_field(DiagonalMatrixRow{FT}, center_space) ./ 10 .+ (I,)
    b = Fields.FieldVector(;
        c = random_field(FT, center_space),
        f = random_field(FT, face_space),
    )
    for (ᶠᶠmat, is_fused) in (
        (random_field(PentadiagonalMatrixRow{FT}, face_space) ./ 10 .+ (I,), false),
        (random_field(TridiagonalMatrixRow{FT}, face_space) ./ 10 .+ (I,), true),
    )
        A = MatrixFields.FieldMatrix(
            (@name(c), @name(c)) => ᶜᶜmat,
            (@name(f), @name(f)) => ᶠᶠmat,
        )
        (x, b_test) = (similar(b), similar(b))
        A′ = FieldMatrixWithSolver(A, b, MatrixFields.BlockDiagonalSolve())
        kernels = TestUtilities.recorded_kernels(() -> ldiv!(x, A′, b))
        subscopes = map(TestUtilities.slice_subscope_type, kernels)
        if is_fused
            @test only(subscopes) <:
                  Base.get_extension(ClimaCore, :ClimaCoreCUDAExt).ThisSubBlock
        else
            @test length(kernels) > 1
            @test DataLayouts.ThisThread in subscopes
        end
        mul!(b_test, A′, x)
        @test norm(parent(b_test) .- parent(b)) / norm(parent(b)) < 1e-12
    end
end

# A block of 4×4 Float64 entries is 32 words long, which Base's map cannot infer
# when the rows of a parallel solve are exchanged by shuffles within a GPU warp.
import StaticArrays: SMatrix, SVector
@testset "tridiagonal solves of block matrices" begin
    for FT in (Float32, Float64), N in (3, 4), velem in (10, 32, 40)
        center_space = test_spaces(FT; velem)[1]
        seed!(1)
        M = SMatrix{N, N, FT, N * N}
        identity_row = TridiagonalMatrixRow(zero(M), M(I), zero(M))
        A = random_field(TridiagonalMatrixRow{M}, center_space) ./ FT(40) .+ (identity_row,)
        b = random_field(SVector{N, FT}, center_space)
        x = similar(b)
        MatrixFields.single_field_solve!(x, A, b)
        b_test = @. A * x
        error = norm(Array(parent(b_test)) .- Array(parent(b))) / norm(Array(parent(b)))
        @test error < 10 * eps(FT)
    end
end

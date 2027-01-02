ClimaCore.jl Release Notes
========================

main
-------

- ![][badge-✨feature/enhancement] A `Limiters.QuasiMonotoneLimiter` accepts a density
  that is zero or negative at some nodes.
  It can therefore bound the ratio of any two quantities,
  such as the number of droplets per mass of cloud water.
  Results change only in elements with such a node, in their neighbors,
  and where the ratio overflows.
- ![][badge-✨feature/enhancement] The new function `Limiters.set_bounds!`
  gives a `QuasiMonotoneLimiter` constant bounds.
  For example, after `set_bounds!(limiter, 0, Inf)`, `apply_limiter!` removes negative values,
  except in an element with a negative mean or without a node of positive density.
- ![][badge-🐛bugfix] A `QuasiMonotoneLimiter` now works on several GPUs.
- ![][badge-🐛bugfix] On several processes with the data layout `VIJHF`,
  a `QuasiMonotoneLimiter` now uses the correct bounds for every tracer.
  Results change for each tracer after the first.
- ![][badge-🐛bugfix] A `QuasiMonotoneLimiter` now works on spaces
  with one horizontal dimension, such as an x-z plane.
- ![][badge-🐛bugfix] If an element does not converge,
  a `QuasiMonotoneLimiter` with `NoConvergenceStats()` no longer stops with an error.
  On a CPU, it prints a warning, unless `warn = false`.
- ![][badge-🐛bugfix] The product of two `FieldMatrix`es can now have entries
  that only depend on `UniformScaling`s or `DiagonalMatrixRow`s. Such a product
  used to throw an "Invalid FieldMatrix entry" error.
- ![][badge-🚀performance] On GPUs, a masked loop is now launched for the
  columns that its `IJHMask` leaves active, not for all columns. This covers
  `DataLayouts.foreach_column`, `foreach_point`, and the `Field` broadcasts,
  operators, integrals, and solvers built on them. `maxwaves` caps the waves of
  active slices only. The launch matches an unmasked loop over those slices. A
  masked loop without active columns launches no kernel. Unmasked launches are
  unchanged. An `IJHMask` now also keeps its number of active columns on the
  host, which `DataLayouts.num_active_columns` gives.
- ![][badge-🚀performance] `launch_configuration` now ranks block sizes by the
  fewest rounds of blocks, then by the most threads. A partial last round takes
  as long as a full one. This applies only when every item of a non-strict GPU
  launch can have its own thread within the wave cap. Only grid and block sizes
  change.
- ![][badge-🚀performance] Before a GPU slice loop is launched, the host only
  infers the slices of its function when `DataLayouts.required_shared_memory` or
  `DataLayouts.slice_parameter` of that function can be something other than
  `nothing`, as when the function has its own method. Pointwise broadcasts and
  other loops without such methods compile less host code before their first
  launch.
- ![][badge-✨feature/enhancement] `InputOutput.write!` and `read_field` take an
  `index` to store fields on one space along a growable dimension.
- ![][badge-✨feature/enhancement] `InputOutput.write!` of a `Field` or a
  `FieldVector` takes `create_dataset_kwargs`, passed to HDF5.jl's
  `create_dataset`. For example, you can pass `(; shuffle = true, deflate = 4)`
  to compress the field.

v1.2.1
-------

- ![][badge-🚀performance] Make CUDA `DataLayouts.is_subscope` O(1) and mark
  `ThisSubBlock` constructors `@inline`, removing recursive `is_subscope` and
  constructor dispatch from host kernel launches on multi-field
  `foreach_column` loops.
- ![][badge-🐛bugfix] Mask `DataLayouts.synchronize(::ThisSubBlock{N})` to the
  calling thread's active sub-warp lanes (`subwarp_lanes`) for `N <= 32`,
  satisfying CUDA's `__syncwarp(mask)` contract under partial warps and
  divergent sibling sub-warps.

v1.2.0
-------

- ![][badge-✨feature/enhancement] `Operators` adds metric-free difference
  operators (`FaceDifferenceF2C`, `CenterDifferenceC2F`), a stretched-grid
  third-order upwind reconstruction (`Upwind3rdOrderFaceIncrementC2F`), and the
  Zalesak flux-correction ratio (`zalesak_ratio`) for fused `foreach_column`
  loops.
- ![][badge-✨feature/enhancement] The new `ColumnSolvers` module provides
  fusion-based column solvers built on `DataLayouts.foreach_column`,
  `Operators`, and batched `MatrixFields.single_field_solve!`:
  `implicit_vertical_diffusion!` (conservative backward-Euler vertical
  diffusion with prescribed boundary fluxes and an optional output of the
  realized face fluxes), `implicit_vertical_transport!`
  (implicit donor-cell vertical transport with third-order antidiffusive flux
  and Zalesak FCT limiting), and `integrate_column_mass_flux!`
  (mass-weighted column projection and top-down flux integration).
- ![][badge-🐛bugfix] Under MPI, `InputOutput.HDF5Writer` with `overwrite = false`
  no longer hangs when the processes disagree on whether the file exists.
- ![][badge-🐛bugfix] Masked fields written by `InputOutput.HDF5Writer` under MPI
  can be read back.
- ![][badge-🐛bugfix] A field on a `PointSpace` whose element type differs from
  that of the space can be read back.
- ![][badge-🐛bugfix] `InputOutput.HDF5Writer` with `overwrite = false` can write
  fields to an existing file. The grids already in it are reused when they
  match, and otherwise writing throws an error.
- ![][badge-🐛bugfix] On GPUs of compute capability below 7.0 (such as the P100),
  `DataLayouts.foreach_slice` and its variants ignore `maxregs`. For these GPUs,
  ptxas miscompiles some capped kernels, whose results vary between runs.
- ![][badge-✨feature/enhancement] `DataLayouts.foreach_slice` and its variants
  take a `maxwaves` keyword. On GPUs, it caps the number of waves of blocks in
  the kernel launch of a loop, as `maxregs` caps the registers per thread. A
  launch never has more blocks than the device's maximum grid size, however
  many waves are allowed.
- ![][badge-🚀performance] GPU kernels launch up to 16 waves of blocks by default
  instead of 1 (`CLIMA_CUDA_MAX_WAVES` sets another number), which balances the
  loads of blocks whose slices take different times.
- ![][badge-🚀performance] On GPUs, a loop gives each slice a sub-block of 96
  threads instead of 128 if 96 threads cover the slice in as many rounds. This
  holds for slices of 65 to 96 or 129 to 192 points, such as columns of 80 cell
  faces. Fewer warps of each block are then idle, and more blocks fit on each
  multiprocessor.
- ![][badge-🚀performance] On 2D spaces, `Spaces.weighted_dss!` and
  `Topologies.dss!` compute the DSS at the nodes of local vertices and interior
  faces in place, in one pass, as on 1D spaces
  (`Topologies.dss_local_in_place!`). The values at each shared node are
  transformed, summed in the same order as before, and transformed back. Only
  the nodes shared with other processes (the ghost nodes) go through the DSS
  buffer (`Topologies.dss_transform_ghost!` and
  `Topologies.dss_untransform_ghost!`). The buffer stores values only at these
  nodes, so it stores none on a single process. Results are unchanged with one
  exception: the weighted DSS leaves the values on the boundary faces of a
  non-periodic domain as they are. It used to transform them and transform them
  back, which could change vectors by roundoff. The weighted DSS of scalars, and
  of Tuples and NamedTuples that hold no vectors, reads no local geometry.
- ![][badge-💥breaking] The internal DSS phase functions that the one-pass DSS
  replaces are removed (`Topologies.dss_transform!`, `dss_untransform!`,
  `dss_load_perimeter_data!`, `dss_unload_perimeter_data!`, `dss_local!`,
  `dss_local_ghost!`, and `dss_ghost!`). So are `Spaces.perimeter` and the
  `internal_elems` and `perimeter_elems` fields of `Topologies.Topology2D`.
  Besides its graph context and its send and receive buffers, the fields of
  `Topologies.DSSBuffer` are `ghost_data`, `send_nodes`, `recv_nodes`,
  `buf_offset`, `recv_node_offset`, `recv_node_rows`, `ghost_vertex_nodes`, and
  `ghost_face_nodes`. `Topologies.DSSBuffer` also has one type parameter less.
  Code that called the removed functions to avoid loading the local geometry can
  call `Spaces.weighted_dss!` instead. Without a DSS buffer, the weighted DSS
  throws an `ArgumentError` on a space that shares nodes with other processes.

v1.1.0
-------

- ![][badge-✨feature/enhancement] `Spaces.create_dss_buffer(field1, field2, ...)`
  returns a `Topologies.MultiDSSBuffer`, whose per-field buffers share one send
  buffer, one receive buffer, and one graph context, so that
  `Spaces.weighted_dss!((field1, field2) => buffer)` and the three-phase
  functions (`weighted_dss_start!`, `weighted_dss_internal!`,
  `weighted_dss_ghost!`) post one message per neighboring process for all
  fields. `Spaces.weighted_dss!(Y, buffer)` accepts a `FieldVector` with such a
  buffer. The fields must share the communications context, the neighboring
  processes, and the floating-point type. `DSSBuffer` has new fields
  (`buf_offset`, `recv_target_idx`, `recv_target_offset`, `recv_target_rows`)
  and one more type parameter, and its `recv_buf_idx` is a host `Matrix{Int}`.
- ![][badge-🚀performance] On CUDA, the DSS halo exchange synchronizes the
  device once before the sends and once after the receives; the multi-field
  `Spaces.weighted_dss!` fills all send buffers before it starts any exchange.
- ![][badge-🐛bugfix] On CUDA, `Topologies.load_from_recv_buffer!` adds the
  received values of each node in the order of the CPU loop, so distributed
  DSS results are deterministic and match the CPU results bitwise.

v1.0.10
-------

- ![][badge-🐛bugfix] On CPUs, the `MatrixFields` solvers no longer allocate the
  factors of a band matrix on the heap when bounds checking is on (e.g., in
  `Pkg.test`).
- ![][badge-🚀performance] Constant propagation is disabled on some functions that
  only pass their arguments along (e.g., the construction, copying, and
  evaluation of Field and operator broadcasts, data layout plumbing, and
  `MatrixFields` solver setup), which reduces compilation time.

v1.0.9
-------

- ![][badge-✨feature/enhancement] ClimaCore supports Julia 1.13, LLVM 10, and CUDA 6.5.
  The minimum compatible versions of HDF5 (0.17), LLVM (9.4), MultiBroadcastFusion (0.3.5),
  and UnrolledUtilities (0.1.13) are raised.
- ![][badge-✨feature/enhancement] `column_reduce!`, `column_accumulate!`, and
  the `MatrixFields` single and block diagonal solvers loop over columns with
  `DataLayouts.foreach_column`, so the threads of each column share its work on
  GPUs: associative operators are reduced and accumulated with warp shuffles
  (through the new `DataLayouts.fold_points` and `DataLayouts.scan_points`),
  tri-diagonal systems are solved by parallel cyclic reduction, and the block
  diagonal solver solves all of its band matrices in one loop when they fit in
  the parameter memory of a GPU kernel.
- ![][badge-✨feature/enhancement] `DataLayouts.foreach_slice` and its variants
  take a `serial` keyword, which gives every slice one thread (e.g., for scans
  with operators that are not associative), except in a loop over one slice
  inside another slice loop, which keeps the threads of the outer slice.
- ![][badge-✨feature/enhancement] The `MatrixFields` solvers support band
  matrices with any numbers of diagonals through a generic form of Gaussian
  elimination, instead of only tri-diagonal and penta-diagonal matrices.
- ![][badge-🚀performance] On CPUs, `column_reduce!` vectorizes unmasked
  reductions and inlines their reads, which speeds up `max` and `min`.
- ![][badge-🔥behavioralΔ] Column reductions and accumulations with associative
  operators (like `column_integral_definite!` and `column_integral_indefinite!`)
  are regrouped on GPUs, and CPU reductions either interleave accumulators or
  use `@simd` loops, so their results can change up to roundoff.
- ![][badge-🔥behavioralΔ] `MatrixFields.single_field_solve!` needs no cache, so
  `MatrixFields.single_field_solver_cache` returns `nothing`, which
  `single_field_solve!(cache, x, A, b)` ignores.
- ![][badge-✨feature/enhancement] On GPUs, `MatrixFields.field_matrix_solve!`
  runs in one kernel, unless its algorithm stores Fields or logs debug
  information, it only solves band matrices that are not tridiagonal (whose
  solves take one thread per column in loops of their own), or its arguments do
  not fit in kernel parameter memory.
- ![][badge-🔥behavioralΔ] `StationaryIterativeSolve` without a preconditioner or
  with a diagonal one stores each increment of `x` before updating `x`, which
  removes a data race on GPUs. The update used to read values of `x` that it had
  already updated (always on CPUs, and depending on the order of threads on
  GPUs), which converged faster than the documented iteration, so these solves
  can need more iterations on both CPUs and GPUs.
- ![][badge-🔥behavioralΔ] The `MatrixFields` solver algorithms have no caches,
  so `run_field_matrix_solver!(alg, x, A, b)` and
  `check_field_matrix_solver(alg, A, b)` take none. A `FieldMatrixSolver` only
  keeps the previous solution of correlated solves and a pool of temporaries
  that is allocated once. Every algorithm defines `band_solve_steps`, from which
  a fused GPU kernel finds its shared memory.
- ![][badge-🚀performance] `StationaryIterativeSolve` starts from
  `x[1] = inv(P) * b` when `x[0]` is zero, instead of computing the residual of
  `x[0]`. The `MatrixFields` solvers skip solves whose right-hand sides are zero
  by structure, and products with their solutions.
  `SchurComplementReductionSolve` only solves for the entries of `inv(A₁₁) * b₁`
  that its Schur complement reads. The results change only by the signs of
  zeros.
- ![][badge-🐛bugfix] Inside a GPU loop over columns, the output of
  `column_reduce!` into a temporary with a single point is stored by every
  thread of the column, so that every thread reads its value; only the thread
  that owned the point used to write it.
- ![][badge-🐛bugfix] `ClimaComms.context` and `ClimaComms.device` no longer
  throw a `TypeError` for every nonempty `FieldVector`. They return the context
  and device of the first `Field` at any nesting depth that is not a
  `PointField`, or else of the first `PointField`, and throw an error for a
  `FieldVector` without a `Field`.
- ![][badge-🐛bugfix] On Julia 1.12 and later, a GPU loop over slices whose
  operator buffers exceed its level of shared memory (e.g., a `foreach_slab`
  with a `LumpedRestriction` of a temporary, which `shmem = Val(:auto)` launches
  without shared memory) is compiled again at the next level, as on Julia 1.11,
  instead of throwing the `InvalidIRError` of the first compilation.

v1.0.8
-------

- ![][badge-🐛bugfix] Temporaries in a loop over slices (e.g., `temp = @. 10 * x`
  or `ᶠtemp = @. ᶠinterp(x)` in the function of `DataLayouts.foreach_column`,
  including operator matrices, vectors, and their levels) stay on the stack on
  CPUs, since the functions that allocate them, write them, or pass them to
  other broadcasts are inlined, and operators that read them copy them into
  immutable arrays; they used to be allocated on the heap in every column. A
  temporary that is passed to a function that is not inlined is still allocated
  on the heap.
- ![][badge-🐛bugfix] In a GPU loop over columns, whether a temporary is stored
  in the registers of its column is decided at compile time, so a temporary with
  a single point that is derived from a level of another temporary no longer
  makes the kernel allocate (and fail to compile) when that decision was left to
  run time.
- ![][badge-🐛bugfix] The scalar blocks of a `FieldMatrix` whose entries are
  covectors (e.g., the derivative of a scalar tendency with respect to a
  vertical velocity) are writable views of the matrix, like those of other
  `Tensor` entries; they used to be read-only copies, so a sparse automatic
  differentiation Jacobian in ClimaAtmos left them uninitialized. A name of all
  of the components of a `Tensor` entry (`@name(components.data)`) refers to the
  entry itself; it used to throw an error.
- ![][badge-✨feature/enhancement] Added
  `Meshes.BoundaryLayerHyperbolicTangentStretching(dz_surface, dz_top, z_pbl)`
  for two-scale hyperbolic tangent stretching that refines the boundary layer
  with scale height `z_pbl` while matching element spacing `dz_surface` at the
  surface and `dz_top` at the domain top.
- ![][badge-🐛bugfix] Stretched `IntervalMesh` constructors now depend on the
  domain only through its height. `GeneralizedExponentialStretching` and
  `HyperbolicTangentStretching` solved for the target spacings as fractions of
  the top coordinate rather than the domain height, and all three stretched
  rules placed `reverse_mode` faces outside the domain when its top was away
  from zero. `HyperbolicTangentStretching` and
  `GeneralizedExponentialStretching` evaluate their stretching functions
  without cancellation at the end faces, so `FT_solve = Float32` solves
  converge to their residual tolerances.
- ![][badge-🐛bugfix] `Meshes.truncate_mesh` fits its mesh to the parent faces
  between the bottom and top of `trunc_domain`, so it handles a raised bottom,
  and it accepts `reverse_mode` parents such as land meshes. Stretched meshes
  solved with an `FT_solve` narrower than the domain's float type end exactly at
  the domain bounds. `HyperbolicTangentStretching` throws an `ArgumentError` for
  `dz_surface ≥ (z_max - z_min) / nelems`, and `IntervalMesh(domain, faces)`
  requires at least two faces.
- ![][badge-🐛bugfix] `Limiters.QuasiMonotoneLimiter` treats a slab whose
  clipping moves no tracer mass as converged. A slab with no tracer mass, as is
  common for precipitation tracers, used to report a relative error of `NaN`
  and count as unconverged on every call. `apply_limiter!` warns only when some
  slab fails to converge, and its `min_tracer_mass` statistic is the minimum
  over slabs.
- ![][badge-🔥behavioralΔ] The default `tol` of `IntervalMesh` with
  `GeneralizedExponentialStretching` is
  `sqrt(eps(FT_solve)) * min(dz_bottom, dz_top)`, which places the end
  spacings to within ~1e-8 in Float64 and ~2e-4 in Float32. The previous
  default, an absolute residual tolerance of `1e-3`, left end-spacing errors of
  1% in shallow soil columns (2 m deep, 20 levels, 5 cm surface spacing). Faces
  of existing stretched meshes move by at most 0.4 mm in ClimaLand's soil
  configurations. Passing `tol = 1e-3` reproduces the previous meshes.

v1.0.7
-------

- ![][badge-✨feature/enhancement] Every argument of `DataLayouts.foreach_slice`
  and its variants can be a `Tuple` or `NamedTuple` of arguments, or a nested
  container of them, whose slices are passed to the loop's function in the same
  container, so that GPU loops can have more than 31 arguments.
- ![][badge-🐛bugfix] On GPUs, a reduction inside a loop over columns (e.g.,
  `sum` of a column in `foreach_column`) gives its result to every thread of the
  column; when the number of levels was not a power of two, some threads got a
  partial result.
- ![][badge-🐛bugfix] Inside a GPU loop over columns, a temporary with a single
  point (e.g., `@. 2 * ᶜbottom` with `ᶜbottom = Fields.level(ᶜtemp, 1)`, or the
  result of an operator on a column with one cell) is stored by every thread of
  the column, and every thread's copy is written, so that every thread reads its
  value; only the thread that owned the point used to write it.
- ![][badge-🐛bugfix] In a GPU loop over columns, a statement whose operators read
  a Field at neighboring levels (a Field of the loop or a buffer from `similar`)
  waits for the statements before it, which may have written the Field
  pointwise; it used to read the values of other threads without synchronizing.
  When its result is in registers, the statements after it also wait for its
  reads, so that they cannot overwrite the Field while other threads read it.
  Likewise, a statement that reads or writes a single point outside of
  registers (e.g., a level of a Field of the loop), or whose operators read a
  Field as a boundary value, waits for the statements before it, and the
  statements after it wait for it.
- ![][badge-🐛bugfix] The keys of `Utilities.Cache.OBJECT_CACHE` have one
  concrete type (`Utilities.Cache.ObjectKey`), so that looking up a memoized
  object (e.g., the rotation and DSS buffer of `cartesian_tensor_divergence!`,
  the scratch Fields of the DG Laplacian, or the DG connectivity and staging
  buffers) never allocates; a lookup with a `Tuple` key allocated when it met a
  different key with the same short hash.
- ![][badge-🔥behavioralΔ] `Utilities.Cache.clean_cache!(object)` also releases
  the objects that were cached for `object` (e.g., the buffers of operators on a
  grid).
- ![][badge-🚀performance] On GPUs, masked loops with one thread per slice deal
  their slices out to the warps of all blocks, so that the active slices of a
  mask run on every multiprocessor.
- ![][badge-🚀performance] On GPUs, the point views of a `DataLayout` have `Int`
  offsets, so that the offsets of the struct field views a kernel takes (e.g.,
  the entries of a `FieldVector`) fold into the immediate offsets of memory
  accesses, and the fields of a point share one address, which saves registers
  in kernels that read many fields.
- ![][badge-🚀performance] On GPUs, a fused loop whose shared buffers are known
  and exceed the `:medium` level (see the `shmem` keyword of
  `DataLayouts.foreach_slice`) gets exactly the shared memory that they need,
  instead of the `:large` or `:max` level, which leaves the rest of the shared
  memory of a multiprocessor to more blocks and the L1 cache. The buffers of
  spectral element operators on lower-precision data are sized for their values
  in the precision of the space.

v1.0.6
-------

- ![][badge-🔥behavioralΔ] Unmasked point loops use linear indices on CPUs too
  whenever every argument supports them, except over layouts whose sizes are
  all static, with several axes longer than 1 and an axis whose length is not a
  power of two. With `enumerate = Val(true)`, CPU loops then pass `Int` indices
  instead of `CartesianIndex`es. On CPUs, fills of layouts with dynamic sizes
  are up to 8x faster, and simple pointwise broadcasts up to about 4x faster.
- ![][badge-🚀performance] Masked GPU point loops, limiter kernels and DG
  kernels use 32-bit index arithmetic, with no 64-bit divisions.
- ![][badge-🚀performance] Points of CPU `Array`s are read and written at one
  linear index and stride through `DataLayouts.PointView`, like points of GPU
  kernel arrays, instead of through `SubArray`s.
- ![][badge-🚀performance] LLVM assumes that parent arrays have the extents
  fixed by their layout's type (`DataLayouts.assume_extents`), so CPU
  broadcasts keep constant strides even when `materialize!` is compiled
  separately from their construction, and fills of layouts whose sizes are all
  static are up to 34x faster on CPUs.
- ![][badge-🚀performance] Operator broadcasts compile with less work: internal
  rebuilds that are valid by construction do not compile array checks, finite
  difference applications skip two forwarding layers, stencil point updates are
  inferred without constant propagation, and MatrixFields band products
  evaluate their rows directly.
- ![][badge-🚀performance] `inv` of 2-tensors is inlined, speeding up CPU
  stencils that convert orthonormal vectors (e.g., `WVector`s).
- ![][badge-🐛bugfix] GPU kernels support at most 2^31 - 1 elements per array
  (not 2^32 - 1), the same limit as for slices per `DataLayouts.foreach_slice`:
  `LLVM.jl` can sign-extend 32-bit indices, so they should not use the sign bit.
- ![][badge-🚀performance] The CUDA extension stores operator buffers in dynamic
  shared memory, with co-live buffers at offsets known at compile time and every
  statement of a `DataLayouts.foreach_slice` body inlined, which makes fused
  finite difference bodies many times faster. The slice loops take an
  experimental `shmem` keyword (`Val(:auto)`, `Val(:none)`, `Val(:medium)`,
  `Val(:large)`, `Val(:max)`, or bytes per thread) that sets the most shared
  memory each slice is given; buffers that do not fit are recomputed, or the
  loop is launched at the next level with a warning. At the default
  `Val(:auto)` level, a broadcast whose operators cache nothing, or a loop body
  over slices of at most a warp, is launched without shared memory (leaving
  the memory of a multiprocessor to its L1 cache), and a loop body whose
  buffers exceed a level is compiled again at the next one. `similar` of a
  slice inside a loop body allocates a shared buffer that the next statement
  caching values retires. `Operators.apply_operators!` takes an optional
  `finish` argument that skips the barrier publishing its result, for fused
  loops that synchronize once per statement. `Restrict` can read
  register-resident arguments.
  The slice loops also take an experimental `maxregs` keyword (`Val(:auto)`,
  `Val(:none)`, or registers per thread) that caps the registers of a GPU
  kernel: no cap by default, and a count of the caller's choosing, which can
  speed up fused column loop bodies but slows down heavier pointwise bodies.

v1.0.5
-------

- ![][badge-✨feature/enhancement] Finite difference operators are now applied
  through the same `Operators.apply_operator` API as spectral element operators,
  one column at a time. A broadcast over several finite difference operators is
  evaluated in a single pass over each column whenever possible: operators whose
  arguments contain no other stencils are evaluated wherever they are read, and
  all other operators are evaluated once per column into registers instead of
  being recomputed at every point that reads them. Linear operators are applied
  as products with their band matrices. The CUDA extension no longer contains
  any finite difference kernels, so GPU evaluation goes through the generic slice
  loops with static shared memory, and the `CLIMA_FD_MAX_THREADS` environment
  variable has been removed. Since GPU index arithmetic is 32-bit, GPU kernels
  support at most 2^32 - 1 elements per array and 2^31 - 1 slices per
  `DataLayouts.foreach_slice` loop. Internal stencil methods no longer take
  horizontal indices, and `Operators.getidx`, the three-argument
  `Geometry.LocalGeometry(space, idx, hidx)`, `Geometry.mul_with_projection` and
  `Geometry.mul_return_type` have been removed.
- ![][badge-✨feature/enhancement] `GradientC2F`, `DivergenceC2F`, `CurlC2F` and
  `UpwindBiasedProductC2F` have their own `SetValue` boundary stencils again,
  which read the closest center of the argument that the operator already reads,
  so they no longer materialize lazy arguments (or, on GPUs, read the registers
  of other threads). `UpwindBiasedProductC2F` with a `SetValue` also accepts lazy
  velocities and an `Extrapolate` at the other boundary, and
  `MatrixFields.operator_matrix` supports these operators with a `SetValue`.
  Their constructors no longer return an `Operators.DirichletOperator` for a
  `SetValue`, and the `Operators.*_c2f_dirichlet` helpers now apply the
  `SetValue` stencils. `DirichletOperator` is only kept for backward
  compatibility, and it can be removed in a future breaking release.

v1.0.4
-------

- ![][badge-✨feature/enhancement] New `Limiters.PositivityLimiter`, the
  mean-preserving Zhang-Shu positivity limiter for DG states, applied with
  `apply_limiter!`. In each element it scales fields toward their means to
  enforce linear floors (e.g. `floors = (; ρ = 1e-6)`) and, optionally, a
  concave constraint `g(U, aux) ≥ g_min` (e.g. pressure). Element means are
  preserved exactly.

- ![][badge-🐛bugfix] The `PlaceholderSpace` infrastructure is replaced by a
  simpler `PlaceholderGrid`, which only stands in for grids in the arguments of
  GPU kernels launched from the host and is swapped out at the start of each
  kernel, so CPU and device-side broadcasts no longer pay for it. This fixes GPU
  compilation of some finite difference broadcasts (e.g., lazy `FCTZalesak`
  stencils), and spectral element operators now accept broadcasts that combine
  extruded fields with level fields (e.g., `@. gradh(field * level_field)`).

- ![][badge-✨feature/enhancement] `Remapping.PressureInterpolator` accepts
  `method = Remapping.LogLinearInPressure()` to interpolate linearly in log
  pressure. The default `Remapping.LinearInPressure()` interpolates linearly
  in pressure.

v1.0.3
-------

- ![][badge-🐛bugfix] Broadcasts over fields with different spaces now recursively
  traverse the entire expression tree to find the largest shared space. All input
  fields are checked against the shared space, with strict compatibility rules
  defined through `Grids.issubgrid` and `Spaces.issubspace`. Broadcast destinations
  can have different spaces from the inputs, as long as their sizes are consistent.

v1.0.2
-------

- ![][badge-✨feature/enhancement] New spectral element operator
  `Operators.LumpedRestriction(quadrature_style)`: within each element, it
  restricts a field onto the nodal basis of a lower-degree quadrature with a
  lumped mass matrix and interpolates the result back to the element's own
  quadrature points, so the output lives on the input's space and composes in
  one broadcast with other spectral operators (e.g.
  `@. lumped(norm_sqr(grad(f)))`). The default `GLL{2}` gives the bilinear
  corner basis; `GL{1}` gives the element mean. It reproduces constants and
  conserves every element's `WJ`-weighted integral exactly, and it removes the
  systematic excess of positive-definite gradient invariants like
  `norm_sqr(grad(f))` at element edges and corners that comes from the
  end-of-interval error of polynomial differentiation and that DSS cannot
  remove.

- ![][badge-🚀performance] Reduced compilation latency (TTFX) across grid/space
  construction, `DataLayout` and `Field` broadcasts, spectral and finite-difference
  operators, and `FieldVector` broadcasts by eliminating internal `Core.kwcall`
  forwarding layers and duplicate `ThisThreadPool` loop specializations in
  `DataLayouts`, making `is_cpu_linear_compatible` a compile-time check in
  `FieldVector` `copyto!`, avoiding union-splitting in
  `ExtrudedFiniteDifferenceGrid`, removing unused `LocalGeometry` constructions in
  `MatrixFields.multiply_matrix_at_index`, and precompiling single-threaded CPU
  contexts in `precompile_workload.jl`. The package image also shrinks by roughly
  20% (322 MB to 257 MB).

- ![][badge-🔥behavioralΔ] The `copyto!` methods for `Field`s and `DataLayout`s,
  including those for spectral and column-stencil operator broadcasts, take the
  optional `DataMask` as a third positional argument, `copyto!(dest, bc, mask)`,
  in place of the `mask` keyword argument. A multi-element tuple broadcast into
  a `DataLayout` writes only the points that the mask marks as active.

- ![][badge-🐛bugfix] Broadcasting a single-element tuple into a `FieldVector`,
  as in `Y .= (x,)`, no longer throws a `DimensionMismatch`. This is the form
  `Base.broadcastable` produces for custom scalar types, so it now behaves the
  same as `Y .= Ref(x)`. The `FieldVector`'s own `BlockedOneTo` axes were
  previously passed down to each leaf array unchanged.

v1.0.1
-------

- ![][badge-🚀performance] Restored the device-side grid types
  `Grids.DeviceFiniteDifferenceGrid`, `Grids.DeviceExtrudedFiniteDifferenceGrid`,
  `Grids.DeviceSpectralElementGrid1D`, `Grids.DeviceSpectralElementGrid2D` and
  `Topologies.DeviceIntervalTopology`, which v1.0.0 removed in favour of adapting
  the host grids into GPU kernels. Host grids are mutable again, so a grid sits
  behind one pointer in a space rather than inline: an extruded cubed sphere space
  goes from 176 bytes back to 8, and every `Field` and `Broadcasted` node holding
  one shrinks with it. Downstream code that builds operator and `FieldVector`
  broadcasts compiles roughly twice as fast, back to its v0.16.1 speed
  (`perf/grid_compile_repro.jl`). Run time and ClimaCore's own precompile time are
  unaffected.


v1.0.0
-------

ClimaCore's first stable release. Names that are neither exported nor documented
remain internal and may change in any release. Apart from the removals listed
below, v1.0.0 is API-identical to v0.16.2.

- ![][badge-💥breaking] Removed the `ClimaCoreMakie` and `ClimaCorePlots`
  packages under `lib/`. Both had been deprecated shims since v0.16.0: the Makie
  recipes live in ClimaCore's `ClimaCoreMakieExt` extension and the Plots recipes
  in its `ClimaCoreRecipesBaseExt` extension, and both extensions load
  automatically once ClimaCore and the corresponding plotting package are loaded.
  Drop the dependency and call `ClimaCore.Visualize.fieldheatmap` (and friends)
  or `Plots.plot(field)` directly. `ClimaCoreTempestRemap` and `ClimaCoreSpectra`
  are unaffected and remain in `lib/`.

- ![][badge-💥breaking] Removed the backwards-compatibility shims and
  deprecated aliases that the rewrites of the last few releases left behind.
  Every one of them had a direct replacement, listed below; nothing else about
  the API changes.
  - `Geometry`: `AxisTensor{T, N, B, S}` → `Tensor{N, T, B, S}` (the `T` and
    `N` parameters are swapped), `AxisVector{T, A, S}` →
    `Tensor{1, T, Tuple{A}, S}`, `Axis2Tensor{T, B, S}` → `Tensor{2, T, B, S}`,
    `AxisTensor(bases, components)` → `Tensor(components, bases)`, and
    `Geometry.components(x)` → `parent(x)` for tensors (the `AbstractPoint`
    method of `components` is unchanged). The generic axis aliases
    `CovariantAxis{I}`, `ContravariantAxis{I}`, `LocalAxis{I}` and
    `CartesianAxis{I}` are gone; use the concrete `Components{...}` aliases
    that name their indices, e.g. `Contravariant12Axis` for
    `ContravariantAxis{(1, 2)}`.
  - `DataLayouts`: `AbstractData{T}` → `DataLayout{T}`; the `IJFH{T, Nij}` and
    `IJHF{T, Nij}` aliases for `Nv = 1` layouts → `VIJFH{T, 1, Nij, Nij, nothing}`
    and `VIJHF{T, 1, Nij, Nij, nothing}`; and the "universal index" methods that
    accepted a 5-dimensional `CartesianIndex` → the 4-dimensional
    `CartesianIndex(v, i, j, h)`. `AbstractData`, `IJFH` and `IJHF` are no
    longer exported by `DataLayouts`.
  - `Operators`: `WeakDivergence`/`WeakGradient`/`WeakCurl` →
    `Divergence{WeakForm}`/`Gradient{WeakForm}`/`Curl{WeakForm}`;
    `LeftBiasedC2F`/`LeftBiasedF2C`/`RightBiasedC2F`/`RightBiasedF2C` →
    `BottomBiasedC2F`/`BottomBiasedF2C`/`TopBiasedC2F`/`TopBiasedF2C`; and
    `FirstOrderOneSided`/`ThirdOrderOneSided` → `Extrapolate{0}`/`Extrapolate{1}`
    (which are not numerically identical to the boundary conditions the old
    names originally named — see the v0.16.0 entry).
  - `Fields`: `ColumnField` → `FiniteDifferenceField`, and the no-index
    `level(field)` fallback → `level(field, v)`.
  - The "point cloud" names deprecated in v0.16.0: `Grids.PointCloudGrid` →
    `Grids.MultiPointGrid`, `Grids.ExtrudedPointCloudGrid` →
    `Grids.ExtrudedMultiPointGrid`, `Spaces.PointCloudSpace` →
    `Spaces.MultiPointSpace`, `CommonGrids.PointColumnEnsembleGrid` →
    `CommonGrids.MultiColumnGrid`, and `CommonSpaces.PointColumnEnsembleSpace` →
    `CommonSpaces.MultiColumnSpace`.
  - `MatrixFields`: the `⋅` alias for `MultiplyColumnwiseBandMatrixField()` →
    `*`, which has denoted matrix multiplication since v0.14.27. `⋅` is no
    longer exported by `MatrixFields`.
  - The mesh-only constructors deprecated in v0.14.10:
    `Topologies.IntervalTopology(mesh)`, `Spaces.FaceFiniteDifferenceSpace(mesh)`,
    `Spaces.CenterFiniteDifferenceSpace(mesh)` and
    `Grids.FiniteDifferenceGrid(mesh)` → the two-argument forms that take a
    `ClimaComms.AbstractDevice` first.
  - The `RecursiveApply` module (`⊞`, `⊟`, `⊠`, `radd`, `rsub`, `rmul`, `rdiv`,
    `rzero`, `rmin`, `rmax`, `rpromote_type`), a compatibility layer over the
    `AutoBroadcaster` wrappers since v0.14.52. Wrap the arguments with
    `Utilities.add_auto_broadcasters`, apply the ordinary function, and unwrap
    the result with `Utilities.drop_auto_broadcasters`; e.g. `x ⊞ y` becomes
    `drop_auto_broadcasters(add_auto_broadcasters(x) + add_auto_broadcasters(y))`,
    and `rzero(T)` becomes `drop_auto_broadcasters(zero(add_auto_broadcasters(T)))`.

  `Operators.get_node`, which lived at the end of `src/Operators/deprecated.jl`
  but was never deprecated, is also removed. Its only callers were the
  `Remapping` interpolation kernels, which now read the field directly with
  `field[v, i, j, h]` through the internal helper `Remapping.node_value`.

- [#2642](https://github.com/CliMA/ClimaCore.jl/pull/2642) Ensured that all
  names used in downstream packages are documented.

- ![][badge-🐛bugfix] `Geometry.mul_return_type` promotes the storage type of a
  `Number * Tensor` (and `Tensor * Number`) product along with its element type,
  so that the return type is the one `*` produces. Previously a `Float` tensor
  times a `Dual` scalar reported `Dual` elements with `Float` storage, and a
  broadcast that had to be materialized into an intermediate field — for
  example `WVector(∇ᵥ(I(θ))).components.data.:1` over a `Dual`-valued `θ`, where
  the composed stencil becomes a band-matrix product with `Float` coefficients —
  allocated that intermediate with the `Float` element type and then failed to
  write the `Dual` values into it.

- The device-side grid types
  `Grids.DeviceFiniteDifferenceGrid`, `Grids.DeviceExtrudedFiniteDifferenceGrid`,
  `Grids.DeviceSpectralElementGrid1D`, `Grids.DeviceSpectralElementGrid2D` and
  `Topologies.DeviceIntervalTopology` are removed.

- ![][badge-✨feature/enhancement] `Spaces.MultiPointSpace` implements
  `Spaces.quadrature_style`, `Spaces.node_horizontal_length_scale`,
  `Spaces.all_nodes`, `MatrixFields.all_columns`, and
  `MatrixFields.field2arrays`.

- ![][badge-🔥behavioralΔ] `Grids.MultiPointGrid` uses an identity horizontal
  metric (`∂x∂ξ = I`, `J = WJ = 1`) instead of the sphere metric, and no longer
  rejects points at the poles.

v0.16.2
-------

- [#2622](https://github.com/CliMA/ClimaCore.jl/pull/2622) Rewrote the documentation as a
  Diátaxis suite (tutorials, how-to guides, explanation pages, and curated reference
  pages), revised the docstrings and code comments across the code base, and rewrote
  the README.
- ![][badge-✨feature/enhancement] `Remapping.PressureInterpolator` supports
  `MultiColumnFiniteDifferenceSpace`, so fields on multiple independent columns
  can be interpolated to pressure coordinates like fields on extruded or
  single-column spaces.

v0.16.1
-------
- Bugfixes for compatibilty with CUDA.jl v6 [2628](https://github.com/CliMA/ClimaCore.jl/pull/2628)

v0.16.0
-------

- ![][badge-✨feature/enhancement] The `CommonGrids` and `CommonSpaces`
  constructors that build a horizontal spectral-element grid
  (`ExtrudedCubedSphereGrid`, `CubedSphereGrid`, `Box3DGrid`, `SliceXZGrid`,
  `RectangleXYGrid` and the matching `*Space` constructors) accept a
  `discretization` keyword and forward it to the grid, so a discontinuous
  space is built with `discretization = Grids.DG()`; when omitted, the
  discretization follows the quadrature as for the grid constructors. The
  `Spaces.SpectralElementSpace1D` / `SpectralElementSpace2D` docstrings name
  the keywords they forward, and `examples/plane/bickleyjet.jl` builds both of
  its spaces with `CommonSpaces.RectangleXYSpace` instead of assembling the
  domain, mesh and topology by hand.
  PR [2621](https://github.com/CliMA/ClimaCore.jl/pull/2621)

- ![][badge-🔥behavioralΔ] The two Bickley-jet examples `examples/plane/
  bickleyjet_cg.jl` and `examples/plane/bickleyjet_dg.jl` are replaced by the
  single driver `examples/plane/bickleyjet.jl`, which takes the
  discretization as its first argument (`cg` or `dg`, then the numerical-flux
  name and an optional `noslip`). The prognostic equations, physical flux,
  initial condition and diagnostics are shared; the only structural difference
  is the space's `discretization` and the `Operators.tendency_completion` built
  from it, so the tendency function is written once.

- ![][badge-🔥behavioralΔ] The DG scalar Laplacian
  (`Operators.scalar_laplacian` on `Grids.DG()` spaces, and
  `Operators.sipg_laplacian_tendency`) is now the symmetric interior-penalty
  (SIPG) discretization. It previously omitted the adjoint-consistency term
  `−∫_f {{κ∇v}}·n̂[[q]]`, which made it the incomplete (IIPG) form - with
  symmetry enforced, the methods are now labelled SIPG.

- ![][badge-💥breaking] `Operators.sipg_penalty_parameter(κ, space)` returns a
  `Field` rather than a scalar, takes a `weight` keyword argument, and is
  joined by the in-place `Operators.sipg_penalty_parameter!(τ, κ; weight)`.

- ![][badge-💥breaking] The Galerkin discretization of a spectral-element grid
  is represented by the singleton types `Grids.CG()` (the default) and
  `Grids.DG()`: construct `SpectralElementGrid1D`/`SpectralElementGrid2D` (and
  the corresponding `Spaces` constructors) with `discretization = Grids.DG()`,
  and read it back with `Grids.discretization(grid)` /
  `Spaces.discretization(space)`, which discretization-dependent code can
  dispatch on. This replaces the Boolean `discontinuous = true` grid keyword.
  The discretization is a type parameter of these grids rather than a field, so
  it is inferrable and the methods dispatching on it resolve statically; code
  that spells out their type parameters positionally needs one more parameter.
  Omitting the keyword follows the quadrature: `CG()` when its nodes are shared
  across element boundaries (`Quadratures.requires_dss`, e.g. GLL) and `DG()`
  otherwise, so a single-node horizontal space stays discontinuous. Passing
  `CG()` explicitly with a quadrature that cannot represent a continuous space
  raises an `ArgumentError` rather than being silently downgraded. On a `DG()` grid
  `Spaces.weighted_dss!` (and its `start!`/`internal!`/`ghost!` split) is a
  no-op, `Spaces.create_dss_buffer` returns `nothing`, and no DSS weights are
  computed; `Grids.is_continuous` / `Spaces.is_continuous` report the
  discretization, so models can gate DSS on the space itself rather than on the
  quadrature type. The discretization is part of the grid cache key, forwards
  through `Grids.LevelGrid`, and is serialized by `InputOutput` (grids in files
  without the attribute read back as continuous).
  PR [2599](https://github.com/CliMA/ClimaCore.jl/pull/2599)

- ![][badge-✨feature/enhancement] Added horizontal discontinuous-Galerkin (DG)
  operator support. The discretization-generic machinery lives in
  `src/Operators/numericalflux.jl`: interior- and boundary-face numerical
  fluxes (`Operators.add_numerical_flux_interior!` and
  `add_numerical_flux_boundary!`) and symmetric face liftings
  (`add_lifting_flux_interior!`) on pure-2D and extruded (1D and 2D
  horizontal) spectral-element spaces, the flux-differencing (split-form /
  FDDG) volume divergence of Souza et al. (2023), and the device-resident
  `DGConnectivity` face buffer. A generic flux library lives in
  `src/Operators/dg_fluxes.jl`: `CentralNumericalFlux`,
  `RusanovNumericalFlux`, central-lifting and jump-penalty face functions, and
  an SIPG Laplacian for optional scale-selective dissipation.
  Equation-set-specific fluxes (compressible Euler with Cartesian momentum
  components) are example code. The face operators run on CPU and CUDA (with
  kernels in the `ClimaCoreCUDAExt` extension) and on distributed (MPI)
  `Topology2D` spaces, where each rank completes its rank-boundary
  (`Topologies.ghost_faces`) side through a face-strip halo exchange
  (`Topologies.GhostFaceExchange`) that ships only the `Nq` face-node values
  per face. Several operators in one tendency evaluation can share a single
  exchange by passing the handle returned by
  `Operators.start_dg_ghost_exchange(args...)` as a leading argument. Covered
  by 2- and 3-rank CPU and CUDA tests.
  PRs [2602](https://github.com/CliMA/ClimaCore.jl/pull/2602),
  [2603](https://github.com/CliMA/ClimaCore.jl/pull/2603)

- ![][badge-✨feature/enhancement] Added the model-level CG↔DG switch
  `Operators.tendency_completion` / `Operators.complete_tendency!`: a tendency
  written as an element-local weak form plus one completion call runs on both
  discretizations, with the completion object built once from the space —
  `Spaces.weighted_dss!` on continuous spaces, the mass-weighted DG interface
  (and optional boundary) numerical fluxes on `Grids.DG()` spaces. The tendency
  may be a `Field` on either discretization, or a `FieldVector` on a continuous
  one, where the completion is a single batched `Spaces.weighted_dss!` over all
  components (which must agree on their discretization). On a discontinuous
  space it must be one `Field` with a composite (e.g. `NamedTuple`) eltype,
  since the interface numerical flux is evaluated on the whole state at a face
  node. The CG↔DG Bickley-jet integration test runs one shallow-water tendency
  on both discretizations through this switch.

- ![][badge-✨feature/enhancement] Added `Operators.Outflow(; order = 0)`, a
  physically named convenience constructor for advection-operator outflow
  boundary conditions: it returns `Operators.Extrapolate{order}()`, an
  order-`order` extrapolation from the interior whose order-0 case is the
  zero-normal-gradient closure, so `Outflow() === Extrapolate{0}()` and
  `Outflow(; order = 2) === Extrapolate{2}()`. Additive only; `Extrapolate`
  remains the numerical primitive and nothing changes for existing code.

- ![][badge-💥breaking] `Operators.AbstractBoundaryCondition` is
  specialized into `Operators.VerticalBoundaryCondition` (the boundary
  conditions of the vertical finite-difference operators, e.g. `SetValue`,
  `Extrapolate`) and `Operators.HorizontalBoundaryCondition` (those of the
  horizontal DG numerical-flux operators, e.g. `ReflectingWallBC`), so the two
  families are distinct at the type level. Passing a boundary condition to an
  operator of the other family now fails at dispatch with an error naming the
  mismatch. Custom boundary conditions must subtype the family they implement:
  the finite-difference stencil defaults now dispatch on
  `VerticalBoundaryCondition`, so a pre-existing direct subtype of
  `AbstractBoundaryCondition` fails with a `MethodError` (in
  `left_interior_idx`/`right_interior_idx`) or, when `boundary_width` is
  undefined, the generic invalid-boundary-condition error.

- ![][badge-✨feature/enhancement] Added the horizontal Laplacian atoms
  `Operators.scalar_laplacian`, `Operators.scalar_laplacian!` and
  `Operators.vector_laplacian`, the building blocks of ∇⁴ hyperdiffusion. On
  continuous (CG) spaces the returning forms give lazy, element-local operator
  expressions that fuse into consuming broadcasts; materialized intermediates
  must be made continuous with `Spaces.weighted_dss!` between passes (batch
  several intermediates into one call to share the ghost exchange). On
  discontinuous (DG) spaces `scalar_laplacian` includes the interior-penalty
  face corrections itself and `weighted_dss!` is a no-op, so one calling
  sequence serves both discretizations (`vector_laplacian` is not yet
  implemented for DG). `Operators.scalar_laplacian!(out, χ; weight)` writes the
  result into a caller-owned field and is allocation-free on both
  discretizations, so it is the form to use in a tendency; `out` may alias `χ`.
  Each call to the returning `scalar_laplacian` owns its result — freshly
  allocated on DG — so any number of results may be live at once. On DG the
  gradient and a materialized lazy argument live in scratch fields keyed on the
  space's grid (released by the zero-argument `Utilities.Cache.clean_cache!()`),
  and the in-place `Operators.sipg_laplacian_tendency!` writes the tendency into
  a caller-owned field. The hybrid example's hyperdiffusion is rewritten on top
  of these atoms.
  PR [2606](https://github.com/CliMA/ClimaCore.jl/pull/2606)
- ![][badge-🚀performance] FieldVector broadcasts on GPU flatten to linear
  indexing when the destination and every array in the broadcast have the
  same shape and are `IndexLinear` (dense arrays and contiguous views),
  bypassing CUDA.jl's N-dimensional Cartesian index computation (measured 3×
  faster vector updates in a baroclinic-wave benchmark); in-place updates
  like `x .-= dx` preserve destination identity through the flattening, so
  they no longer allocate a defensive aliasing copy (previously 7.85 GB of
  device allocations per step on a 63-level sphere, now zero). CPU broadcasts
  keep the standard path, which guarantees zero allocations.
  Spectral-element slab loops reserve half the shared memory per
  block (`MAX_SUBBLOCK_LAUNCH_THREADS` 256 → 128), and the eager
  finite-difference kernel packs 128 threads per block and queries the SM
  count from the device. The environment variables `CLIMA_CUDA_MAX_WAVES`,
  `CLIMA_FD_MAX_THREADS`, and `CLIMA_DSS_MAX_THREADS` (read once at module
  load) override launch-tuning defaults for experiments (see
  `perf/sweep_kernel_configs.jl`). `CLIMA_COLLECT_KERNEL_STATS` toggles the
  development-only per-launch statistics; it is a compile-time constant (read
  when the CUDA extension precompiles) so that the statistics block folds away
  and does not enter the kernel-launch type-stability contract.
  PR [2606](https://github.com/CliMA/ClimaCore.jl/pull/2606)
- ![][badge-✨feature/enhancement] Spectral element operators are now evaluated
  through the slice-loop primitives (`foreach_slab` and the other
  `DataLayouts.foreach_*` loops), so they can appear inside fused loop bodies
  alongside pointwise broadcasts: one loop on CPUs and one kernel launch on
  GPUs per fused body, replacing the hand-written CUDA spectral kernels.
  Statements in a fused body may read the results of the statements before
  them, both pointwise and through operators, and temporaries materialized
  inside a body are stored in per-thread registers. `Restrict` cannot read a
  register-resident argument on GPUs and now throws an error asking for the
  argument to be materialized outside the fused loop.
- ![][badge-🚀performance] Fused spectral element broadcasts compile with
  lower memory and run faster than the replaced implementation on CPUs, and
  slightly faster on GPUs.

- ![][badge-💥breaking] The advection operators' boundary treatment has been
  reworked around a generalized `Extrapolate{N}` boundary condition (also
  written `Extrapolate(N)`, with `Extrapolate() == Extrapolate{0}()`), which
  selects how the ghost points reached by the interior stencil are padded:
  every ghost point of a stencil takes the value extrapolated (with an
  order-`N` polynomial, `0 <= N <= 2`) from the `N + 1` interior points
  closest to the boundary, and the order is reduced where the stencil has
  fewer interior points in range (at a boundary face itself only 2 are in
  range, so the order there is at most 1; `UpwindBiasedProductC2F`'s 2-point
  stencil only ever has 1 in range, so every order reduces to closest-value
  padding for it). `Extrapolate` is now the only boundary condition the
  advection operators (`UpwindBiasedProductC2F`,
  `Upwind3rdOrderBiasedProductC2F`, `LinVanLeerC2F`, `FCTBorisBook`,
  `FCTZalesak`, and `TVDLimitedFluxC2F`) accept, and `Extrapolate{0}` is added
  to an operator's `bcs` when it is constructed with no boundary conditions.
  It replaces the one-sided conditions, which remain as deprecated aliases
  (`FirstOrderOneSided == Extrapolate{0}` and
  `ThirdOrderOneSided == Extrapolate{1}`). The aliases are **not**
  numerically identical to the old conditions: the old conditions replaced
  the whole stencil with fixed one-sided reconstructions at the two faces
  nearest each boundary, while `Extrapolate` keeps the interior stencil's
  upwinding and only pads its ghost points. At the face one in from a
  boundary, the results coincide exactly when the velocity at that face
  points toward the boundary (the old downwind-biased reconstruction is then
  also the upwind choice), and differ when it points into the domain: with
  inflow `v³` at the second-lowest face and centers `x₁, x₂, x₃` counted up
  from the boundary, `Upwind3rdOrderBiasedProductC2F` with
  `ThirdOrderOneSided` gave `v³ (4x₁ + 10x₂ - 2x₃) / 12` and now gives
  `v³ (x₁ + x₂) / 2` with `Extrapolate{1}`, while with `FirstOrderOneSided`
  it gave the first-order `v³ x₁` and now gives `v³ (2x₁ + x₂) / 3` with
  `Extrapolate{0}`. At the boundary face itself the old reconstructions
  reached one center beyond the boundary, so they were only meaningful under
  an enclosing operator that overrides the boundary face (e.g.
  `DivergenceF2C` with `SetValue`); `Extrapolate`'s ghost-point padding is
  well-defined there. User-supplied callable ghost-point reconstructions are
  no longer accepted. A boundary condition whose keyword name matches neither
  of the space's vertical boundary names is now an error at broadcast time
  (previously it was silently ignored), except for the default
  `(bottom, top)` pair of `Extrapolate{0}`s, which applies at any boundary
  names. An advection operator is rewritten
  as an operator-matrix multiply exactly when its interior stencil is linear
  in the advected argument (`Operators.has_linear_stencil`), with the
  ghost-point extrapolations folded into its matrix's boundary rows by
  multiplying the interior row with the matrix of extrapolation weights; all
  others are evaluated pointwise. Note that `Extrapolate` on
  `UpwindBiasedProductC2F` also changes meaning: it used to replicate the
  operator's *output* at the closest interior face (`U(v, x)[1/2] =
  U(v, x)[3/2]`), while it now pads the ghost *input*, so the boundary face
  evaluates to `v³[1/2] x[1]`. As before, the flux through the boundary
  itself should be imposed by the enclosing operator, e.g. `DivergenceF2C`
  with a `SetValue` boundary.

  On non-periodic domains, this changes results at the two faces nearest each
  boundary (with the default `Extrapolate{0}` padding):
  - `LinVanLeerC2F` previously used one-sided first-order upwind
    reconstructions there; it now uses the ghost-point-padded limited stencil.
  - `FCTBorisBook` previously returned a zero antidiffusive flux there, and it
    still does, since the padded ghost points make the one-sided difference on
    the boundary side vanish, and that difference bounds the corrected flux;
    its results are unchanged everywhere.
  - `FCTZalesak` and `TVDLimitedFluxC2F` previously forced their corrected or
    limited fluxes to zero there; they now compute the ghost-point-padded
    stencil instead.

  Two operators also change their calling convention. Since an advection
  operator advects a single center-valued argument, `FCTZalesak` now takes its
  two advected quantities as a single field with 2-tuple elements:
  `FCTZalesak.(A, Φ, Φᵗᵈ)` becomes `FCTZalesak.(A, tuple.(Φ, Φᵗᵈ))` (or
  `FCTZalesak(A, tuple(Φ, Φᵗᵈ))` inside `@.`). Broadcast arguments beyond the
  velocity and advected field are evaluated at the current face and passed
  through as is, so `TVDLimitedFluxC2F` now requires its upwinding velocity
  `𝓊` to be supplied as contravariant data: either a `Contravariant3Vector`
  field, or a scalar field holding the contravariant3 component, e.g.
  `Geometry.contravariant3.(u, Fields.local_geometry_field(face_space))`.

  `TVDLimitedFluxC2F`'s slope ratio `r` is now zero whenever the upwind slope
  is zero, even if the denominator `ϕ₊₁₂ - ϕ₋₁₂ + eps` is also zero (which
  happens when `ϕ₊₁₂ - ϕ₋₁₂` is exactly `-eps`, e.g. in regions where `ϕ` is
  flat up to roundoff, and previously produced `NaN` limited fluxes from
  `0 / 0`). `MatrixFields.operator_matrix` now reports every advection
  operator with a nonlinear stencil or boundary reconstruction (including
  `TVDLimitedFluxC2F`, which previously threw a `MethodError`) as a nonlinear
  operator that cannot be represented by a matrix.
  [2544](https://github.com/CliMA/ClimaCore.jl/pull/2544)

- ![][badge-🔥behavioralΔ] Broadcasts over the linear one-argument finite
  difference operators are now evaluated as operator-matrix multiplies:
  `@. op(arg)` is rewritten to multiply `arg` by `op`'s operator matrix
  (`MatrixFields.operator_matrix`), with value-fixing boundary conditions
  reapplied around the multiply by a `SetBoundaryOperator`. Two user-visible
  consequences:
  - A center-input operator (`InterpolateC2F`, `GradientC2F`, `DivergenceC2F`,
    `CurlC2F`, ...) constructed without a boundary condition produces a `NaN`
    matrix row at each boundary face, so the result there is `NaN`, just as it
    was on the pointwise stencil path; a forgotten boundary condition is still
    flagged at run time. This also applies to the explicit
    `MatrixFields.operator_matrix` API, whose boundary rows for a missing
    boundary condition were previously **zero**: they are now `NaN` rows.
  - `CurlC2F` results are now `Contravariant12Vector`s rather than
    `Contravariant123Vector`s with a structurally zero third component, since
    its operator matrix's rows produce the two nonzero components of the
    vertical curl contribution; `SetCurl` boundary values are projected onto
    the `Contravariant12` axis accordingly. Code that read the `u³` component
    of a `CurlC2F` result must drop it (it was always zero).

  Columns too short for a stencil's interior (e.g. a center-to-face operator
  on a single-level column, or a 4-point advection stencil on a 2-level
  column) are now supported: `Operators.window_bounds` clamps the overlapping
  boundary windows instead of rejecting them with an `AssertionError`, and
  every face is computed with the appropriate boundary row (the ghost-point
  extrapolations reduce their order to the interior points actually in
  range). When the two boundary windows overlap on such a column, the bottom
  (left) boundary condition always takes precedence: e.g. a two-sided
  `SetDivergence` on a single-level column, which prescribes two values for
  the one output point, applies the bottom value there. On GPUs, finite
  difference broadcasts over
  `MultiColumnFiniteDifferenceSpace` now use the eager
  one-thread-per-level kernel like the extruded and single-column families,
  instead of falling back to the one-thread-per-value kernel.
  [2544](https://github.com/CliMA/ClimaCore.jl/pull/2544)

- ![][badge-💥breaking] Removed the `Extrapolate` boundary condition from
  `GradientF2C`, where it replicated the operator's output at the closest
  interior point (`G(x)[1] = G(x)[2]`); it remains available on
  `DivergenceF2C`, where it keeps that replicate-output meaning
  (`D(v)[1] = D(v)[2]`), and on the interpolation operators `InterpolateC2F`
  and `WeightedInterpolateC2F`, where it copies the closest interior input.
  `GradientF2C` now accepts `SetGradient(v₀)`, which prescribes the gradient
  at the center closest to the boundary (with `v₀` projected onto the
  covariant 3 axis, as for `GradientC2F`). The finite-difference biased
  interpolation operators are named for the vertical direction they lean
  toward: `BottomBiasedC2F` and `BottomBiasedF2C` take the value below a node,
  `TopBiasedC2F` and `TopBiasedF2C` the value above. `LeftBiasedC2F`,
  `LeftBiasedF2C`, `RightBiasedC2F`, and `RightBiasedF2C` remain available as
  compatibility aliases.
  [2544](https://github.com/CliMA/ClimaCore.jl/pull/2544),
  [2608](https://github.com/CliMA/ClimaCore.jl/pull/2608)

- ![][badge-💥breaking] Removed unused finite difference operators and boundary
  conditions [2521](https://github.com/CliMA/ClimaCore.jl/pull/2521)
  - Removed `SetValue` from `GradientC2F`, `DivergenceC2F`, `CurlC2F` and
    `UpwindBiasedProductC2F`
  - Removed `SetGradient` from `InterpolateC2F` and `WeightedInterpolateC2F`
  - Removed the `AdvectionC2C`, `AdvectionF2F`, `FluxCorrectionC2C` and
    `FluxCorrectionF2F` operators
  - Removed the `UpwindBiasedGradient` operator, which had no downstream users
  - Removed the `LeftBiased3rdOrderC2F`, `LeftBiased3rdOrderF2C`,
    `RightBiased3rdOrderC2F` and `RightBiased3rdOrderF2C` operators, which had
    no downstream users (the C2F reconstructions survive as the interior
    stencil of `Upwind3rdOrderBiasedProductC2F`, which applies the left- or
    right-biased variant according to the sign of its velocity argument)

  Each of these can be written in terms of the remaining operators and boundary
  conditions; `test/Operators/finitedifference/unit_column.jl` contains a
  testset ("Boundary values and advection built from the primitive operators")
  that pins the replacement expressions for `SetValue` on `GradientC2F`,
  `DivergenceC2F` and `UpwindBiasedProductC2F`, and for the `AdvectionC2C`,
  `AdvectionF2F` and `FluxCorrectionC2C` stencils, against the stencil each
  reproduces (the remaining removals follow the same patterns). For
  example, a `SetValue(x₀)` boundary on `GradientC2F` is the same as
  `SetGradient(Covariant3Vector(2 * (x[1] - x₀)))`, and `AdvectionC2C(v, θ)` is
  `InterpolateF2C()(dot(Contravariant3Vector(v), GradientC2F()(θ)))`. The
  helper functions `Operators.gradient_c2f_dirichlet`,
  `Operators.divergence_c2f_dirichlet`, `Operators.curl_c2f_dirichlet` and
  `Operators.upwind_biased_product_c2f_dirichlet` build the removed `SetValue`
  replacements automatically (materializing their results, so they are
  migration aids rather than performance-sensitive building blocks), pass
  boundary values that are already boundary conditions through unchanged (so a
  Dirichlet value on one boundary can be combined with an explicit condition
  on the other), and requesting a `SetValue` from one of the four operators'
  constructors automatically returns an `Operators.DirichletOperator` that
  applies the matching helper when broadcast, so existing
  `GradientC2F(bottom = SetValue(x₀)).(x)`-style code keeps working. The
  replacement stencil is built lazily, so it fuses into an enclosing broadcast
  like a true operator application, but each application still materializes
  any lazy argument (the boundary rows need the argument's boundary levels)
  along with small level fields holding the boundary rows' values.
  `MatrixFields.operator_matrix` now reports `LinVanLeerC2F` as a
  nonlinear operator instead of failing with a `MethodError`.

- The "point cloud" types have been renamed to use the `Multi` prefix:
  - `Grids.PointCloudGrid` is now `Grids.MultiPointGrid`,
  - `Grids.ExtrudedPointCloudGrid` is `Grids.ExtrudedMultiPointGrid`,
  - `Spaces.PointCloudSpace` is now `Spaces.MultiPointSpace`,
  - `CommonGrids.PointColumnEnsembleGrid` is now `CommonGrids.MultiColumnGrid`,
  - `CommonSpaces.PointColumnEnsembleSpace` is now
    `CommonSpaces.MultiColumnSpace`.
  - The old names are available, but deprecated.
    [2611](https://github.com/CliMA/ClimaCore.jl/pull/2611)

- Support remapping and HDF5 reading/writing for
  `MultiColumnFiniteDifferenceSpace`
  [2596](https://github.com/CliMA/ClimaCore.jl/pull/2596)

- ![][badge-💥breaking] The plotting companion packages have been folded into
  package extensions, and the `ClimaCoreVTK` companion package has been deleted.
  Makie plotting has moved from `ClimaCoreMakie` into the `ClimaCoreMakieExt`
  extension, which loads automatically when one of the `Makie` backends is
  loaded, and the Plots recipes have moved from `ClimaCorePlots` into the
  `ClimaCoreRecipesBaseExt` extension, which loads automatically when both
  `ClimaCore` and `Plots` are loaded. `ClimaCoreVTK` was unmaintained and
  unused, and has been removed with no replacement.
  [2595](https://github.com/CliMA/ClimaCore.jl/pull/2595)

v0.15.3
-------

- ![][badge-💥breaking] Removed the SciML compatibility layer
  (`src/Fields/compat_diffeq.jl`) and the `RecursiveArrayTools` dependency.
  Nothing in ClimaCore, ClimaAtmos, ClimaLand, or ClimaCoupler uses it: all of
  them time-step with ClimaTimeSteppers, which dropped SciMLBase in 0.10.
  Passing a `Field` or `FieldVector` to an OrdinaryDiffEq integrator is no
  longer supported: the layer's eight `RecursiveArrayTools` methods are
  removed, and `recursive_bottom_eltype`, the only one ClimaCore itself used,
  is now `ClimaCore.Utilities.recursive_bottom_eltype`. Of the four `Base`
  methods the layer also carried, `any`, `similar(::F, ::Type{F})` and `vec`
  on `Field` are kept and are used beyond OrdinaryDiffEq; `vec` returns a
  vector over the field's values now, so its eltype is the field's rather than
  the backing array's. `muladd(x, ::Field)` is removed: it broadcast a two-argument
  `muladd` over scalars, which does not exist, so it has thrown a
  `MethodError` on every call since it was added.
  [2576](https://github.com/CliMA/ClimaCore.jl/pull/2576)

- Bugfix for indexing of reduced-dimension fields in GPU finite difference kernels
  [2584](https://github.com/CliMA/ClimaCore.jl/pull/2584)

- Bugfix for mapreduce with `Tensor` valued `Field`(s) on GPUs [2591](https://github.com/CliMA/ClimaCore.jl/pull/2591)


v0.15.1
-------

- Extend kernel fusion interface (`foreach_slice`/`reduce_points`) to `Field`
  arguments. [2571](https://github.com/CliMA/ClimaCore.jl/pull/2571)
- Add `PointCloudSpace` and `MultiColumnFiniteDifferenceSpace` for running independent
  points/columns in parallel. [2525](https://github.com/CliMA/ClimaCore.jl/pull/2525)

v0.15.0
-------

- ![][badge-🐛bugfix] Fixed a GPU compilation failure (`gpu_gc_pool_alloc` and
  `jl_f__apply_iterate` in `InvalidIRError`) for kernels over wide or complexly
  typed broadcast expressions, like the fused EDMFX cloud fraction broadcasts in
  ClimaAtmos AMIP runs. The broadcast argument traversal functions in `DataLayouts`
  and the CUDA extension no longer filter arguments with reductions that push into
  an accumulator, whose recursively growing type could trigger inference's
  widening heuristics; they now collect layouts with `unrolled_flatmap`, whose
  intermediate types all stay concrete, and `f_dim` reduces with a fixed
  nothing-or-integer accumulator. All other kernel-reachable calls to the accumulator-based
  `unrolled_filter`, `unrolled_unique`, and `unrolled_allunique` (in `Geometry`
  basis computations and in `Utilities.nested_broadcast`) were converted to
  per-item checks or `unrolled_flatmap`, and a unit test now forbids these
  functions in kernel-reachable directories. Errors thrown from kernel-reachable
  code in `DataLayouts`, `Geometry`, and `Utilities` are now singleton exception
  types (`InvalidSubscopeError`, `NonOverlappingScopesError`, `NoMetricError`,
  `ScalarBasisError`, `DuplicateComponentNamesError`,
  `UnequalNestedBroadcastLengthsError`) whose messages include the relevant
  types but are only generated by `showerror` on the host. All kernel-reachable
  `unrolled_reduce` calls pass their init values positionally, since kwcalls do
  not always specialize during GPU compilation of wide broadcast expressions.
  A unit test materializes wide fused broadcasts that mix 0-dimensional and
  3-dimensional layouts of heterogeneous element types, and a 1-GPU Buildkite
  job compiles them through real CUDA kernels. GPU kernel launch latency
  improved by roughly 10%, and the latency benchmark baselines were lowered
  accordingly.
- ![][badge-🔥behavioralΔ] Added `Fields.fieldvector2array!` and
  `Fields.array2fieldvector!`, allocation-free, GPU-safe block-wise copies
  between a `FieldVector` and a flat vector (plus allocating versions without
  the `!`). Together with `Krylov.ktypeof(::FieldVector)` (defined in
  `KrylovExt`), these let iterative Krylov solvers keep their workspace vectors
  on the GPU while model code continues to operate on `FieldVector`s.
- ![][badge-🐛bugfix] Fixed `zero(::FieldVector)` to preserve scalar
  (`ScalarWrapper`) components instead of turning them into 0-dimensional
  `Array`s, and fixed `ClimaComms.array_type(::FieldVector)` (and hence
  `Krylov.ktypeof(::FieldVector)`) for `FieldVector`s with plain-array or
  scalar components, which previously threw a `MethodError`.
- ![][badge-💥breaking] Removed the `Operators.columnwise!` operator, along with
  its CUDA kernels (`ext/cuda/operators_columnwise.jl`), its tests, and its CI
  jobs. It was unused by downstream code.
  [2548](https://github.com/CliMA/ClimaCore.jl/pull/2548)
- ![][badge-💥breaking] Removed the unused shared-memory finite difference operator
  code path on GPUs (`CUDAWithShmemColumnStencilStyle` and the `operators_fd_shmem*.jl`
  files in the CUDA extension), along with its tests, benchmarks, CI job, and the
  `shmem_design.md` documentation page. This path was already disabled by default
  (`Operators.use_fd_shmem()` returns `false`), so default behavior and performance are unchanged.
  Downstream code that opted in by defining `Operators.use_fd_shmem() = true` will no longer
  see any effect from doing so. [2526](https://github.com/CliMA/ClimaCore.jl/pull/2526)

- ![][badge-🔥behavioralΔ] Unified strong/weak spectral element operator variants
  via a `FormType` parameter. `Divergence`, `Gradient`, and `Curl` now carry a
  second type parameter (`StrongForm` or `WeakForm`), and `WeakDivergence`,
  `WeakGradient`, and `WeakCurl` are backwards-compatibility aliases for the
  `WeakForm` variants (e.g. `WeakDivergence{I} = Divergence{I, WeakForm}`),
  collected in `src/Operators/deprecated.jl` for eventual removal. All operator
  names and their public constructors are unchanged. Results are bitwise
  identical to the previous implementations, with one exception: the strong-form
  `Divergence` on GPUs in 2D now keeps one accumulator per dimension (matching
  the other unified operators) instead of summing both dimensions into a single
  accumulator, which changes results by accumulation roundoff only (verified
  identical in exact arithmetic; float differences are a few `eps` of the
  accumulated terms). Two notes for downstream code:
  `isa` checks against the strong operator types now also match the weak
  variants (e.g. `WeakDivergence() isa Divergence` is `true`), so dispatch that
  must distinguish forms should use the `FormType` parameter (e.g.
  `Divergence{I, StrongForm}`); and the internal
  `Divergence{()}(space)`-style constructors used to reset operator axes have
  been replaced by `rebuild_operator(op, space)`. As a side effect of unifying
  the CUDA `Gradient` kernels, `WeakGradient` now accepts rank-1 tensor fields
  on GPUs, which previously raised an "Unsupported input type" error even though
  both forms already supported them on CPUs.
  [2556](https://github.com/CliMA/ClimaCore.jl/pull/2556)
- ![][badge-🔥behavioralΔ] Refactor DataLayouts module
  [2522](https://github.com/CliMA/ClimaCore.jl/pull/2522)
  - All data layout types are unified into a single `DataLayout` type, and all
    loops over data go through two communication primitives (`foreach_slice` and
    `reduce_points`) that work the same way on CPUs, multi-threaded CPUs, and
    GPUs. Runtime performance on CPUs and GPUs matches the previous release.
  - Data in a `Field` is now indexed in the order `[v, i, j, h]`, and every
    parent array has a 5-dimensional shape, with one axis used to store struct
    fields. Code that indexes into `parent(field)` arrays must be updated.
  - Several old names (`AbstractData`, `IJFH`, `IJHF`) are available as aliases,
    and `[i, j, f, v, h]` indexing is still allowed for backward compatibility.
- ![][badge-🐛bugfix] Fixed multithreaded CPU loops over `ThisThreadPool` reading
  Julia's process-global threaded-region flag more than once per loop. A task that
  concurrently entered a threaded loop could flip the flag in between two of those
  reads, which either raised a spurious `"Nested loops over ThisThreadPool are not
  supported"` error or left `num_threads` and `thread_rank` disagreeing about how a
  loop's indices were divided among threads. Loops now resolve their scope once, up
  front, with `resolve_pool_threads`, and a thread's rank comes from task-local storage
  rather than from global state.
  [2557](https://github.com/CliMA/ClimaCore.jl/pull/2557)
- ![][badge-🚀performance] Divided the CPU thread pool between multithreaded loops
  that run at the same time, instead of giving every thread to whichever loop starts
  first and leaving the rest to run on a single thread each. Broadcasting over
  `Field`s from several tasks at once, as `ThreadsX.mapreduce` does, is about 2.6x
  faster with two concurrent tasks on 8 threads, and no slower with one.
  [2557](https://github.com/CliMA/ClimaCore.jl/pull/2557)
- ![][badge-🚀performance] Cached the CUDA device attributes that every GPU launch
  configuration needs, instead of querying the CUDA driver for each of them on every
  launch, and reused a per-task device buffer for the intermediate results of GPU
  reductions instead of allocating one per reduction.
  [2557](https://github.com/CliMA/ClimaCore.jl/pull/2557)
- ![][badge-🐛bugfix] Fixed DSS for MPI after DataLayouts refactor.
  [2572](https://github.com/CliMA/ClimaCore.jl/pull/2572)

v0.14.55
-------

- Add a `reverse` option to the column integral operators (`column_reduce!` and
  `column_accumulate!`) so vertical reductions and accumulations can proceed from
  the top of a column downward. [2531](https://github.com/CliMA/ClimaCore.jl/pull/2531)

v0.14.54
-------

- Refactor Geometry module [2457](https://github.com/CliMA/ClimaCore.jl/pull/2457)

v0.14.53
-------

- Bug fix for broadcasting gpu errors [2517](https://github.com/CliMA/ClimaCore.jl/issues/2517). [2518](https://github.com/CliMA/ClimaCore.jl/pull/2519)
- Make specialized shared memory-based tridiagonal solver mask aware [2518](https://github.com/CliMA/ClimaCore.jl/issues/2518). [2518](https://github.com/CliMA/ClimaCore.jl/pull/2519)

v0.14.52
-------

- Add a specialized shared memory-based tridiagonal solver that uses PCR algorithm for CUDA backend. [2486](https://github.com/CliMA/ClimaCore.jl/pull/2486)
- Replace RecursiveApply with AutoBroadcaster wrappers. [2417](https://github.com/CliMA/ClimaCore.jl/pull/2417)

v0.14.51
-------

- Add support for nonuniform data structures [2464](https://github.com/CliMA/ClimaCore.jl/pull/2464)
- Add shared memory stencil support in CUDAExt (for spaces with non-periodic topologies and no masks) [2466](https://github.com/CliMA/ClimaCore.jl/pull/2466)

v0.14.50
-------

- Add support for bilinear interpolation for diagnostics to the Remapper. [2455](https://github.com/CliMA/ClimaCore.jl/pull/2455)

v0.14.49
-------
- Add `PressureInterpolator` [2422](https://github.com/CliMA/ClimaCore.jl/pull/2422)
- Add Buildkite pipeline to check flagship AMIP performance [2438](https://github.com/CliMA/ClimaCore.jl/pull/2438)
- Fix conservation of split divergence [2432](https://github.com/CliMA/ClimaCore.jl/pull/2432)

v0.14.48
-------
- Add `VerticalMassBorrowingLimiter` [2383](https://github.com/CliMA/ClimaCore.jl/pull/2383)

v0.14.47
-------
- Use space-filling curve for CubedSphereGrid and ExtrudedCubedSphereGrid
  [2429](https://github.com/CliMA/ClimaCore.jl/pull/2429)

v0.14.46
-------
- Restrict GPUCompiler to < v1.7.6 to avoid GPU errors [2430](https://github.com/CliMA/ClimaCore.jl/pull/2430)

v0.14.45
-------
- Add split divergence operator [2409](https://github.com/CliMA/ClimaCore.jl/pull/2409)

v0.14.44
-------

- Revert `to_device` dispatch change from #2375 [2403](https://github.com/CliMA/ClimaCore.jl/pull/2403)

v0.14.43
-------

- Add support for horizontal operators on column spaces [2375](https://github.com/Clima/ClimaCore.jl/pull/2375)

v0.14.42
-------

- Add opt-in CUDA kernel renaming based on stacktrace for broadcasts over ClimaCore Fields [2376](https://github.com/Clima/ClimaCore.jl/pull/2376)

  To enable, set the following environment variable before starting Julia:

  ```bash
  export CLIMA_NAME_CUDA_KERNELS_FROM_STACK_TRACE=true
  ```

  With default kernel names, profiling downstream packages results in names like
  `knl_copyto_(VIJFH<Float32, (int)63, (int)4, CuDeviceArray<Float32, (int)5, (int)1>>, Broadcasted<VIJFHStyle<(int)63, (int)4...`,
  which are hard to read and often more than 50,000 characters long. With renaming enabled, profilers show names like
  `set_velocity_quantities__FILE_ClimaAtmos_jl_src_cache_precomputed_quantities_jl_L351`, which gives more context about where the kernel was launched from.

v0.14.41
-------
- Add `project` for both sides of 2-tensors (previously only left side was supported).
  Simplify implementation. [2379](https://github.com/Clima/ClimaCore.jl/pull/2379)

v0.14.40
-------
- Store `reverse_mode` in the `IntervalMesh` struct, so that we can access it when writing
and reading the mesh for restarts

v0.14.39
-------

v0.14.38
-------

- Upgrade compatibility with RootSolvers.jl, KrylovKit.jl, DataStructures.jl. Using the following versions of RootSolvers may result in slightly different `IntervalMesh`(es) and results of `column_integral_indefinite!(∂ϕ∂z, ᶠϕ)`

    - < v0.45
    - = v0.45
    - \> v0.45

v0.14.37
-------
- Extend level and field_values to work with lazy Fields [2356](https://github.com/CliMA/ClimaCore.jl/pull/2356)

v0.14.36
-------
- Refactor FieldMatrix indexing, add scalar_field_matrix [2346](https://github.com/CliMA/ClimaCore.jl/pull/2346)
- Add UpwindBiasedGradient operator [2345](https://github.com/CliMA/ClimaCore.jl/pull/2345)

v0.14.35
-------
- Fix unrolling over field broadcast arguments [2350](https://github.com/CliMA/ClimaCore.jl/pull/2350)
- minor fixes/Fix field2array error msg, level func bounds check [2347](https://github.com/CliMA/ClimaCore.jl/pull/2347)
- Define FiniteDifferenceSpace for extruded spaces [2344](https://github.com/CliMA/ClimaCore.jl/pull/2344)

v0.14.34
-------
- Implement a columnwise shmem operator [2328](https://github.com/CliMA/ClimaCore.jl/pull/2328)
- Dont reference localgeometry fields unnecessarily [2340](https://github.com/CliMA/ClimaCore.jl/pull/2340)
- Add missing methods for column spaces and FieldVectors [2330](https://github.com/CliMA/ClimaCore.jl/pull/2330)
- Move Δz_metric_component to Geometry module [2336](https://github.com/CliMA/ClimaCore.jl/pull/2336)
- Allow for more flexibly constructed LocalGeometry [2335](https://github.com/CliMA/ClimaCore.jl/pull/2335)
- Latitude and longitudes were flipped in the default target coordinates
in the remapper, leading to non-sense values.

### ![][badge-✨feature/enhancement] Add option to disable check on spaces. PR [2322](https://github.com/CliMA/ClimaCore.jl/pull/2322)

`ClimaCore.DebugOnly` now contains a function `allow_mismatched_spaces_unsafe`. When
this function is overridden to return `true`, `ClimaCore` will skip consistency
checks on spaces in broadcasted expressions. This is useful when debugging with
`deepcopy`. See
[documentation](https://clima.github.io/ClimaCore.jl/dev/debugging/#Faster-explorations-when-the-initialization-is-expensive)
for more information.

v0.14.33
-------

- Expanded compat for Krylov to `0.10`. [2318](https://github.com/CliMA/ClimaCore.jl/pull/2318).

v0.14.32
-------

- Disabled shared memory on finite difference operators. It was found that it
  has a severe performance penalty for more complex cases.
  [2317](https://github.com/CliMA/ClimaCore.jl/pull/2317)

- Fixed missing method for `Topologies.mesh(Topology2D)`
   [2288](https://github.com/CliMA/ClimaCore.jl/pull/2288).

v0.14.31
-------

 - GPU performance should now be more robust
   [2296](https://github.com/CliMA/ClimaCore.jl/pull/2296).

 - Remapping is now protected for masked operations
   [2292](https://github.com/CliMA/ClimaCore.jl/pull/2292).

 - Shmem support for InterpolateC2F was added
   [2290](https://github.com/CliMA/ClimaCore.jl/pull/2290).

 - Some masked operations were fixed
   [2285](https://github.com/CliMA/ClimaCore.jl/pull/2285).

 - Internal refactoring should help reduce latency and improve gpu performance
   [2284](https://github.com/CliMA/ClimaCore.jl/pull/2284).

 - Masks now support restart
   [2212](https://github.com/CliMA/ClimaCore.jl/pull/2212).

v0.14.30
-------

 - Fixed error messages in our DataLayouts
   [2275](https://github.com/CliMA/ClimaCore.jl/pull/2275).

 - Bug fix in our finite difference shared memory implementation
   [2282](https://github.com/CliMA/ClimaCore.jl/pull/2282).

 - Added support for shared memory in `GradientC2F`
   [2268](https://github.com/CliMA/ClimaCore.jl/pull/2268).

### ![][badge-✨feature/enhancement] Improvements to `Remapping.interpolate` PR [2272](https://github.com/CliMA/ClimaCore.jl/pull/2272)

PR [2272](https://github.com/CliMA/ClimaCore.jl/pull/2272) introduces
convenience `interpolate` functions that are optimally suited for plotting.

Assuming `field` is a 3D `Field`,
```julia
import ClimaCore.Remapping: interpolate

array3D = interpolate(fields)
```

`array3D` will be a 3D Array with values along the three dimensions.

By default, no interpolation in the vertical direction is performed. Linear
interpolation can be obtained by passing `zresolution`
```julia
array3D_linear_in_z = interpolate(fields; zresolution)
```

Controlling the specific interpolation points is also possible, as shown in this
example:
```julia
import ClimaCore.Geometry: LatLongPoint, ZPoint
import ClimaCore.Remapping: interpolate

target_hcoords = [LatLongPoint(45., 23.)]
target_zcoords = ZPoint.([100., 200., 1000.])

array3D_specific = interpolate(fields; target_hcoords, target_zcoords)
```

v0.14.29
-------

 - Fix empty interpolation with certain versions of CUDA+MPI
   [2256](https://github.com/CliMA/ClimaCore.jl/pull/2256).


v0.14.28
-------

 - Bugfix in ClimaCore FD stencil code PR [2251](https://github.com/CliMA/ClimaCore.jl/pull/2251).

v0.14.27
-------

 - Added support for `map!`  PR
 [2248](https://github.com/CliMA/ClimaCore.jl/pull/2248).

 - The standard `*` symbol now denotes matrix multiplication, and the alias
 `const ⋅ = MultiplyColumnwiseBandMatrixField()` is being deprecated PR [2232](https://github.com/CliMA/ClimaCore.jl/pull/2232). Please replace use of `⋅` with `*`.

 - `Fields.Field(Bool, ::AbstractSpace)` is now supported. PR [2239](https://github.com/CliMA/ClimaCore.jl/pull/2239).

 - `SpectralElementSpace2D` constructors now support nodal masks. PR [2201](https://github.com/CliMA/ClimaCore.jl/pull/2201). See its documentation [here](https://clima.github.io/ClimaCore.jl/dev/masks). Note that it does not yet support restarts.

- Added support for InputOutput with PointSpaces
  PR [2162](https://github.com/CliMA/ClimaCore.jl/pull/2162).

- Reading a `Field` with `HDF5Reader` will not call `eval ∘ Meta.parse` on the raw
`value_type` attribute. Instead, the new `read_type` function is used, which prevents
the execution of arbitrary code. PR [2162](https://github.com/CliMA/ClimaCore.jl/pull/2162).

 - Improved `show` for spaces, and added `show` for grids. PR [2202](https://github.com/CliMA/ClimaCore.jl/pull/2202).

 - `UnrolledFunctions` removed and replaced with `UnrolledUtilities` PR [1713](https://github.com/CliMA/ClimaCore.jl/pull/1713)

 - Unused original implicit solver intereface removed PR [2200](https://github.com/CliMA/ClimaCore.jl/pull/2200)

v0.14.26
-------

 - Fixed bug in DSS for level fields. PR [2194](https://github.com/CliMA/ClimaCore.jl/pull/2194).
   Closed [2193](https://github.com/CliMA/ClimaCore.jl/issues/2193).

v0.14.25
-------

 - Using incorrect boundary conditions will now error PR
  [2180](https://github.com/CliMA/ClimaCore.jl/pull/2180).

 - Prior to this version, `CommonSpaces` could not be created with
`ClimaComms.MPICommsContext`. This is now fixed with PR
[2176](https://github.com/CliMA/ClimaCore.jl/pull/2176).

 - Fixed bug in distributed remapping with CUDA. Sometimes, `ClimaCore` would not
  properly fill the output arrays with the correct values. This is now fixed. PR
  [2169](https://github.com/CliMA/ClimaCore.jl/pull/2169)

 - Fixed adapt for vertical topology. PR [2187](https://github.com/CliMA/ClimaCore.jl/pull/2187).
   Closed [2186](https://github.com/CliMA/ClimaCore.jl/issues/2186).

 - Added support for 1D extruded spaces. PR [2172](https://github.com/CliMA/ClimaCore.jl/pull/2172).
   Closed [1989](https://github.com/CliMA/ClimaCore.jl/issues/1989), and
   [1383](https://github.com/CliMA/ClimaCore.jl/issues/1383).

v0.14.24
-------

 - A new `Adapt` wrapper was added, `to_device`, which allows users to adapt datalayouts, spaces, fields, and fieldvectors between the cpu and gpu. PR [2159](https://github.com/CliMA/ClimaCore.jl/pull/2159).
 - Remap interpolation cuda threading was improved. PR [2159](https://github.com/CliMA/ClimaCore.jl/pull/2159).
 - `center_space` and `face_space` are now exported from `CommonSpaces`. PR [2157](https://github.com/CliMA/ClimaCore.jl/pull/2157).
 - Limiter debug printing can now be suppressed, and printed at the end of a simulation, using `Limiters.print_convergence_stats(limiter)`. PR [2152](https://github.com/CliMA/ClimaCore.jl/pull/2152).
 - Fixed getidx for `GradientC2F` with `SetValue` bcs. PR [2148](https://github.com/CliMA/ClimaCore.jl/pull/2148).
 - Added support `data2array` for `DataF` (i.e., `PointField`s). PR [2143](https://github.com/CliMA/ClimaCore.jl/pull/2143).
 - `HDF5Reader` / `HDF5Writer` now support `do`-syntax. PR [2147](https://github.com/CliMA/ClimaCore.jl/pull/2147).

v0.14.22
-------

 - Added support for CPU<->GPU conversion of spaces, fields and fieldvectors, via Adapt. PR [2114](https://github.com/CliMA/ClimaCore.jl/pull/2114).

 - Fixed numerics of column integrals for deep atmosphere. PR [2119](https://github.com/CliMA/ClimaCore.jl/pull/2119).

 - Fixed high-resolution gpu space construction. PR [2100](https://github.com/CliMA/ClimaCore.jl/pull/2100).

### ![][badge-✨feature/enhancement] A new DebugOnly module can help find where NaNs/Inf come from
 - PRs [2115](https://github.com/CliMA/ClimaCore.jl/pull/2115) and
 [2139](https://github.com/CliMA/ClimaCore.jl/pull/2139)

A new `ClimaCore.DebugOnly` module was added, which can help users find where
NaNs or Infs come from in a simulation, interactively. Documentation, with a
simple representative example can be found [here](https://clima.github.io/ClimaCore.jl/dev/debugging/#Infiltrating).

### ![][badge-✨feature/enhancement] Various improvements to `Remapper` [2060](https://github.com/CliMA/ClimaCore.jl/pull/2060)

The `ClimaCore.Remapping` module received two improvements. First, `Remapper` is
now compatible with purely vertical `Space`s (performing a linear
interpolation), making it compatible with column setups. Second, a new set of
simplified interpolation functions are provided.

Now, interpolating a `Field` `field` is as easy as
```julia
import ClimaCore.Remapping: interpolate
output_array = interpolate(field)
```
The target coordinates are automatically determined, but can also be customized.
Refer to the [documentation](https://clima.github.io/ClimaCore.jl/dev/remapping/)
for more information.

v0.14.22
-------

 - Fixed gpu support (adapt) for van-leer limiters. PR [2112](https://github.com/CliMA/ClimaCore.jl/pull/2112).

v0.14.21
--------

 - Support for new TVD limiters were added, PR [1662]
   (https://github.com/CliMA/ClimaCore.jl/pull/1662).

### ![][badge-🐛bugfix] Bug fixes

- Fixed writing/reading purely vertical spaces. PR [2102](https://github.com/CliMA/ClimaCore.jl/pull/2102)
- Fixed correctness bug in reductions on GPUs. PR [2106](https://github.com/CliMA/ClimaCore.jl/pull/2106)

### ![][badge-✨feature/enhancement] `face_space`, `center_space` functions

`ClimaCore.Spaces` now comes with two functions, `face_space` and
`center_space`, to convert a `Space` from being cell-centered to be
face-centered (and viceversa). These functions only work for vertical and
extruded spaces.

- We've added new convenience constructors for spaces PR [2082](https://github.com/CliMA/ClimaCore.jl/pull/2082). Here are links to the new constructors:
  - [ExtrudedCubedSphereSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.ExtrudedCubedSphereSpace)
  - [CubedSphereSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.CubedSphereSpace)
  - [ColumnSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.ColumnSpace)
  - [Box3DSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.Box3DSpace)
  - [SliceXZSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.SliceXZSpace)
  - [RectangleXYSpace](https://clima.github.io/ClimaCore.jl/dev/api/#ClimaCore.CommonSpaces.RectangleXYSpace)

v0.14.20
--------

 - We've added new convenience constructors for grids PR [1848](https://github.com/CliMA/ClimaCore.jl/pull/1848). Here are links to the new constructors:
   - [ExtrudedCubedSphereGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L85-L144)
   - [CubedSphereGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L200-L235)
   - [ColumnGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L259-L281)
   - [Box3DGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L303-L378)
   - [SliceXZGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L441-L498)
   - [RectangleXYGrid](https://github.com/CliMA/ClimaCore.jl/blob/cbb193042fac3b4bef33251fbc0f232427bfe506/src/CommonGrids/CommonGrids.jl#L547-L602)

 - A `strict = true` keyword was added to `rcompare`, which checks that the types match. If `strict = false`, then `rcompare` will return `true` for `FieldVector`s and `NamedTuple`s with the same properties but permuted order. For example:
     - `rcompare((;a=1,b=2), (;b=2,a=1); strict = true)` will return `false` and
     - `rcompare((;a=1,b=2), (;b=2,a=1); strict = false)` will return `true`
 - We've added new datalayouts: `VIJHF`,`IJHF`,`IHF`,`VIHF`, to explore their performance compared to our existing datalayouts: `VIJFH`,`IJFH`,`IFH`,`VIFH`. PR [#2055](https://github.com/CliMA/ClimaCore.jl/pull/2053), PR [#2052](https://github.com/CliMA/ClimaCore.jl/pull/2055).
 - We've refactored some modules to use less internals. PR [#2053](https://github.com/CliMA/ClimaCore.jl/pull/2053), PR [#2052](https://github.com/CliMA/ClimaCore.jl/pull/2052), [#2051](https://github.com/CliMA/ClimaCore.jl/pull/2051), [#2049](https://github.com/CliMA/ClimaCore.jl/pull/2049).
 - Some work was done in attempt to reduce specializations and compile time. PR [#2042](https://github.com/CliMA/ClimaCore.jl/pull/2042), [#2041](https://github.com/CliMA/ClimaCore.jl/pull/2041)

### ![][badge-🐛bugfix] Fix lower compat bounds

`ClimaCore` had incorrect lower bounds for certain packages. PR
[#2078](https://github.com/CliMA/ClimaCore.jl/pull/2078) fixes the lower bounds
and adds a GitHub Action workflow to test it. `ClimaCore` now requires Julia
1.10 or greater.

v0.14.19
-------

 - Fixed world-age issue on Julia 1.11 issue [Julia#54780](https://github.com/JuliaLang/julia/issues/54780), PR [#2034](https://github.com/CliMA/ClimaCore.jl/pull/2034).

### ![][badge-🐛bugfix] Fix undefined behavior in `DataLayout`s

PR [#2034](https://github.com/CliMA/ClimaCore.jl/pull/2034) fixes some undefined
behavior in the `DataLayout` module. This bug was manifesting itself as a `world
age` error in some applications that are using Julia 1.11.

### ![][badge-✨feature/enhancement] New convenience constructors for `DataLayout`s

PR [#2033](https://github.com/CliMA/ClimaCore.jl/pull/2033) introduces new
constructors for `DataLayout`s. Instead of writing
```julia
array = rand(FT, Nv, Nij, Nij, 3, Nh)
data = VIJFH{S, Nv, Nij}(array)
```

You can now write
```julia
data = VIJFH{S}(ArrayType{FT}, rand; Nv, Nij, Nh)
```
and grab the `array` with `parent(data)` (if you need).

Note: These constructors are meant to be used in tests and interactive use, not
in performance sensitive modules (due to their lack of inferrability).

v0.14.18
-------

 - Fixed multiple-field solve for land simulations PR [#2025](https://github.com/CliMA/ClimaCore.jl/pull/2025).
 - Fixed Julia 1.11 PR [#2018](https://github.com/CliMA/ClimaCore.jl/pull/2018).
 - `Nh` was turned back into a dynamic parameter, in order to alleviate compile times PR [#2005](https://github.com/CliMA/ClimaCore.jl/pull/2005).
 - Defined some convenience methods [#2012](https://github.com/CliMA/ClimaCore.jl/pull/2012)

### ![][badge-🐛bugfix] Fix equality for `FieldVector`s with different type

Due to a bug, `==` was not recursively checking `FieldVector`s with different
types, which resulted in false positives. This is now fixed and `FieldVector`s
with different types are always considered different.

### ![][badge-🐛bugfix] Fix restarting simulations from `Space`s with `deep = true`

Prior to this change, the `ClimaCore.InputOutput` module did not save whether a
`Space` was constructed with `deep = true`. This meant that restarting a
simulation from a HDF5 file led to inconsistent and incorrect spaces and
`Field`s. This affected only extruded 3D spectral spaces.

We now expect `Space`s read from a file to be bitwise identical to the original
one.


PR [#2021](https://github.com/CliMA/ClimaCore.jl/pull/2021).

v0.14.17
-------

 - Fixed some type instabilities PR [#2004](https://github.com/CliMA/ClimaCore.jl/pull/2004)
 - More fixes to higher resolution column cases for the GPU [#1854](https://github.com/CliMA/ClimaCore.jl/pull/1854)

v0.14.16
-------

- Extended `create_dss_buffer` and `weighted_dss!` for `FieldVector`s, rather than
just `Field`s. PR [#2000](https://github.com/CliMA/ClimaCore.jl/pull/2000).

- ![][badge-🐛bugfix] Fix restarting simulations from `Space`s with `enable_bubble = true`

Prior to this change, the `ClimaCore.InputOutput` module did not save whether a
`Space` was constructed with `enable_bubble = true`. This meant that restarting
a simulation from a HDF5 file led to inconsistent and incorrect spaces and
`Field`s. This affected only 2D spectral spaces (and extruded ones that have
this type of horizontal space).

We now expect `Space`s read from a file to be bitwise identical to the original
one.

PR [#1999](https://github.com/CliMA/ClimaCore.jl/pull/1999).

v0.14.15
-------

- Added support for mixing extruded and horizontal spaces in GPU kernels. PR [#1987](https://github.com/CliMA/ClimaCore.jl/pull/1987).

v0.14.14
-------

- Inference was fixed for some broadcast expressions involving columns PR [#1984](https://github.com/CliMA/ClimaCore.jl/pull/1984).

v0.14.13
-------

- CUDA kernel launch configurations have been tuned to improve performance, and now allows for high resolution in the vertical direction PR [#1969](https://github.com/CliMA/ClimaCore.jl/pull/1969), issue [#1854](https://github.com/CliMA/ClimaCore.jl/issues/1854) closed.

- DSS was refactored, and machine precision changes can be expected. PR [#1958](https://github.com/CliMA/ClimaCore.jl/pull/1958).

v0.14.12
-------
- Added hyperbolic tangent stretching. PR [#1930](https://github.com/CliMA/ClimaCore.jl/pull/1930).

v0.14.11
-------

- Support for matrix fields on spectral and point spaces was added, PR [#1884](https://github.com/CliMA/ClimaCore.jl/pull/1884).
- Support for 3-component DSS transform was added, PR [#1693](https://github.com/CliMA/ClimaCore.jl/pull/1693).
- Support for column-wise "accumulate"/"reduce" operations were added, PR [#1903](https://github.com/CliMA/ClimaCore.jl/pull/1903). These abstractions will allow us to group, paralellize and optimize more column-wise work on the GPU.
- A new macro, `Fields.@rprint_diff` was added, which recursively print differences between two `FieldVector`s (of the same type) (PR [#1886](https://github.com/CliMA/ClimaCore.jl/pull/1886)).
- Julia 1.11 fixes (PR [#1883](https://github.com/CliMA/ClimaCore.jl/pull/1883))
- `Nh` has been added to the type parameter space, which allows us to more flexibly write performant backend kernels (PR [#1894](https://github.com/CliMA/ClimaCore.jl/pull/1894)). This was leveraged in PR [#1898](https://github.com/CliMA/ClimaCore.jl/pull/1898), and may result in slightly more performant kernels.


v0.14.10
-------

- Various performance tweaks (PRs [#1840](https://github.com/CliMA/ClimaCore.jl/pull/1840), [#1837](https://github.com/CliMA/ClimaCore.jl/pull/1837), [#1843](https://github.com/CliMA/ClimaCore.jl/pull/1843), [#1839](https://github.com/CliMA/ClimaCore.jl/pull/1839)).
- CPU/GPU kernels are now determined by dispatching, instead of specializing, which should (hopefully) have generally fixed GPU dispatching issues (PR [#1863](https://github.com/CliMA/ClimaCore.jl/pull/1863)).
- Matrix multiplication kernels have been improved (PR [#1880](https://github.com/CliMA/ClimaCore.jl/pull/1880)).
- Support for the following methods have been deprecated (PR [#1821](https://github.com/CliMA/ClimaCore.jl/pull/1821), ):
  - `IntervalTopology(::Mesh)` in favor of using `IntervalTopology(::ClimaComms.AbstractDevice, ::Mesh)`
  - `FaceFiniteDifferenceSpace(::Mesh)` in favor of using `FaceFiniteDifferenceSpace(::ClimaComms.AbstractDevice, ::Mesh)`
  - `CenterFiniteDifferenceSpace(::Mesh)` in favor of using `CenterFiniteDifferenceSpace(::ClimaComms.AbstractDevice, ::Mesh)`
  - `FiniteDifferenceGrid(::Mesh)` in favor of using `FiniteDifferenceGrid(::ClimaComms.AbstractDevice, ::Mesh)`

v0.14.9
-------

- ![][badge-🐛bugfix] GPU dispatching with `copyto!` and `fill!` have been fixed PR [#1802](https://github.com/CliMA/ClimaCore.jl/pull/1802).

v0.14.8
-------

- ![][badge-✨feature/enhancement] Added `FieldMatrixWithSolver`, a wrapper that helps defining implicit Jacobians. PR [#1788](https://github.com/CliMA/ClimaCore.jl/pull/1788)


v0.14.6
-------

- ![][badge-✨feature/enhancement] Added `array2field(::Field)` and `field2array(::Field)` convenience functions, to help facilitate use with RRTMGP. PR [#1768](https://github.com/CliMA/ClimaCore.jl/pull/1768)

- ![][badge-🚀performance] `Nv` is now a type parameter in DataLayouts that have vertical levels. As a result, users can use `DataLayouts.nlevels(::AbstractData)` to obtain a compile-time constant for the number of vertical levels.

- ![][badge-✨feature/enhancement] Added `interpolate(field, target_hcoords,
  target_zcoord)` convenience function so that the `Remapper` does not have to
  be explicitely constructed. PR
  [#1764](https://github.com/CliMA/ClimaCore.jl/pull/1764)

v0.14.5
-------

- ![][badge-🐛bugfix] `run_field_matrix_solver!` was fixed for column spaces, and tests were added to ensure it doesn't break in the future.
  PR [#1750](https://github.com/CliMA/ClimaCore.jl/pull/1750)
- ![][badge-🚀performance] We're now using local memory (MArrays) in the `band_matrix_solve!`, which has improved performance. PR [#1735](https://github.com/CliMA/ClimaCore.jl/pull/1735).
- ![][badge-🚀performance] We've specialized some cases in `run_field_matrix_solver!`, which results in more efficient kernels being launched. PR [#1732](https://github.com/CliMA/ClimaCore.jl/pull/1732).
- ![][badge-🚀performance] We've reduced memory reads in the `band_matrix_solve!` for tridiagonal systems, improving its performance. PR [#1731](https://github.com/CliMA/ClimaCore.jl/pull/1731).
- ![][badge-🚀performance] We've added NVTX annotations in ClimaCore functions, so that we have a more granular trace of performance. PRs [#1726](https://github.com/CliMA/ClimaCore.jl/pull/1726), [#1723](https://github.com/CliMA/ClimaCore.jl/pull/1723).

v0.14.0
-------

- ![][badge-🐛bugfix] Extend adapt_structure for all operator and boundary
  condition types. Also use `unrolled_map` in `multiply_matrix_at_index` to
  avoid the recursive inference limit when compiling nested matrix operations.
  PR [#1684](https://github.com/CliMA/ClimaCore.jl/pull/1684)
- ![][badge-🤖precisionΔ] ![][badge-💥breaking] `Remapper`s can now process
  multiple `Field`s at the same time if created with some `buffer_lenght > 1`.
  PR ([#1669](https://github.com/CliMA/ClimaCore.jl/pull/1669))
  Machine-precision differences are expected. This change is breaking because
  remappers now return the same array type as the input field.
- ![][badge-🚀performance] We inlined the `multiple_field_solve` kernels, which should improve performance. PR [#1715](https://github.com/CliMA/ClimaCore.jl/pull/1715).
- ![][badge-🚀performance] We added support for MultiBroadcastFusion, which allows users to fuse similar space point-wise broadcast expressions via `Fields.@fused_direct`. PR [#1641](https://github.com/CliMA/ClimaCore.jl/pull/1641).

v0.13.4
-------

- ![][badge-🐛bugfix] We fixed some fieldvector broadcasting on Julia 1.9. PR [#1658](https://github.com/CliMA/ClimaCore.jl/pull/1658).
- ![][badge-🚀performance] We fixed an inference failure with matrix field broadcasting. PR [#1683](https://github.com/CliMA/ClimaCore.jl/pull/1683).

v0.13.3
-------

- ![][badge-🚀performance] We now always inline for all ClimaCore kernels. PR [#1647](https://github.com/CliMA/ClimaCore.jl/pull/1647). This can result in more brittle inference (due to compiler heuristics). Technically, this is not a breaking change, but some code changes may be needed in practice.

v0.13.2
-------

- ![][badge-🐛bugfix] fixed array allocation for interpolation on CPU.
  PR [#1643](https://github.com/CliMA/ClimaCore.jl/pull/1643).

v0.13.1
-------

- ![][badge-🐛bugfix] fixed edge case in interpolation that led to incorrect
  vertical interpolation.
  PR [#1640](https://github.com/CliMA/ClimaCore.jl/pull/1640).
- ![][badge-🐛bugfix] fixed `interpolate!` for MPI runs.
  PR [#1642](https://github.com/CliMA/ClimaCore.jl/pull/1642).


v0.13.0
-------
- ![][badge-💥breaking] support for many deprecated methods have been dropped PR [#1632](https://github.com/CliMA/ClimaCore.jl/pull/1632).
- ![][badge-🤖precisionΔ]![][badge-🚀performance] Slight performance improvement by replacing `rdiv` with `rmul`. PR ([#1496](https://github.com/CliMA/ClimaCore.jl/pull/1496)) Machine-precision differences are expected.
- ![][badge-💥breaking]![][badge-🚀performance] Rewritten `distributed_remapping`. New `distributed_remapping` is non-allocating and up to 1000x faster (on GPUs). New `distributed_remapping` no longer supports the `physical_z` argument (this option is still available in `Remapping.interpolate_column`). New `interpolate!` function is available for remapping in-place. The new preferred way to define a `Rampper` is `Remapper(space, target_hcoords, target_zcoords)` (instead of `Remapper(target_hcoords, target_zcoords, space)`).
  PR ([#1630](https://github.com/CliMA/ClimaCore.jl/pull/1630))

v0.12.1
-------
- Started changelog
- Fixed matrix field iterative solver tests.
- ![][badge-🚀performance] Specialize on diagonal fieldvector broadcasts to skip uninferred `check_broadcast_axes` PR [#1615](https://github.com/CliMA/ClimaCore.jl/pull/1615), Issue [#1465](https://github.com/CliMA/ClimaCore.jl/issues/1465).
- ![][badge-🚀performance] Fixed inference errors when not debugging PR [#1617](https://github.com/CliMA/ClimaCore.jl/pull/1617), Issue [#2597](https://github.com/CliMA/ClimaAtmos.jl/issues/2597).

<!--

Contributors are welcome to begin the description of changelog items with badge(s) below. Here is a brief description of when to use badges for a particular pull request / set of changes:

 - 🔥behavioralΔ - behavioral changes. For example: a new model is used, yielding more accurate results.
 - 🤖precisionΔ - machine-precision changes. For example, swapping the order of summed arguments can result in machine-precision changes.
 - 💥breaking - breaking changes. For example: removing deprecated functions/types, removing support for functionality, API changes.
 - 🚀performance - performance improvements. For example: improving type inference, reducing allocations, or code hoisting.
 - ✨feature - new feature added. For example: adding support for a cubed-sphere grid
 - 🐛bugfix - bugfix. For example: fixing incorrect logic, resulting in incorrect results, or fixing code that otherwise might give a `MethodError`.

-->

[badge-🔥behavioralΔ]: https://img.shields.io/badge/🔥behavioralΔ-orange.svg
[badge-🤖precisionΔ]: https://img.shields.io/badge/🤖precisionΔ-black.svg
[badge-💥breaking]: https://img.shields.io/badge/💥BREAKING-red.svg
[badge-🚀performance]: https://img.shields.io/badge/🚀performance-green.svg
[badge-✨feature/enhancement]: https://img.shields.io/badge/feature/enhancement-blue.svg
[badge-🐛bugfix]: https://img.shields.io/badge/🐛bugfix-purple.svg

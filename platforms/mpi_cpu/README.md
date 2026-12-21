# Experimental MPI CPU platform

`MpiCpu` advances one OpenMM trajectory across the ranks of
`MPI_COMM_WORLD`. This opt-in C++ prototype uses double precision, fixed
x slabs, a local periodic neighbor list and a subset of `CustomNonbondedForce`.

## Build and run

Use a shared OpenMM build with a C++17 compiler, an MPI installation, and
a launcher that can start four local ranks. From the repository root run

```sh
cmake -S . -B build-mpi -DBUILD_TESTING=ON \
  -DOPENMM_BUILD_MPI_CPU_LIB=ON -DOPENMM_BUILD_CPU_LIB=ON \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=OFF
cmake --build build-mpi --target TestMpiCpu --parallel 4
ctest --test-dir build-mpi -V -R '^TestMpiCpu_[1234]$'
```

If FindMPI locates the MPICH libraries but Apple Clang cannot find
`mpi.h`, pass the include directory reported by `mpicxx -show` to CMake.
For example, this build used `-DMPI_CXX_COMPILE_OPTIONS=-I/usr/local/include`.

## Calling contract

The application initializes MPI with at least `MPI_THREAD_FUNNELED` and
calls OpenMM from the MPI initialization thread. Load the MPI platform
library on each rank and select `Platform::getPlatformByName("MpiCpu")`.
All ranks must create, use and destroy their contexts in the same order
before `MPI_Finalize()`. Each context duplicates the world communicator.
Use the same step counts, state flags, box, time and step counter everywhere.
A missing participant or mismatched collective call order can hang the job.

Every rank constructs the same `System` and a separate `VerletIntegrator`.
Compatibility version 2 accepts positive finite masses, a fixed orthorhombic
box and a positive finite step size. Validation precedes OpenMM's local
constructor checks. Ranks agree on errors, compare particle counts, masses,
box and integrator settings and check a fingerprint of the force definitions.

Use zero or more `CustomNonbondedForce` instances with `CutoffPeriodic` and
positive cutoffs no larger than half the shortest box edge. The kernel uses
Lepton for the energy and its radial derivative. Each term can have its own
cutoff, force group, exclusions, per-particle parameters and globals. Call
`setParameter()` with the same values on all ranks. Construct a new context
for changes to per-particle parameters. As on CPU, the pair expression must
be symmetric under interchange of the two particles.

Preflight rejects other force classes, switching, long-range correction,
interaction groups, computed values, tabulated functions, requested energy
parameter derivatives, constraints, virtual sites and other integrators.
Minimization, reinitialization and checkpoint operations are unsupported.

For a complete example see [TestMpiPairs.cpp](tests/TestMpiPairs.cpp).
For a system with particles and a suitable box, all ranks add the same
force before constructing their contexts.

```cpp
auto* pairForce = new CustomNonbondedForce("4*epsilon*((sigma/r)^12-(sigma/r)^6)");
pairForce->addGlobalParameter("sigma", 0.38);
pairForce->addGlobalParameter("epsilon", 0.7);
pairForce->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
pairForce->setCutoffDistance(1.25);
for (int i = 0; i < system.getNumParticles(); i++)
    pairForce->addParticle({});
system.addForce(pairForce);
VerletIntegrator integrator(0.001);
Context context(system, integrator, Platform::getPlatformByName("MpiCpu"));
context.setPositions(positions);   // N entries on rank 0, empty elsewhere
context.setVelocities(velocities); // optional, defaults to zero
integrator.step(100);
State state = context.getState(State::Positions | State::Velocities | State::Energy);
if (rank == 0)
    writeFrame(state);
```

Input vectors on rank 0 are authoritative. Other ranks may pass empty
vectors or full vectors, whose values are ignored. Only rank 0 receives
global arrays in particle ID order. The other ranks return empty arrays.
All ranks participate in kinetic energy reduction. Root-only reporters
must use an already gathered state.

## Ownership and memory

Before the first position assignment, each rank holds a block of global
IDs. Position assignment and every Verlet step route particles to equal
slabs along x, with periodic wrapping used to select the owner. The
stored coordinates stay unwrapped. Each migrating record includes the
global ID, position and velocity. An all-to-all count exchange followed by
`MPI_Alltoallv` handles empty ranks and jumps across multiple slabs.

## Halo, neighbor list and forces

1. Set the skin to 20% of the largest cutoff. At a rebuild, send each owned
   particle's ID and coordinates to every other slab within the largest
   cutoff plus skin, including periodic images. A destination receives each
   particle at most once. Multiple slabs may fit within the halo.
2. Bin owned particles and ghosts into a sparse 3D grid. The optional
   `CellScale` property accepts `"0.5"`, `"1"` (default) or `"2"` and scales
   the target cell width relative to the halo radius. Actual cells tile
   the box exactly. Search enough layers on each axis and visit each
   periodic cell at most once.
3. Only the owner of the lower global ID lists a pair. Each selected term
   independently applies exclusions and its strict minimum-image cutoff.
   The list is shared across terms. Refresh ghost coordinates on every
   force evaluation. Rebuild collectively after a position assignment,
   migration or displacement of at least half the skin on any rank.
4. Accumulate forces on both endpoints, reverse the ghost exchange once
   for all terms, then apply the Verlet velocity and position updates.
   Migration follows integration. Sum potential energy only on request.

The local state contains owned records, forces, ghost data, communication
routes and buffered pairs. The `System`, static parameter tables and
exclusions are replicated. Rank 0 allocates temporary global buffers for
input, output and temperature initialization. Stepping uses `MPI_Alltoallv`
with zero counts for unrelated ranks and collective checks on every step.
Small boxes can require every remote particle as a ghost. The prototype
has no thread parallelism within a rank or dynamic load balancing yet.

## Verification

The force-free tests compare 24 steps against CPU, checking wrapped and unwrapped
positions, velocities, forces, energies, time and step count. Scalar error
must be at most `1e-11 * max(1, abs(reference))`. An independent ownership
check uses analytical trajectories. Other cases cover invalid input on a
single rank, redistribution through empty ranks, and storage at 1,024 and
65,536 particles. The reported bytes count allocated particle capacity,
excluding metadata, transient buffers and MPI runtime memory.

The interacting tests run with 1, 2, 3 and 4 ranks.

| Fixture | Checks |
| --- | --- |
| 2 moving particles | A buffered pair enters the cutoff without a rebuild, half-skin invalidation, empty ranks and collective failure on singular forces |
| 8 particles with Lennard-Jones interactions | Reverse force exchange before periodic migration, a cross-rank exclusion, global parameter changes and 12 steps against Reference and CPU |
| 256 particles with two terms | Exhaustive multiset of force index and ordered global IDs, different cutoffs and exclusions, force groups, periodic corners and thin slabs |
| 64 × 32 × 32 periodic Lennard-Jones lattice | Analytical energy, zero net force on each particle, 196,608 nearest-neighbor pairs and the exact number of ghosts per slab |

The trajectory uses tolerances of `1e-10` against Reference and `5e-5` against
CPU, scaled by `max(1, abs(reference))`. Pair tracing is opt-in and local.
Only the tests gather the pair multiset for comparison. The cell-size sweep
reports total ghost copies divided by total owned particles and maximum
pair work divided by mean pair work. These metrics describe communication
volume and work distribution. They do not measure multi-node speedup.

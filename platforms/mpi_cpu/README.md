# Experimental MPI CPU platform

`MpiCpu` advances one force-free OpenMM trajectory across the ranks of
`MPI_COMM_WORLD`. It is a C++ prototype for validating ownership, state
transfer and coordinated input rejection. The platform is opt-in and uses
double precision. The ordinary CPU platform supplies the test reference.

## Build and run

Use a shared OpenMM build with a C++17 compiler, an MPI installation, and
a launcher that can start four local ranks. From the repository root run

```sh
cmake -S . -B build-mpi -DBUILD_TESTING=ON \
  -DOPENMM_BUILD_MPI_CPU_LIB=ON -DOPENMM_BUILD_CPU_LIB=ON \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=OFF
cmake --build build-mpi --target TestMpiCpu --parallel 4
ctest --test-dir build-mpi -V -R '^TestMpiCpu_[124]$'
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
Compatibility version 1 accepts positive finite masses, a fixed orthorhombic
box and a positive finite step size. It rejects all Force classes, constraints,
virtual sites, other integrators and platform properties. Validation runs
before OpenMM's local constructor checks. Ranks agree on errors and compare
particle count, masses, box and integrator settings before allocating the
distributed context. Minimization, reinitialization and checkpoint operations
are unsupported.

For a complete driver see [TestMpiCpu.cpp](tests/TestMpiCpu.cpp). With a
compatible system and the plugin already loaded, the collective calls look
like this

```cpp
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

The sole persistent dynamic particle array stores owned records. Forces
are identically zero and are materialized only for requested output.
Each rank still holds the replicated OpenMM `System`. Transfers use local
scratch, per-rank communication counts and temporary global buffers on
rank 0 for input and output. Temperature initialization generates the
global velocities on rank 0. No global trajectory gather occurs during
stepping. Communication and allocation costs still need profiling.

The tests compare 24 steps against CPU, checking wrapped and unwrapped
positions, velocities, forces, energies, time and step count. Scalar error
must be at most `1e-11 * max(1, abs(reference))`. An independent ownership
check uses analytical trajectories. Other cases cover invalid input on a
single rank, redistribution through empty ranks, and storage at 1,024 and
65,536 particles. The reported bytes count allocated particle capacity,
excluding metadata, transient buffers and MPI runtime memory. These tests
establish correctness on the tested ranks. Force kernels, neighbor lists,
ghost exchange, dynamic balancing and scaling benchmarks are future work.

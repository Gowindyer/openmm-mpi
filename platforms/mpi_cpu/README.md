# Experimental MPI CPU platform

`MpiCpu` advances one OpenMM trajectory across the ranks of
`MPI_COMM_WORLD`. This opt-in C++ prototype uses double precision by default,
fixed or adaptive x slabs, harmonic bonds and angles, and a local periodic neighbor list for a subset
of `CustomNonbondedForce`.

## Build and run

Use a shared OpenMM build with a C++17 compiler, an MPI installation, and
a launcher that can start four local ranks. From the repository root run

```sh
cmake -S . -B build-mpi -DBUILD_TESTING=ON \
  -DOPENMM_BUILD_MPI_CPU_LIB=ON -DOPENMM_BUILD_CPU_LIB=ON \
  -DOPENMM_BUILD_C_AND_FORTRAN_WRAPPERS=OFF -DOPENMM_BUILD_PYTHON_WRAPPERS=OFF
cmake --build build-mpi --target TestMpiCpu --parallel 4
ctest --test-dir build-mpi -V -R '^TestMpiCpu(Hybrid)?(Overlap)?_[1234]$'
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
Compatibility version 12 accepts positive finite masses, a fixed orthorhombic
box and a positive finite step size. Validation precedes OpenMM's local
constructor checks. Ranks agree on errors, compare particle counts, masses,
box and integrator settings and check a fingerprint of the force definitions.

Use `HarmonicBondForce` and `HarmonicAngleForce` separately, together or
with `CustomNonbondedForce`. Each harmonic force has its own periodic flag
and force group. Nonperiodic interactions use unwrapped coordinates.
Periodic interactions use the minimum image of each bond or angle arm.
Preflight checks ordered particle IDs, equilibrium values, force constants,
periodicity and group assignments across ranks. Changes to harmonic
parameters require a new Context.

Use zero or more `CustomNonbondedForce` instances with `CutoffPeriodic` and
positive cutoffs no larger than half the shortest box edge. The kernel uses
Lepton for the energy and its radial derivative. Each term can have its own
cutoff, force group, exclusions, per-particle parameters and globals. Call
`setParameter()` with the same values on all ranks. Construct a new context
for changes to per-particle parameters or tables. As on CPU, the pair expression must
be symmetric under interchange of the two particles.

Each term can use multiple named, static `Discrete2DFunction` tables.
Preflight requires unique nonempty names, positive dimensions, finite
values and matching definitions across ranks. The compiled expressions
use the Reference platform's lookup semantics. The table values are
replicated once per adapter on each rank. A zero table entry can turn
off one part of a potential while another part still contributes, so
the kernel evaluates the complete expression for each eligible pair.

Preflight rejects other force classes, switching, long-range correction,
interaction groups, computed values, other table types, requested energy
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

## Choosing the nonbonded kernel

The default `NonbondedKernel=Scalar` evaluates pair expressions in double
precision. To try mixed precision, construct the Context on **every** rank
with the same property.

```cpp
Context context(system, integrator, Platform::getPlatformByName("MpiCpu"),
                {{"NonbondedKernel", "CpuVector"}});
```

`CpuVector` shares the vector expression evaluator used by the native
`CpuCustomNonbondedForce`. It passes four or eight independent pairs at a
time to Lepton. Distances entering the expression, particle parameters,
global parameters and expression outputs use float precision. Pair
selection, periodic displacements, force projection, accumulation, MPI
exchange, bonded terms and integration stay in double precision. Both
kernels use the distributed neighbor list and can use the same rank-local
OpenMM thread pool.

The mixed precision option can change branches in expressions such as
`step()` or the rounded index of a discrete table. Validate each model
against Scalar before using it for production trajectories. A strictly
double-precision cutoff cannot prevent rounding inside the expression.
Invalid kernel names or inconsistent rank selections fail at preflight.

## Combining MPI ranks and CPU threads

Set the `Threads` property on each Context to the number of nonbonded
compute threads per rank. For two ranks with four workers each, launch
the program with `mpiexec -n 2` and use the following on both ranks.

```cpp
Context context(system, integrator, Platform::getPlatformByName("MpiCpu"),
                {{"Threads", "4"}, {"NonbondedKernel", "CpuVector"}});
```

The default of one executes directly on the calling thread. For larger
values, a Context with nonbonded terms creates one OpenMM `ThreadPool`.
Every rank must specify the same positive integer, at most the logical
processor count reported by its host. This per-rank check does not prevent
oversubscription across ranks. Plan rank placement and affinity for the
total number of workers on each host. The MPI initialization thread waits
or drives the forward exchange while workers compute. Only this thread
makes MPI calls, including profiling calls. Neighbor searches, migration, bonded evaluation
and Verlet updates still run on that thread.

For each selected nonbonded term, workers share the immutable candidate
list, current positions, parameter arrays and sorted exclusion indices.
Each starts with one range of candidates and claims further ranges from
an atomic counter. Each has its own Lepton evaluator and energy and pair
counters. All selected terms share one private force buffer per worker.
After the final term, workers sum disjoint intervals into the rank's owned
and ghost forces. The controlling thread then returns ghost forces before
integration. Scheduling changes the addition order, so repeated runs
can differ at floating-point roundoff.

The extra force storage for T workers is approximately
`T * (owned + cutoff ghosts) * sizeof(Vec3)` per rank plus retained
allocation capacity. Single-thread execution avoids this storage.
The kernel skips private force buffers when forces are not requested.
Verlet can still require forces for a kinetic energy report. Disabled
nonbonded groups skip the pool and the nonbonded exchange.

## Overlapping halo exchange with pair evaluation

The `OverlapHalo` Context property accepts `"true"` or `"false"` (default).
Use the same setting on every rank. The following example uses four
workers per rank and the double-precision pair evaluator.

```cpp
Context context(system, integrator, Platform::getPlatformByName("MpiCpu"),
                {{"Threads", "4"}, {"OverlapHalo", "true"}});
```

During the active ghost scan, save a contiguous run of candidates with
both endpoints owned locally. Use the longest run up to a limit of
4,096 candidates per worker. Recompute this interval whenever the
candidate slots change, including a change in ownership. The interval
requires two indices. The original list, its ordering and exclusion
cache stay intact.

On list reuse or repair the first selected nonbonded term posts the
coordinate exchange. The single-thread path evaluates the saved range
before waiting. With a pool, workers divide this range while the MPI
thread waits and unpacks. The controlling thread then releases a mutex
so workers can start the remaining blocks. A block spanning the saved
interval is split in two. Each candidate is visited once per term.
Later terms reuse the same coordinates. Reverse forces, bonded payloads
and migration still complete synchronously.

The full build already has current positions. A rank without active
links has no transfer. A rank with no independent range waits immediately.
Disabling overlap restores the immediate exchange in force preparation.
Early evaluation can change floating-point addition order. A nonblocking
send or receive does not guarantee background progress. Performance
depends on the MPI implementation, local work and rank imbalance.

## Ownership and memory

Before the first position assignment, each rank holds a block of global
IDs. Position assignment and every Verlet step route particles to contiguous
slabs along x, with periodic wrapping used to select the owner. The
stored coordinates stay unwrapped. Each migrating record includes the
global ID, position and velocity. One reduction selects the migration path.
When nobody moves, ranks skip the payload and bonded directory update.
For adjacent moves only the two periodic neighbors exchange counts, with
one unique peer at two ranks. For longer jumps, including position
assignment, an all-to-all count exchange discovers arbitrary sources.
Both paths send particle records directly to the final owners.

## Dynamic MPI domains

All ranks must select the same Context properties. For example, use
`{{"Threads", "2"}, {"LoadBalance", "PairWork"}, {"BalanceInterval", "100"}}`
to run two nonbonded workers per rank and sample every 100 Verlet steps.

| LoadBalance | Partition policy |
| --- | --- |
| `Off` (default) | Equal-width domains throughout, no balance collectives |
| `Particles` | One per particle |
| `PairWork` | One per particle plus one per evaluated pair, bond or angle anchored there |
| `CommunicationAware` | Refine the PairWork proposal using estimated halo, migration and search costs |

[CGDYN, Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11032353/#Fig1)
motivates recursive particle-count partitioning. Here the partition is limited
to one axis. `PairWork` extends the count model for OpenMM. Each selected
nonbonded term contributes separately after exclusions and the exact cutoff.
Pairs and bonds charge the lower particle ID, angles charge the center.
This measures work actually executed on a sampled step. Expression complexity,
MPI stalls and processor speed are outside this model.

`BalanceInterval` is a positive integer (default 100). Each `setPositions()`
restores equal widths and restarts the interval. Queries and edits to the
step counter leave the cadence unchanged. Single-rank runs skip balancing.
On sampling steps, each worker accumulates private counts for owned particles.
After reverse force exchange and integration, the controlling thread bins
these weights at the new wrapped coordinates. Ranks sum a histogram of
128 bins per rank along x. No global coordinate gather is needed.

Rank zero recursively splits that histogram in proportion to the number
of ranks on each side, retaining at least one bin per rank. It places cuts
near the middle of empty gaps. It broadcasts new cuts only if peak weight
exceeds 1.2 times the mean and the predicted peak drops by at least 10%.
Otherwise it broadcasts a no-change decision. Accepted cuts invalidate
the neighbor list on every rank. A single migration transfers all movers
to their final owners and updates bonded ownership. The next nonbonded
evaluation rebuilds the halo stencil, routes, pairs and exclusion caches.
Slabs thinner than the halo can have several peers on either side.

Each check uses a histogram reduction and a decision broadcast. Additional
storage scales as the rank count plus, for either work-based mode, one 64-bit counter
per owned particle per worker. Very frequent changes can cost more than
the saved computation. A single bin cannot be split. Compare against
`Off` and `Particles` on your workload using the
[dynamic domain benchmark](benchmarks/PR13_RESULTS.md).

### Communication-aware cuts

Select `{"LoadBalance", "CommunicationAware"}` on every rank. The default
remains `Off`. The new mode uses the same force ownership, sampling cadence
and two collective calls per check as `PairWork`. With B = 128 × ranks it
reduces 3B + 1 unsigned 64-bit values instead of B. The extra values count
particles per bin, expected crossings per bin boundary, and buffered pairs
in the current neighbor list. The reduction carries no particle IDs or
coordinates. Only rank zero searches for cuts.

The estimator uses the following score per rank in heuristic work units.
The coefficients are initial estimates for comparing proposals on the
same system. They are independent of profiling and hardware timings.

```text
steady = work + 2 × ghost slots + 3 × vector bytes / 8 + 64 × crossings
change = (12 × moved records + rebuild) / BalanceInterval
rebuild = 6 × owned particles + 0.75 × estimated buffered pairs
```

- The existing partition pays only the steady cost. Candidate partitions
  also pay for changing owners and rebuilding once. Work is the sampled
  `PairWork` weight. Estimated buffered pairs use the global ratio of
  current candidates to sampled work, scaled by each proposed domain's work.
  Unselected nonbonded groups incur no list or cutoff-halo costs.
- Count particles outside each slab in two periodic strips, rounding each
  width up to whole bins and counting overlapping strips only once. Use
  cutoff + 1.5 skins for snapshot slots and cutoff + one skin for potential
  active partners. Each potential partner exchanges a position and a
  returned force (48 bytes). The score charges for packing, transferring
  and unpacking each word. Actual active lists may be smaller. The model
  excludes separate bonded routes, network latency and MPI wait time.
- Moved records count incoming and outgoing particles relative to the
  current cuts at the same post-integration positions. For a repair risk
  estimate, extrapolate each x velocity over eight check intervals capped
  at 64 steps and one box length. Count crossed boundaries using a periodic
  difference array. This forecast never changes the physical trajectory.
- Sweep internal boundaries once in each direction. At each boundary,
  evaluate up to 128 bins either side, keeping adjacent slabs nonempty.
  Require a 3% reduction in the larger of the two predicted scores before
  moving away from the work-based cut. Retain the existing partition unless
  the largest full score falls by at least 5% and the original 10% peak
  work improvement guard also passes.

Avoiding a cut can preserve imbalance and increase time waiting in MPI.
Compare [time, payloads and repair counts](benchmarks/PR14_RESULTS.md)
before choosing a mode for a production workload.

## Bonded communication

The owner of the lower global particle ID computes a bond. For an angle
`(a, b, c)`, the owner of the center `b` computes the interaction once,
even if `a` and `c` belong to two different remote ranks. Each entry
retains its force index, topology index and original endpoint order.
This preserves repeated interactions and the Reference convention at
a periodic half-box tie. Endpoints can lie outside the cutoff halo.
Bonded-only systems need no neighbor list.

The angle kernel uses the Reference convention for nearly collinear arms,
bounding the cross product norm in the force denominator below by
`1e-6` nm². A zero-length arm triggers a collective error before integration.

For systems with harmonic forces, each rank stores a static topology
indexed by the particle responsible for each interaction, plus one integer
owner per particle. When particles migrate, each rank contributes its
arrival count to an `MPI_Allgather`. An `MPI_Allgatherv` distributes the arriving global
IDs, grouped by new owner. Every rank invalidates its routes, including
ranks that neither sent nor received a particle. Directory storage is
O(N) per rank and topology storage is O(bonds + angles). These replicated
costs and collective exchanges limit scaling.

At the next selected bonded evaluation, ranks rebuild local tasks and
request each remote ID once across all bonds and angles. An all-to-all
count discovery at route construction supports arbitrary bonded partners.
IDs, coordinates and returned forces travel only on nonempty links. Selecting any
harmonic group refreshes this entire shared set of coordinates, while
only selected interactions contribute. When forces are needed, the
reverse exchange sums contributions for each requested endpoint and
adds them to the owning rank's force buffer. The two exchange paths are
independent. A particle needed by both paths can be sent twice. Selecting
only nonbonded groups skips the bonded path, and vice versa.

## Halo, neighbor list and forces

1. Set the skin to 20% of the largest cutoff. The candidate search radius
   is `R = maxCutoff + skin`. At a full build, send each owned particle's ID
   and coordinates to every other slab within `R + skin/2`, including periodic
   images. A destination receives each particle at most once. The sparse
   count stencil allows `R + skin` between slabs because the sender can
   move up to half a skin after the build. It can span several slabs.
2. Bin owned particles and ghosts into a sparse 3D grid. The optional
   `CellScale` property accepts `"0.5"`, `"1"` (default) or `"2"` and scales
   the target cell width relative to the halo radius. Actual cells tile
   the box exactly. Search enough layers on each axis and visit each
   periodic cell at most once. Save the unwrapped build coordinates and
   global IDs of both owned particles and ghosts.
3. Only the owner of the lower global ID lists a pair. Each selected term
   independently applies exclusions and its strict minimum-image cutoff.
   The list is shared across terms. Mark a ghost active if a buffered
   candidate references it, even outside the physical cutoff or when
   the current mask skips a term. Exchange one byte per snapshot ghost
   when establishing or repairing routes. On subsequent evaluations
   refresh only active coordinates and test current distances. CpuVector
   duplicates a valid lane in a partial batch and discards the padding
   before accumulation.
4. Accumulate forces on both endpoints. Complete both selected reverse
   exchanges before the Verlet velocity and position updates. Migration
   follows integration. Reduce the potential energy once across all
   selected terms only on request.

### Reusing pairs after migration

Particle ownership still changes immediately after integration. At the
next selected nonbonded evaluation, one collective chooses the strongest
action requested by any rank.

* **Reuse** keeps the current list and routes if no ownership changed and
  all particles remain within half the skin of their build coordinates.
* **Repair** preserves the snapshot after a short crossing. The new
  owner looks up each promoted ID's build position locally and sends
  just that ID to its other snapshot holders. They remove its old route
  and append it under the new owner, in the sender's order. Unaffected
  ranks reuse their candidate list and active slots. All ranks participate
  in refreshing request masks, since a neighbor can need different exports.
  Ranks with changed slots remap retained pairs to current
  slots, drops rows for departed anchors and searches only the newly
  owned anchors. A row contains all buffered pairs with a given lower ID.
  Ranks with new anchors bin the local snapshot again. A missing partner
  during remapping triggers a local search of all rows at that snapshot.
* **Rebuild** searches every owned row on all ranks after a position
  assignment, a missing arrival in the snapshot or a displacement of at
  least half the skin. Only a full build resets the displacement origin.

At a repair, the original coordinate of a current anchor can lie less
than half a skin outside its current slab. The extra snapshot margin
covers the entire original search sphere. Every slab that can own the
particle before a rebuild already has its frozen coordinate. A repair
therefore needs no retransmission of build coordinates.
All retained and new rows thus refer to the same time. With both particles
moving less than half the skin, any pair now within cutoff was within
`R` at the build. This bound also applies through repeated crossings.

Scalar and CpuVector cache sorted candidate indices for each force's
exclusions. Compaction records contiguous retained ranges. A force with
the immediately preceding cache remaps its excluded indices through those
ranges and checks only appended pairs. A full build or a force that
missed multiple generations refreshes its cache over the whole local list.

The local state contains owned records, forces, ghost data, communication
routes and buffered pairs. The `System`, static parameter tables and
exclusions are replicated. Rank 0 allocates temporary global buffers for
input, output and temperature initialization. Payloads use posted receives
and sends with explicit peer ranks and distinct tags on the Context's
private communicator. The controlling thread waits for each phase to finish
before consuming buffers. Collective checks still occur on every step.
Small boxes can require every remote particle as a ghost. Local scheduling
among workers is independent of the MPI domain policy.

## Verification

The force-free tests compare 24 steps against CPU, checking wrapped and unwrapped
positions, velocities, forces, energies, time and step count. Scalar error
must be at most `1e-11 * max(1, abs(reference))`. An independent ownership
check uses analytical trajectories. Other cases cover invalid input on a
single rank, redistribution through empty ranks, and storage at 1,024 and
65,536 particles. The reported bytes count allocated particle capacity,
excluding metadata, transient buffers and MPI runtime memory.

The interacting tests run with 1, 2, 3 and 4 ranks using one or two compute
threads per rank. The dense cell test checks worker participation. Pair
traces must agree with both worker counts and exhaustive enumeration.

| Fixture | Checks |
| --- | --- |
| 2 moving particles | A buffered pair enters the cutoff without a rebuild, half-skin invalidation, empty ranks and collective failure on singular forces |
| 2 particles on 3 or 4 ranks | A stationary lower-ID owner returns force to a remote partner crossing twice between two other slabs |
| 4 particles with two cutoffs | Distances that round to the same float on either side of the cutoff, tail lanes, cached exclusions after a group change, out-of-range globals |
| 2 bonded particles | A stationary owner follows a partner migrating between remote ranks, including runs with more ranks than particles |
| 3 particles with harmonic angles | Two remote ends, moving center, repeated and reversed entries, periodic and unwrapped arms, half-box ties, collinear and singular cases, inconsistent rank inputs |
| 4 particles with harmonic bonds | Bond-only and mixed 12-step trajectories, a remote endpoint shared with angles beyond the halo, group masks, migration and coincident bond endpoints |
| 8 particles with Lennard-Jones interactions | Reverse force exchange before periodic migration, a cross-rank exclusion, global parameter changes and 12 steps against Reference and CPU |
| 10 particles with three crossings | New and retained rows, a masked term across repairs, exact search counts, cumulative displacement and a large jump against Reference |
| Five particles at a periodic seam | Opposite crossings, promotion from the extra snapshot margin, inactive ghosts and an original candidate entering cutoff |
| 62 particles at a seam | Blocking and overlapped Contexts, empty ranks, masked groups, dynamic parameters, migration, pair coverage and payload counts |
| Discrete tables | Rectangular and multiple lookups, reversed types, a zero attraction coefficient with nonzero repulsion, table snapshots and inconsistent rank inputs |
| 256 particles with two terms | Exhaustive multiset of force index and ordered global IDs, different cutoffs and exclusions, force groups, periodic corners and thin slabs |
| Equal counts with one dense region | Check sampled weight against actual pair ownership after moving cuts, including an exclusion |
| Communication-aware cuts | Compare halo sizes and Reference states, vary drift direction and migration lifetime, and mask a large excluded list to isolate rebuild cost |
| Translating cluster with bonds and angles | Compare forces and trajectories with Reference through repeated cuts, repair, empty ranks and periodic migration |
| 64 × 32 × 32 periodic Lennard-Jones lattice | Analytical energy, zero net force on each particle, 196,608 nearest-neighbor pairs and the exact number of ghosts per slab |

The Lennard-Jones trajectory uses a tolerance of `1e-10` for Scalar against
Reference and `5e-5` for comparisons involving CPU or CpuVector, scaled
by `max(1, abs(reference))`. Pair tracing is opt-in and local.
Only the tests gather the pair multiset for comparison. The cell-size sweep
reports total ghost copies divided by total owned particles and maximum
pair work divided by mean pair work. These metrics describe communication
volume and work distribution. They do not measure multi-node speedup.

### Optional openMICRON iSoLF POPC validation

The default suite is self-contained. To exercise the experimental platform
against saved Reference data, use a local openMICRON checkout at
`242130492b83cdaf961155776651f2c385607332` and Python with NumPy. Set
`OPENMICRON` to its path. From this repository's root, after the build above, run

```sh
python3 platforms/mpi_cpu/tests/prepare_popc.py \
  "$OPENMICRON/tests/fixtures/isolf_physics" build-mpi/mpi-popc
cmake -S . -B build-mpi -DOPENMM_MPI_CPU_POPC_FIXTURE="$PWD/build-mpi/mpi-popc"
cmake --build build-mpi --target TestMpiCpu --parallel 4
ctest --test-dir build-mpi -V --no-tests=error -R '^TestMpiPopc(Hybrid)?(Overlap)?_[1234]$'
```

The exporter checks all three input file hashes. Rerun it to generate
`full_frames.txt` if you used an earlier version. Each rank loads the
unchanged XML for the fixed 6.68 × 6.68 × 20 nm box with 640 beads.
Only rank 0 reads the coordinates and saved results. The system has
512 periodic bonds in group 1, 384 periodic angles in group 2 and a
custom nonbonded force with a 4 × 4 table and 896 exclusions in group 3.
The fixture has no barostat or center-of-mass motion remover.

Three frames, four rank counts, three cell scales and seven nonempty
group selections give 252 static cases per kernel, thread count and
overlap setting. Masks 2, 4 and 8 isolate each
term. Masks 6, 10 and 12 use sums of two saved terms. Mask 14 uses the
saved full-system energy and forces directly. The test checks each local
bond and angle index, ownership, the set size of distinct remote endpoints
and the global nonbonded pair multiset. Absolute error limits against the
saved Reference data are 1e-6 kJ/mol for potential energy and 1e-5 kJ/(mol nm)
per force component. For CpuVector with group 3 selected, both absolute
limits are 5e-3 in the respective units. The test checks this build's Reference platform and
reports one-thread CPU errors separately. In the log, `bondGhosts` counts
the shared bonded endpoints across ranks, `ownerBytes` measures the owner
array per rank and `ownerUpdates` includes initial redistribution.

At the default cell scale, a separate run starts from the input frame with
x velocities of −0.75 and 0.25 nm/ps on beads 152 and 603 respectively
(zero-based IDs). All other velocities start at zero. The test verifies
that an angle center changes owners in each multi-rank run, bonded routes
refresh and the nonbonded list keeps its original build. It compares
the initial state and every step of a 12-step Verlet trajectory at 1 fs
against independent Reference and one-thread CPU trajectories. The mixed
precision column applies whenever CPU or CpuVector participates.

| Maximum absolute error allowed | Scalar vs Reference | Mixed precision |
| --- | ---: | ---: |
| Potential energy (kJ/mol) | 1e-8 | 5e-3 |
| Kinetic energy (kJ/mol) | 1e-9 | 1e-4 |
| Force component (kJ/(mol nm)) | 1e-8 | 5e-3 |
| Position component (nm) | 1e-10 | 1e-8 |
| Velocity component (nm/ps) | 1e-9 | 1e-6 |

Clear the optional test directory with `-DOPENMM_MPI_CPU_POPC_FIXTURE=`.

### Scaling and communication

The [tiled iSoLF benchmark](benchmarks/README.md) runs the same fixed-box
workload on CPU and MpiCpu, with per-rank phase timings, MPI call times,
payload counts and tests of interactions across tile boundaries.
See the [Scalar and CpuVector comparison](benchmarks/PR8_RESULTS.md),
the [migration and exclusion cache comparison](benchmarks/PR9_RESULTS.md),
the [hybrid CPU measurements](benchmarks/PR10_RESULTS.md),
the [sparse exchange comparison](benchmarks/PR11_RESULTS.md),
the [overlap comparison](benchmarks/PR12_RESULTS.md),
the [dynamic domain comparison](benchmarks/PR13_RESULTS.md)
and the [communication-aware comparison](benchmarks/PR14_RESULTS.md).

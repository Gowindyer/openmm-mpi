# Tiled iSoLF POPC benchmark

Use this benchmark to compare OpenMM CPU thread counts and fixed-slab
MpiCpu rank counts on the same host. Each MPI rank uses a single thread.
Use the [POPC fixture instructions](../README.md#optional-openmicron-isolf-popc-validation)
to prepare the pinned openMICRON input and configure the build with testing,
CPU and MPI enabled. Use a Release build. The optional
`BenchmarkMpiPopc_smoke` test exercises two ranks on a 2 × 2 tiling.
It checks correctness and counters without imposing a speed threshold.
See the [single-host measurements](RESULTS.md) for an example analysis.

## Reproduce the sweep

Run from the repository root. The example uses a shared build on macOS.
Set the two library paths to the corresponding shared objects on Linux.
Give each run its own output file. Launch the jobs sequentially so that
they do not compete for cores.

```sh
build="$PWD/build-mpi"
cpu="$build/libOpenMMCPU.dylib"
mpi="$build/libOpenMMMpiCpu.dylib"
fixture="$build/mpi-popc"
cmake --build "$build" --target BenchmarkMpiPopc TestMpiCpu --parallel 4
ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^(BenchmarkMpiPopc_smoke|TestMpi.*)$'

mkdir -p "$build/runs"
for k in 4 10 22
do
    for p in 1 2 4 8
    do
        mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$k" 3 16 3 0 0 > "$build/runs/mpi${p}_k${k}.csv" || exit 1
        mpiexec -n 1 "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$k" 3 16 3 0 "$p" > "$build/runs/cpu${p}_k${k}.csv" || exit 1
    done
done
# Controlled translation across slab boundaries at fixed relative velocities.
for p in 1 2 4 8
do
    mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
        10 3 16 3 -2 0 > "$build/runs/drift${p}.csv" || exit 1
done
# Check whether the 4 vs 8 rank ordering persists over longer windows.
for p in 4 8
do
    mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
        10 8 128 3 0 0 > "$build/runs/long${p}.csv" || exit 1
done
python3 platforms/mpi_cpu/benchmarks/summarize.py \
    --output "$build/results" "$build"/runs/*.csv
```

The positional arguments after the plugin paths and fixture directory are
tiles per side, warmup steps, timed steps, repeats, initial x velocity in
nm/ps, and CPU thread count. Zero threads selects MpiCpu. CPU requires
a single process. Set the rank placement and thread affinity appropriate
to the machine and record them when reporting results.

## Workload and checks

The input frame has 640 beads in a 6.68 × 6.68 × 20 nm periodic box.
Each of the k² copies retains its 512 bonds, 384 angles, 896 exclusions,
particle masses and nonbonded parameters. The generator scales the box
along x and y, preserving the unwrapped coordinates within each lipid.
All tiles share the original nonbonded force, so beads interact across
tile boundaries. The cutoff is 1.7848827625527952 nm. MpiCpu uses a 20%
skin and the default cell scale. The 4, 10 and 22 grids give 10,240,
64,000 and 309,760 beads respectively.

Before timing, compare the initial energy divided by k² and **every**
force component with the saved single-tile Reference totals. The absolute
limits are 1e-6 kJ/mol and 1e-5 kJ/(mol nm) on MpiCpu. CPU uses 0.01
kJ/mol and 0.1 kJ/(mol nm) to allow for its single-precision pair path
on a larger box. MpiCpu also requires exactly 19,596 × k² initial
nonbonded interactions after exclusions. The rank logs contain the
observed maxima and the final potential energy per tile.

Each repeat resets the positions, velocities, time and step counter.
The 1 fs Verlet steps include all three forces. The default velocity is
zero. Uniform x drift changes which ranks own particles while leaving
initial internal motion unchanged. Compare migration, rebuild counts
and phase times with a zero-drift run. The tiled membrane is a repeated
engineering workload. It cannot establish equilibrium behavior or
the benefit of dynamic load balancing for a heterogeneous droplet.

## Interpreting the output

A single barrier precedes each timed window. Only `verlet.step(steps)`
is timed. Initialization, validation, warmup, state gathers and CSV output
are outside the window. Short windows are useful for profiling. For
steady-state throughput, lengthen the windows, check thermal stability
and include multiple migration and rebuild events.

- Raw CSV rows describe one rank and one repeat. Time fields use seconds
  per window. `owned` is the final particle count. Ghost and candidate
  counts refer to the last prepared lists. Pair, migration, build and MPI
  call counts cover the entire window. CPU rows only report wall time,
  particle count and validation fields. Profiling fields are zero on CPU.
- `summary.csv` reports the median across repeats of the maximum rank
  wall time per step and its range. Speedup uses one rank or one CPU
  thread of the same platform, workload, drift and step settings.
  Phase fractions use summed rank seconds across all repeats divided
  by summed rank wall seconds. Imbalances are the median of the
  per-repeat maximum divided by the rank mean.
- `phases.csv` gives rank mean, p50, p95 and maximum milliseconds per
  step for each repeat using linear interpolation between sorted ranks.
  These describe rank averages over a window. They do not capture
  individual slow steps. The maximum of each phase can occur on a
  different rank.
- `nonbonded` covers candidate traversal, exclusions, distance and cutoff
  checks, expression evaluation and force accumulation. `bonded` covers
  bonds and angles. `neighbors` builds local buffered pairs. `routes`
  builds communication maps. `ghost`, `reverse`, `integrate` and `migrate`
  measure local work with nested MPI calls subtracted. `other` is the
  residual wall time, including dispatch and buffer initialization.
- `mpi` sums blocking calls in the Verlet path. Its five components cover
  request and validity checks, route construction, coordinate exchange,
  force return and migration including the owner directory. These times
  include waiting for slower ranks. They cannot isolate network latency
  or establish inter-node bandwidth.
- `vector_bytes_step` sums the sent position and force vectors over all
  ranks per step, including both bonded and cutoff paths. It excludes
  IDs, migration records, control messages and protocol overhead.
  `ghost_owned` counts cutoff ghost copies per owned bead.
  `builds_per_window` and `bond_builds_per_window` are per-rank averages.

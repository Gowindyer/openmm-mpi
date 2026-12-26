# Tiled iSoLF POPC benchmark

Use this benchmark to compare OpenMM CPU thread counts and distributed
MpiCpu configurations on the same host. Each MPI rank uses one compute
thread by default.
Use the [POPC fixture instructions](../README.md#optional-openmicron-isolf-popc-validation)
to prepare the pinned openMICRON input and configure the build with testing,
CPU and MPI enabled. Use a Release build. The optional smoke tests
exercise Scalar and CpuVector on two ranks with a 2 × 2 tiling. They
check correctness and counters without imposing a speed threshold.
See the [original measurements](RESULTS.md), [kernel comparison](PR8_RESULTS.md),
[migration comparison](PR9_RESULTS.md), [hybrid measurements](PR10_RESULTS.md),
[sparse exchange measurements](PR11_RESULTS.md), [overlap results](PR12_RESULTS.md),
the [dynamic domain results](PR13_RESULTS.md) and the
[communication-aware comparison](PR14_RESULTS.md).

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
ctest --test-dir "$build" --output-on-failure --no-tests=error -R '^(BenchmarkMpiPopc.*smoke|TestMpi.*)$'

mkdir -p "$build/runs"
compare_kernels() {
    ranks="$1"
    label="$2"
    shift 2
    for kernel in Scalar CpuVector
    do
        mpiexec -n "$ranks" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$@" 0 "$kernel" > "$build/runs/${label}_${ranks}_${kernel}.csv" || exit 1
    done
}
for k in 4 10 22
do
    for p in 1 2 4 8
    do
        compare_kernels "$p" "k$k" "$k" 3 16 3 0
        mpiexec -n 1 "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$k" 3 16 3 0 "$p" > "$build/runs/cpu${p}_k${k}.csv" || exit 1
    done
done
# Controlled translation across slab boundaries at fixed relative velocities.
for p in 1 2 4 8
do
    compare_kernels "$p" drift 10 3 16 3 -2
done
# Check whether the 4 vs 8 rank ordering persists over longer windows.
for p in 4 8
do
    compare_kernels "$p" long 10 8 128 3 0
done
python3 platforms/mpi_cpu/benchmarks/summarize.py \
    --output "$build/results" "$build"/runs/*.csv
```

The positional arguments after the plugin paths and fixture directory are
tiles per side, warmup steps, timed steps, repeats, initial x velocity in
nm/ps, and CPU thread count. Zero selects MpiCpu, which takes an optional
kernel (`Scalar` by default or `CpuVector`) followed by optional compute
threads per rank (default 1) and an optional `OverlapHalo` value
(`true` or `false`, default `false`). An optional final triple selects the
[layout and domain policy](#dynamic-domains). CPU requires a single process and no further
arguments. Set rank placement and
thread affinity for the machine and record them when reporting results.

For a before/after comparison, keep each revision's logs in a separate
directory. Run the same workload on both builds. The following example
also works with original PR8 rank logs.

```sh
python3 platforms/mpi_cpu/benchmarks/summarize.py \
    --output "$build/before" "$build"/runs-before/*.csv
python3 platforms/mpi_cpu/benchmarks/summarize.py \
    --baseline "$build/before/summary.csv" --output "$build/after" "$build"/runs-after/*.csv
```

`vs_baseline` is the earlier median divided by the new median. The script
requires the same platform, kernel, tiling, particle count, rank count,
thread count, drift, warmup and step count for every compared row.
The extra sustained-drift case in the PR9 report uses four ranks and
arguments `4 8 128 3 -2 0 Scalar` or `4 8 128 3 -2 0 CpuVector`.
To check which migrations bookend the eight-rank drift window, time
one step with `10 2 1 1 -2 0 CpuVector` and `10 18 1 1 -2 0 CpuVector`.
Sum the `migrants` field over ranks for steps 3 and 19 respectively.

## Fixed budget of eight compute threads

Use the build and plugin paths above. These runs cover all four layouts,
both kernels and native CPU, including uniform drift for every size.
The longer vector cases repeat the 64,000-bead comparison and the small
drift case in reverse layout order. Keep these logs separate from earlier
sweeps. For the PR12 overlap sweep, append `true` immediately after
`"$((8/p))"` in both MPI commands below. Omit the extra argument for
the PR11 executable and keep native CPU invocations unchanged.

```sh
out="$build/hybrid"
mkdir -p "$out"
for k in 10 4 22
do
    for drift in 0 -2
    do
        mpiexec -n 1 "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$k" 3 16 3 "$drift" 8 > "$out/${k}_${drift}_CPU.csv" || exit 1
        for p in 1 2 4 8
        do
            for kernel in CpuVector Scalar
            do
                mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
                    "$k" 3 16 3 "$drift" 0 "$kernel" "$((8/p))" \
                    > "$out/${k}_${drift}_${p}_${kernel}.csv" || exit 1
            done
        done
    done
done
long_window() {
    k="$1"
    drift="$2"
    for p in 8 4 2 1
    do
        mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            "$k" 8 128 3 "$drift" 0 CpuVector "$((8/p))" > "$out/long_${k}_${drift}_${p}.csv" || exit 1
    done
    mpiexec -n 1 "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
        "$k" 8 128 3 "$drift" 8 > "$out/long_${k}_${drift}_CPU.csv" || exit 1
}
long_window 10 0
long_window 10 -2
long_window 4 -2
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$build/hybrid-results" "$out"/*.csv
```

To compare versions, repeat the fixed-budget sweep in separate directories
using the corresponding benchmark executable and plugins. Pass the raw
logs to the newer summarizer to include mean time in MPI on both sides.

```sh
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$build/before" "$pr10"/*.csv
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$build/after" \
    --baseline "$build/before/summary.csv" "$pr11"/*.csv
```

## Comparing the two exchange schedules

Use the same executable for both settings to measure just the scheduling
change. Select separate output directories so old CSV files cannot be
mixed with new trials. This example measures 64,000 beads with drift.

```sh
for mode in false true
do
    mkdir -p "$build/halo-$mode"
    for p in 2 8
    do
        mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
            10 8 128 4 -2 0 CpuVector "$((8/p))" "$mode" \
            > "$build/halo-$mode/$p.csv" || exit 1
    done
done
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$build/sync" "$build/halo-false"/*.csv
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$build/overlap" \
    --baseline "$build/sync/summary.csv" "$build/halo-true"/*.csv
```

The [reported paired measurements](PR12_RESULTS.md) use one repeat per
launch to alternate settings. This produces one CSV per job with repeat
index zero. The trial number in each filename distinguishes the four
jobs for each setting. Keep these files separate from the complete sweep.

```sh
mkdir -p "$build/paired"
for trial in 1 2 3 4
do
    case "$trial" in
        1|4) order="false true" ;;
        2|3) order="true false" ;;
    esac
    case "$trial" in
        1|3) cases="2,0 8,-2 2,-2 8,0" ;;
        2|4) cases="8,0 2,-2 8,-2 2,0" ;;
    esac
    for job in $cases
    do
        p=${job%,*}
        drift=${job#*,}
        for mode in $order
        do
            mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
                10 8 128 1 "$drift" 0 CpuVector "$((8/p))" "$mode" \
                > "$build/paired/pair_${trial}_${p}_${drift}_${mode}.csv" || exit 1
        done
    done
done
```

## Dynamic domains

Use the three trailing arguments together, for example
`0 CpuVector 2 false Cluster PairWork 8` after the x velocity.
They select a layout, `LoadBalance` and `BalanceInterval`. Omitting
all three preserves `Sheet Off 100`. The following sweep reproduces the
[dynamic domain comparison](PR13_RESULTS.md). Run each of the three modes once
per trial and rotate the order. Each launch emits repeat zero. The final
step copies the trial number to the repeat column before summarizing.

```sh
out="$build/balance"
mkdir -p "$out"
for job in 4-Cluster-4-64 4-Seam-4-64 4-Cluster-2-64 4-Cluster-8-64 4-Even-4-64 8-Cluster-4-32 \
           4-Mixed-4-64 4-Mixed-2-64 4-Mixed-8-64
do
    IFS=- read -r side layout p steps <<EOF
$job
EOF
    for trial in 0 1 2
    do
        case "$trial" in
            0) order="Off Particles PairWork" ;;
            1) order="Particles PairWork Off" ;;
            2) order="PairWork Off Particles" ;;
        esac
        for mode in $order
        do
            file="$out/${job}-${mode}-$trial.csv"
            mpiexec -n "$p" "$build/BenchmarkMpiPopc" "$cpu" "$mpi" "$fixture" \
                "$side" 3 "$steps" 1 -2 0 CpuVector "$((8/p))" false "$layout" "$mode" 8 \
                > "$file" || exit 1
            awk -F, -v OFS=, -v trial="$trial" 'NR > 1 {$10=trial} {print}' "$file" > "$file.trial"
        done
    done
done
python3 platforms/mpi_cpu/benchmarks/summarize.py --output "$out/results" "$out"/*.trial
```

`Sheet` uses the original tiling described below. The other layouts use
eight copies of that tiling with the membrane normal along x. All have
the same box (320 × 6.68k × 6.68k nm), particle count (5120k²) and force
definitions. They are controlled load tests with an imposed drift.

| Layout | Starting positions along x |
| --- | --- |
| Even | Eight bilayers with centers near 10, 50, …, 290 nm |
| Cluster | Eight bilayers near 10, 30, …, 150 nm, leaving half the box empty |
| Seam | Cluster translated by −10 nm so the first bilayer crosses the periodic boundary |
| Mixed | Even with the last four bilayers split into dilute groups of intact lipids |

In `Mixed`, translate each five-bead lipid in the second half by
`10*(lipidIndex % 4)-5` nm along x. Each 40 nm slice still contains the
same number of lipids. The first half has 19,596 initial interacting pairs
per tile and the second has 4,795, counted by minimum-image distances
after exclusions. The benchmark checks the global count, the mean energy
per tile and every force component. For the dilute half it generates an
independent Reference result on one tile with a 40 nm normal dimension
before timing. The remaining tiles use the saved input-frame result.

The rank log records normalized domain boundaries (`cutLeft`, `cutRight`)
and the number of evaluated pairs at the final energy query (`finalPairs`).
`final_pair_max_mean` uses this query outside timing. `pair_max_mean`
covers the full timed window, including any initial imbalance.
`firstImbalance` and `firstPrediction` use the selected weights for the
first timed check and are zero without a check. `balanceChecks` counts
checks, `rebalances` counts accepted changes and `balanceMigrants` counts
all outgoing particles on those steps, including any ordinary motion.
`balance_s` measures histogram construction, reduction and decision, excluding
the in-kernel counting. `balanceMigration_s` measures migration on changed
steps. Both overlap existing phase totals. Their summary values are mean
milliseconds per rank per window. Subsequent list rebuilds appear in the
usual phases. `vs_fixed` divides the matched `Off` median by the dynamic
median for the same interval, layout, kernel, ranks and thread count.

### Communication-aware comparison

Use the [dynamic domain sweep](#dynamic-domains) with a new output
directory, for example `out="$build/communication-aware"`. Keep the same
nine cases, three warmup steps, 32 or 64 timed steps, eight compute
threads and interval of eight. Replace the trial loop header and order
selection with the following lines, keeping the inner launch, trial
renumbering and summary commands unchanged.

```sh
    for trial in 0 1 2 3
    do
        case "$trial" in
            0|3) order="PairWork CommunicationAware" ;;
            1|2) order="CommunicationAware PairWork" ;;
        esac
```

`vs_pair_work` divides the matched PairWork median by the
CommunicationAware median. Values above one favor the new policy.
`balanceInputBytes` reports one rank's total histogram input to
`MPI_Allreduce` across the window. The summary divides it by the
number of timed steps and averages over ranks and repeats as
`balance_input_bytes_rank_step`. This measures logical input size.
The actual bytes on the network depend on the collective algorithm.
Keep it separate from the coordinate and force payload in
`vector_bytes_step`, summed over ranks, which excludes collective inputs,
migration records, masks and IDs. `mpi_mean_ms` includes synchronization
and waiting. For the model and limits see
[communication-aware cuts](../README.md#communication-aware-cuts).

## Workload and checks

For the default `Sheet` layout the input frame has 640 beads in a
6.68 × 6.68 × 20 nm periodic box.
Each of the k² copies retains its 512 bonds, 384 angles, 896 exclusions,
particle masses and nonbonded parameters. The generator scales the box
along x and y, preserving the unwrapped coordinates within each lipid.
All tiles share the original nonbonded force, so beads interact across
tile boundaries. The cutoff is 1.7848827625527952 nm. MpiCpu uses a 20%
skin and the default cell scale. The 4, 10 and 22 grids give 10,240,
64,000 and 309,760 beads respectively.

Before timing, compare the initial energy divided by k² and **every**
force component with the saved single-tile Reference totals. The absolute
limits are 1e-6 kJ/mol and 1e-5 kJ/(mol nm) for Scalar. CpuVector
uses 0.005 kJ/mol and 0.005 kJ/(mol nm). CPU uses 0.01
kJ/mol and 0.1 kJ/(mol nm) to allow for its single-precision pair path
on a larger box. On `Sheet`, MpiCpu also requires exactly 19,596 × k² initial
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
  thread of the same kernel, workload, drift and step settings.
  `vs_scalar` divides the Scalar median by the CpuVector median for
  matching workloads, ranks and threads per rank. A value above one favors CpuVector.
  `vs_pure_mpi` and `vs_native_cpu` divide the respective baseline time by
  the measured MPI time at equal total compute threads and workload.
  The pure MPI baseline uses the same kernel with one thread per rank.
  A value above one favors the measured layout. These ratios require
  the corresponding controls in the same sweep.
  `min_worker_pairs` and `max_worker_pairs` are the smallest and largest
  per-worker pair counts over timed windows and ranks. Work is dynamically
  scheduled. Faster workers can legitimately process more pairs.
  `peak_worker_force_bytes_rank` is the maximum allocated private force
  capacity on one rank. It excludes expression workspaces and shared arrays.
  Logs without a kernel field are read as Scalar for MpiCpu and CPU for
  native runs. Summarize separate sweeps into different directories to
  avoid duplicate rank records.
  Phase fractions use summed rank seconds across all repeats divided
  by summed rank wall seconds. Imbalances are the median of the
  per-repeat maximum divided by the rank mean.
- `phases.csv` gives rank mean, p50, p95 and maximum milliseconds per
  step for each repeat using linear interpolation between sorted ranks.
  These describe rank averages over a window. They do not capture
  individual slow steps. The maximum of each phase can occur on a
  different rank.
- `nonbonded` covers candidate traversal, exclusions, distance and cutoff
  checks, expression evaluation, worker dispatch and local force reduction.
  The parent measures elapsed time around the pool. `bonded` covers
  bonds and angles. `neighbors` covers the local search, snapshot lookup
  and pair remapping. `routes`
  builds communication maps. `ghost`, `reverse`, `integrate` and `migrate`
  measure local work with nested MPI calls subtracted. `other` is the
  residual wall time, including dispatch and buffer initialization.
- `mpi` sums time in MPI including posting requests and waiting for them.
  Its five components cover request and validity checks, route construction
  (including repair notifications), current coordinate exchange,
  force return and migration including the owner directory. These times
  include waiting for slower ranks. They cannot isolate network latency
  or establish inter-node bandwidth. `mpi_mean_ms` is the mean over all
  ranks, steps and repetitions. `calls_per_step` counts each send, receive
  and wait separately. A sparse exchange can use more calls than a collective.
- `mpi_ghost_mean_ms` covers all forward coordinate MPI calls per rank per
  step, including bonded transfers. `halo_wait_mean_ms` counts only the wait
  for refreshed nonbonded coordinates. It is already included in MPI time.
  Worker computation can occur during this wait. Exclusive phase timers
  follow the controlling thread, so concurrent worker time is never added
  a second time.
- `halo_refreshes_per_rank` and `overlap_steps_per_rank` count refreshes
  and scheduled overlap windows per measured interval, averaged over
  ranks and repetitions. `early_candidates_step` and `early_pairs_step`
  count candidates assigned to the independent range and interactions
  actually evaluated there after exclusions and cutoff, summed across
  ranks per step. They measure available work, not time hidden by MPI.
- `vector_bytes_step` sums the sent position and force vectors over all
  ranks per step, including both bonded and cutoff paths. It excludes
  repair coordinates, IDs, migration records, control messages and protocol
  overhead. `reference_bytes_step` reports extra build coordinates sent on
  repair in older versions. A full build uses current positions. Its
  `snapshot_extra_bytes_step` is the subset of forward bytes with no matching
  force return. `ghost_owned` counts snapshot ghost copies per owned bead.
  `active_ghost_owned` uses only slots required by buffered candidates.
- `halo_id_bytes_step` and `halo_mask_bytes_step` count nonbonded route IDs
  and request masks sent globally. `max_halo_peers` is the largest count
  stencil on one rank. `halo_messages_step` counts nonbonded coordinate and
  force sends across ranks. `migration_windows` counts steps with at least
  one migration, averaged over repetitions.
  These counters exclude count discovery, MPI headers and internal traffic.
  `builds_per_window`, `repairs_per_window` and `bond_builds_per_window`
  are per-rank averages for full searches, nonbonded route repairs and
  bonded route refreshes. `searched_rows_per_window` sums the number
  of lower-ID particles searched across ranks, including empty rows.
  A repair still updates routes and can remap many pairs. Search counts
  alone do not measure total work.
- Migration occurs after the force calculation. A crossing in the last
  measured step can trigger a repair outside the window. Conversely, a
  warmup crossing can trigger a repair in the first measured step.
  For PR7 and PR8 logs, the summarizer infers all particles were searched
  on every full build and sets repair counters to zero.

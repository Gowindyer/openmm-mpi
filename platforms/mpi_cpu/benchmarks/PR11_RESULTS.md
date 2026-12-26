# PR11 · Sparse MPI exchange and incremental halo repair

PR11 reduced position and force payloads in all 45 multi-rank
configurations. The clearest wall-time gain in the paired tests was
at 8×1 with drift. For 64,000 beads, mean MPI time decreased 11.4%
and median step time decreased 5.0%. Without drift the same layout
took 2.9% longer. The faster 2×4 layout changed by less than 1%
in either direction despite sending about 60% fewer vector bytes.

## Method

Both versions used a Release build of the same OpenMM core, MPICH 4.3.2,
and the same fixed-box iSoLF POPC fixtures on one eight-core Apple M1 with
8 GiB of memory. The PR10 control plugin and benchmark were compiled
separately from `7a977a5b2`. The [reproduction commands](README.md#fixed-budget-of-eight-compute-threads)
exercise all 69 configurations from [PR10](PR10_RESULTS.md) per version.
There are 60 MpiCpu configurations and nine native CPU controls per sweep.
All jobs ran sequentially without explicit pinning.

There are eight compute threads in every layout. For instance, 2×4 runs
two ranks with four workers apiece. Initial drift is along x in nm/ps.
Each repeat uses a 1 fs Verlet step with three warmup and 16 measured
steps or eight warmup and 128 measured steps. We time integration and force
evaluation, excluding Context construction, state gathers and initial
validation. A repair can fall just inside or outside the window.

Step time in ms is the median across repeats of the slowest rank's time
divided by steps. MPI time in ms is the mean per rank per step across all
repeats and includes waiting. Negative time changes mean faster execution.
Vector savings compare total current positions and returned forces sent
by both bonded and nonbonded paths. They exclude additional reference
coordinates sent on PR10 repairs, IDs, masks, counts, migration records
and MPI protocol overhead.

## Matched 64,000-bead runs

The complete sweeps ran PR10 first and then PR11. Native CPU times
changed between those batches even though both used the same native
library. To check sensitivity to order, we also ran four pairs of fresh
128-step CpuVector jobs per configuration. PR10 went first in pairs 1
and 4, and PR11 went first in pairs 2 and 3. The last column counts pairs
in which PR11 had lower step time.

| Layout | Drift | PR10 ms | PR11 ms | Change | PR10 MPI ms | PR11 MPI ms | Vector savings | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×4 | 0 | 24.98 | 25.16 | +0.7% | 1.11 | 1.21 | 62.0% | 3/4 |
| 8×1 | 0 | 29.55 | 30.41 | +2.9% | 6.93 | 7.48 | 30.5% | 1/4 |
| 2×4 | -2 | 27.00 | 26.76 | -0.9% | 1.08 | 1.12 | 60.1% | 3/4 |
| 8×1 | -2 | 38.15 | 36.24 | -5.0% | 12.66 | 11.22 | 32.6% | 4/4 |

For 8×1 with drift, PR11 was faster in all four trials. At 8×1 without
drift the direction differed from the separate batches below. At 2×4,
the absolute MPI cost was near 1 ms per step. The transfer savings
had little impact on total time. The table compares the two independent
medians. The count of wins instead compares the two runs within each
pair, so a majority of wins can accompany a slightly slower median.

## Full sweeps

Selected CpuVector results from the two sequential batches, three
repeats per configuration. Each row compares identical particle counts,
velocities, rank and worker counts, and timing windows.

| Beads | Steps | Drift | Layout | PR10 ms | PR11 ms | Change | PR10 MPI ms | PR11 MPI ms | Vector savings |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 128 | -2 | 2×4 | 4.21 | 4.44 | +5.5% | 0.28 | 0.31 | 60.1% |
| 10,240 | 128 | -2 | 8×1 | 6.75 | 6.92 | +2.5% | 2.73 | 2.78 | 42.3% |
| 64,000 | 128 | -2 | 2×4 | 25.15 | 27.17 | +8.0% | 0.90 | 1.09 | 60.1% |
| 64,000 | 128 | -2 | 8×1 | 36.83 | 34.85 | -5.4% | 12.14 | 9.32 | 32.6% |
| 64,000 | 128 | 0 | 2×4 | 23.85 | 25.32 | +6.2% | 0.97 | 1.07 | 62.0% |
| 64,000 | 128 | 0 | 8×1 | 29.57 | 28.56 | -3.4% | 7.39 | 5.70 | 30.5% |
| 309,760 | 16 | -2 | 2×4 | 122.02 | 120.90 | -0.9% | 3.12 | 2.50 | 62.5% |
| 309,760 | 16 | -2 | 8×1 | 152.96 | 149.85 | -2.0% | 29.47 | 25.84 | 33.9% |
| 309,760 | 16 | 0 | 2×4 | 101.82 | 112.20 | +10.2% | 2.87 | 2.17 | 62.0% |
| 309,760 | 16 | 0 | 8×1 | 129.52 | 127.41 | -1.6% | 21.49 | 16.56 | 28.4% |

Across the nine native CPU controls, the median change in step time
between sweeps was +13.3%. The one-rank CpuVector control also took
12.5% longer at the median, with no inter-rank traffic. Treat these
sequential comparisons as measurements of the two batches. They cannot
isolate small performance changes caused by the code alone.

Across the nine CpuVector workloads at 8×1, the median per-case change
in mean time in MPI was −23.0% and the median change in step time was
−1.6%. At 2×4 the changes were +10.6% and +10.2%. The corresponding
six Scalar workloads had median step-time changes of +3.6% at 8×1 and
+20.5% at 2×4. In particular, a smaller vector payload does not
guarantee a faster simulation.

## What moved between ranks

PR10 refreshed the whole cutoff halo and sent its build coordinates
again on a short crossing. PR11 stores an extra half skin of frozen
positions at each full build. A promoted particle retains its snapshot
and tells the other holders its ID. A one-byte request per snapshot
slot selects the active routes at build and repair. Each active ghost
participates in the buffered candidate list, including partners that
can enter the physical cutoff during reuse.

All 45 multi-rank cases sent fewer current-position and force bytes.
Across both kernels the reduction ranged from 60.1% to 62.5% at 2×4,
37.6% to 64.8% at 4×2 and 28.4% to 42.4% at 8×1. PR11 sent zero
repair reference coordinates in all cases. The following are global
bytes per step averaged over the three repeats with drift −2 nm/ps
using CpuVector. Vector columns include full-build current positions.
ID and mask columns include nonbonded route updates only.

| Beads | Layout | PR10 vectors | PR11 vectors | PR10 repair positions | PR11 IDs | PR11 masks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64,000 | 2×4 | 395,640 | 157,858 | 15,488 | 261 | 709 |
| 64,000 | 8×1 | 1,746,998 | 1,177,282 | 481,635 | 1,166 | 20,344 |
| 309,760 | 2×4 | 825,132 | 309,144 | 55,044 | 22 | 2,294 |
| 309,760 | 8×1 | 3,871,296 | 2,557,428 | 1,186,680 | 154 | 49,445 |

At 64,000 beads, 8×1 with drift needed 72 repairs and one full build
in 128 steps. The nonbonded count stencil reached two peers per rank.
The share of aggregate rank time spent in MPI went from 32.4% to
26.7%. At 2×4 there were ten repairs, one full build and one peer.
The MPI share went from 3.6% to 4.0%.

The sparse schedule posts receives and sends only along nonempty links.
A rank waits for completion before consuming the results. One send, one
receive and one wait count as three MPI calls. A higher call count can
coexist with fewer bytes. Global validity checks, bonded ownership
updates and count discovery for long jumps or arbitrary bonded partners
remain collective. No overlap of communication and computation is assumed.

## Correctness and scope

All 25 targeted CTest cases passed. A separate eight-rank run of the
synthetic tests also passed. Both kernels ran at one through four
ranks with one and two compute threads. The 1,008 static iSoLF checks
and 16 short trajectories include comparison against Reference and CPU.
Additional tests exercise simultaneous crossings, promotion from the
extra margin, buffered pairs entering cutoff, empty ranks, periodic
wraparound, exact lattice ghost selection and long jumps.

Comparing all 702 raw records per version, the per-rank particle,
bonded ghost, candidate, pair, migration, search and repair counts
matched. The final MpiCpu potential energy differed by at most
1.01e-11 kJ/mol per 640-bead tile within each kernel. Every timed
window balanced the active forward and reverse payload after subtracting
the extra full-build coordinates.

The machine has shared memory and heterogeneous cores. These measurements
cannot establish inter-node bandwidth or predict performance on other
topologies. The extra snapshot margin and packed buffers consume memory.
The active set depends on global ID order and local geometry. Thin slabs
can require all ranks as neighbors. Ownership remains fixed by slab.

# PR12 · Overlap MPI communication and nonbonded computation

**Overlap is opt-in.** In four paired trials on a single host, 2×4
(two MPI ranks with four workers each) produced the lowest median step
time at both drift settings. Overlap shortened the 2×4 medians by 1.6%
without drift and 4.0% with drift. At 8×1 with zero drift it was slower
in all four trials. Existing runs retain the immediate wait by default.
Use [the Context setting](../README.md#overlapping-halo-exchange-with-pair-evaluation)
to compare the two schedules on a target machine.

## What can overlap

On reuse and repair steps, the first selected pair term posts receives
and sends for the current halo. Each rank caches a contiguous range of
owned–owned candidates when the slots change. The range is capped at
4,096 entries per worker so the rank can return to MPI promptly. The
pair list and its exclusion indices keep their original order.

With multiple workers, the controlling thread completes the exchange
while workers evaluate the independent range. Remaining work requires
the unpacked coordinates. With one compute thread the rank evaluates
that range between posting and waiting. This schedule relies on the
MPI library for background progress. Full builds already carry current
positions. The bonded path, reverse exchange and migration are synchronous.

## Paired measurements

Both columns below use the same PR12 binary. Only the `OverlapHalo`
property changes. The 64,000-bead fixed-box iSoLF POPC system ran with
CpuVector, 1 fs Verlet steps, eight warmup steps and 128 measured steps.
Drift is the initial x velocity in nm/ps. Jobs ran sequentially. For each
of four trials per layout and drift, we started fresh jobs with overlap
off and on. Off went first in trials one and four. On went first in two
and three.

Step time is the median of the four slowest-rank times divided by steps.
MPI and halo wait are mean times per rank per step. A negative change
means the overlap schedule took less time. The last column counts
individual trials where overlap had a lower step time.

| Layout | Drift | Off ms | On ms | Change | MPI off ms | MPI on ms | Wait off µs | Wait on µs | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2×4 | 0 | 23.93 | 23.55 | -1.6% | 0.78 | 0.84 | 10.7 | 17.4 | 3/4 |
| 8×1 | 0 | 26.43 | 27.89 | +5.5% | 4.41 | 5.67 | 67.0 | 332.5 | 0/4 |
| 2×4 | -2 | 26.03 | 24.98 | -4.0% | 0.84 | 0.74 | 11.1 | 19.3 | 3/4 |
| 8×1 | -2 | 33.43 | 32.05 | -4.1% | 8.48 | 7.62 | 367.7 | 336.9 | 3/4 |

For 8×1 without drift the mean forward wait rose from 67.0 to
332.5 µs. With drift, total step time fell by 4.1% and the mean
forward wait fell by 30.8 µs. At 2×4 both forward waits increased,
even as median step time fell. Changes in that single wait cannot
account for the differences in total time. Four trials per case are
insufficient to predict small gains on other runs.

With 2×4, the early range accounted for 0.96% of evaluated pairs
without drift and 0.95% with drift. At 8×1 the corresponding fractions
were 0.72% and 0.68%. These are counts for the first selected term.
All trials had identical payload and MPI call counts across settings.

The halo wait column counts only the controlling thread's `MPI_Waitall`
for current nonbonded coordinates. Its time is included in the MPI
column and can coincide with useful worker computation. It excludes
packing, unpacking, posting, bonded transfers and all reverse exchanges.
The number of pairs assigned to early evaluation measures available work.
Neither counter directly measures time hidden by the network.

## PR11 and PR12 sweeps

The [full workload](README.md#fixed-budget-of-eight-compute-threads)
uses 60 MPI configurations and nine native CPU controls per version.
PR12 used overlap enabled. PR11 was built separately from `d977d2260` using the same compiler flags
and OpenMM core. We ran the PR11 batch before PR12. Each configuration
used three repeats. The short cases used three warmup steps and 16 timed
steps. Long cases used eight warmup steps and 128 timed steps. The selected
CpuVector results report total MPI time and the forward coordinate subset
(including bonded traffic), both in ms per rank per step. Early pairs
are the actual interactions evaluated from the independent range across
all ranks per step, after exclusions and the cutoff.

| Beads | Steps | Drift | Layout | PR11 ms | PR12 ms | Change | MPI 11 | MPI 12 | Forward 11 | Forward 12 | Early pairs |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 128 | -2 | 2×4 | 4.33 | 4.09 | -5.7% | 0.31 | 0.32 | 0.008 | 0.007 | 13,233 |
| 10,240 | 128 | -2 | 8×1 | 9.40 | 5.70 | -39.4% | 5.94 | 1.80 | 0.278 | 0.077 | 1,291 |
| 64,000 | 128 | -2 | 2×4 | 26.59 | 24.78 | -6.8% | 1.33 | 0.61 | 0.017 | 0.024 | 18,555 |
| 64,000 | 128 | -2 | 8×1 | 59.20 | 34.60 | -41.6% | 25.60 | 9.33 | 1.528 | 0.561 | 13,269 |
| 64,000 | 128 | 0 | 2×4 | 33.14 | 24.36 | -26.5% | 1.61 | 0.75 | 0.023 | 0.021 | 18,896 |
| 64,000 | 128 | 0 | 8×1 | 58.79 | 31.28 | -46.8% | 28.71 | 7.37 | 1.386 | 0.521 | 14,152 |
| 309,760 | 16 | -2 | 2×4 | 111.22 | 115.85 | +4.2% | 1.95 | 1.74 | 0.039 | 0.066 | 18,826 |
| 309,760 | 16 | -2 | 8×1 | 137.03 | 135.04 | -1.5% | 26.81 | 18.75 | 1.686 | 1.339 | 18,898 |
| 309,760 | 16 | 0 | 2×4 | 123.74 | 138.54 | +12.0% | 3.87 | 3.90 | 0.049 | 0.097 | 18,902 |
| 309,760 | 16 | 0 | 8×1 | 125.27 | 124.00 | -1.0% | 19.50 | 16.30 | 0.606 | 1.177 | 18,942 |

The native CPU library was unchanged. Its nine control timings varied
from −17.5% to +79.2% between sweeps, with a median change of +34.9%.
At 64,000 beads without drift, the native median increased from 19.25
to 27.13 ms for 16 steps, yet decreased from 29.87 to 25.45 ms for
the 128-step windows. The corresponding 8×1 CpuVector shifts went
from 22.90 to 30.37 ms and from 58.79 to 31.28 ms. The direction
depends on the batch and window. Prefer the alternating on/off
measurements above for assessing this scheduling change.

The six short Scalar cases per layout were also sensitive to the
batch. Their median step-time changes were +51.3%, +50.9%, +38.5% and
+84.6% for 1×8, 2×4, 4×2 and 8×1 respectively. The 1×8 case has no
inter-rank transfer to overlap. We have no paired Scalar timings.

The sweeps and paired trials preceded the decision to keep overlap
disabled by default. The pair scheduler was unchanged. We rechecked
the final default and explicit opt-in on the 64,000-bead drift case
and ran both settings through the expanded suite.

## Correctness

All 42 targeted CTest cases passed, as did the separate eight-rank
synthetic test. The 2,016 static iSoLF cases and 32 short trajectories
matched PR11's topology, pair and migration counters. Maximum trajectory
force-component errors against Reference were below 5.0e-14 kJ/(mol nm)
for Scalar and 1.45e-4 for CpuVector. The 62-particle test compares
immediate and deferred waits in two Contexts with a changing global
parameter, masked terms, a crossing, and empty ranks. It also checks
the exact eligible pair multiset against brute force. A separate
ghost-only case confirms that dependent work never starts early.

All 45 multi-rank MPI configurations scheduled independent work. The
15 single-rank configurations scheduled none. Across 702 per-rank
records per sweep, the counts of candidates, evaluated pairs, builds,
repairs, migrated particles, halo messages and MPI calls matched.
The position, force and route payloads also matched. The largest
absolute differences in final potential energy per 640-bead tile were
below 5.01e-11 kJ/mol for Scalar and 1.01e-11 kJ/mol for CpuVector.

## Limits

The Release builds ran on a single eight-core Apple M1 with 8 GiB RAM
and MPICH 4.3.2 without explicit pinning. Launch order, core assignment
and system load can affect both step time and time in MPI. An
independent run can be short when local and remote candidates are
interleaved. The evaluation order can change floating-point roundoff.
These measurements do not determine multi-node scaling.

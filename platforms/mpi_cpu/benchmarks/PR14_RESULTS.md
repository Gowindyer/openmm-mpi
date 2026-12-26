# PR14 · Communication-aware MPI domain selection

## Question and controls

Can avoiding expensive domain changes reduce the time per integration
step? [PR13](PR13_RESULTS.md) showed that reducing peak pair counts can
increase migration and halo costs. This experiment compares the existing
`PairWork` path and the new `CommunicationAware` path in the same build.
The historical PR13 timestamps are excluded from all speedups.

- [Reproduction instructions](README.md#communication-aware-comparison)
  and [decision model](../README.md#communication-aware-cuts).
  Use the same nine controlled iSoLF POPC configurations as PR13,
  including all bonds, angles, tabulated nonbonded interactions and exclusions.
- Single Apple M1, eight cores, 8 GiB, macOS arm64, MPICH 4.3.2,
  Release build, no explicit process binding. Eight compute threads total.
  `CpuVector`, blocking halo refresh, 1 fs Verlet and −2 nm/ps x drift.
- Three warmup steps followed by 64 timed steps for 81,920 beads or
  32 for 327,680. Every eighth step triggers a check. The first check
  falls on timed step five. Timing includes changes and subsequent rebuilds.
- Four matched trials, reversing the order of the two policies in the
  middle two trials. Each launch starts from equal widths. In all,
  72 launches yielded 320 rank records.
- The score is a heuristic. Development runs on these layouts informed
  the penalties and the velocity projection. A pilot using only edge-bin
  occupancy increased Seam repairs from 2 to 29. These pilot runs are
  excluded below. The final sweep uses one parameter set throughout.
  These are in-sample measurements on a single host.

## Timings

Times are in milliseconds per step. Each trial uses its slowest rank.
The two wall columns are medians over trials, and speedup divides the
PairWork median by the CommunicationAware median. MPI time is the mean
per rank over all trials, including waits and collectives. The arrow
runs from PairWork to CommunicationAware. Wins count matched trials
with a lower CommunicationAware step time.

| Layout | Beads | Ranks × threads | PairWork | CommunicationAware | Speedup | MPI ms | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cluster | 81,920 | 2 × 4 | 31.85 | 32.16 | 0.990× | 3.13 → 2.77 | 1/4 |
| Cluster | 81,920 | 4 × 2 | 28.31 | 29.11 | 0.973× | 4.80 → 5.37 | 0/4 |
| Cluster | 81,920 | 8 × 1 | 40.63 | 38.57 | 1.053× | 12.21 → 10.75 | 3/4 |
| Cluster | 327,680 | 4 × 2 | 146.26 | 140.77 | 1.039× | 22.70 → 21.38 | 4/4 |
| Seam | 81,920 | 4 × 2 | 28.34 | 28.37 | 0.999× | 4.74 → 4.56 | 3/4 |
| Mixed | 81,920 | 2 × 4 | 20.90 | 19.74 | 1.059× | 2.48 → 1.98 | 4/4 |
| Mixed | 81,920 | 4 × 2 | 20.65 | 21.76 | 0.949× | 4.03 → 7.80 | 0/4 |
| Mixed | 81,920 | 8 × 1 | 32.40 | 31.99 | 1.013× | 13.36 → 15.68 | 3/4 |
| Even | 81,920 | 4 × 2 | 29.32 | 29.19 | 1.004× | 3.07 → 3.09 | 1/4 |

The policies chose different cuts in only two cases, both Mixed. At four
ranks the new policy kept the initial cuts, eliminated the halo traffic
and took **5.4% longer** per step. Its 21.32–22.10 ms range did not
overlap the baseline's 20.50–20.96 ms. At eight ranks, a 1.3% median
improvement came with overlapping ranges of 31.32–33.49 ms and
32.07–33.00 ms. MPI time increased in both cases. Avoiding a transfer
can leave the less busy ranks waiting for the more heavily loaded ones.

The other seven cases had identical final boundaries, migrations, ghost
counts and vector bytes. This includes the largest case. Differences in
their measured times include sampling overhead and single-host variability.
They cannot establish a speedup from changing the partition. Use PairWork
as the starting point on this host. The new mode is opt-in and the platform
default remains Off. These measurements leave multi-node scaling open.

## Communication and ownership

Mixed starts with equal particle counts but the dense layers have many
more close pairs. The new score rejects the four- and eight-rank moves.
This removes a full search and subsequent repairs while keeping the
peak-to-mean pair count at 1.61. The table shows PairWork → CommunicationAware.
Ghost slots are summed over final rank snapshots, migrants count all
outgoing particles during the window and repair counts are per rank.

| Ranks | Ghost slots | Vector bytes/step | Migrants | Builds | Repairs | Pair max/mean | MPI share |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 9,920 → 9,920 | 229,506 → 229,506 | 15,392 → 15,392 | 1 → 1 | 2 → 2 | 1.03 → 1.03 | 12.0% → 10.0% |
| 4 | 24,848 → 0 | 931,325 → 0 | 42,384 → 0 | 1 → 0 | 13 → 0 | 1.13 → 1.61 | 19.5% → 35.9% |
| 8 | 48,384 → 0 | 1,968,758 → 0 | 63,744 → 0 | 1 → 0 | 31 → 0 | 1.16 → 1.61 | 41.2% → 48.8% |

The four-rank Mixed checks and decisions cost 1.50 → 2.30 ms per rank
over 64 steps. At eight ranks the corresponding values are 2.67 → 9.31 ms.
They include the balance collectives but exclude pair counting in the kernel.
The final Seam cuts preserve two repairs and 956,544 vector bytes per step
under both policies.

The logical input to the balance reduction increases from B to 3B + 1
64-bit words per check (B = 128 × ranks). At four ranks that means
512 → 1,537 bytes per rank per timed step with an interval of eight.
The decision broadcast and number of balance collectives are unchanged.
These input sizes do not measure bytes on the wire. Vector bytes count
coordinates and returned forces summed across ranks, excluding collective
traffic, masks, IDs and migration records.

## Verification

All 45 selected CTest cases passed, plus a separate eight-rank overlap
run. Synthetic cases exercise opposite drift directions, empty ranks,
short and long migration payback intervals, masked excluded candidate
lists, and a cut that avoids eight ghost slots on each rank. Both scalar
and vector paths are covered.

All 36 PairWork launches matched the archived PR13 per-rank cuts,
ownership, pair counts, ghost counts, vector payloads, migration, rebuild
and repair counters. Within each matched case both policies agreed on
the total timed and final pair counts. The largest final per-tile energy
spread was below 1.1 × 10⁻¹¹ kJ/mol.

The benchmark checks initial force components and per-tile energy against
Reference and counts every initial eligible pair. The separate moving
cluster tests compare trajectories with Reference across periodic crossings
and changes to ownership. No throughput threshold is part of the tests.

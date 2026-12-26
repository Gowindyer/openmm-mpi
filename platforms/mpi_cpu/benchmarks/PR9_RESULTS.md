# PR9 · Reusing buffered pairs after migration

At 64,000 beads and eight MPI ranks with uniform drift, ten full neighbor
searches became ten route repairs. The double-precision step fell from
**78.37 to 50.13 ms** and CpuVector fell from **60.89 to 36.03 ms**.
Four ranks were faster than eight on this particular single-host workload.

## Protocol

We reran PR8 (source tree of `33d5d6aac`) and then PR9 on the [PR7 tiled
iSoLF benchmark](README.md). Each sweep used the same order and had 36
MPI configurations and three native CPU controls. MPI used one thread per
rank. Native CPU used eight threads. Both builds used Release on a single
8-core Apple M1 with 8 GiB, macOS arm64 and MPICH 4.3.2. Jobs ran one at
a time without explicit CPU affinity. Mixed core types, background activity
and temperature can affect the medians. Results describe this host only.

Each run starts from the same complete fixed-box POPC system. All times are
milliseconds per 1 fs Verlet step. Take the slowest rank per window, then
the median over three repeats. The short protocol uses three warmup steps
and 16 timed steps. The long protocol uses eight warmup steps and 128
timed steps. Ratios compare the fresh PR8 and PR9 medians at the same
rank count and precision. Historical runs are available in the
[PR7](RESULTS.md) and [PR8](PR8_RESULTS.md) reports.

## Migration workload

Initial x velocity is −2 nm/ps. Each row compares the same 64,000 beads
with the short protocol. The two kernels recorded identical counts.

| Ranks | Scalar PR8 | Scalar PR9 | Gain | CpuVector PR8 | CpuVector PR9 | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 171.87 | 134.69 | 1.28× | 87.66 | 89.29 | 0.98× |
| 2 | 99.71 | 70.70 | 1.41× | 57.59 | 47.40 | 1.21× |
| 4 | 69.25 | 46.73 | 1.48× | 46.27 | 31.23 | 1.48× |
| 8 | 78.37 | 50.13 | 1.56× | 60.89 | 36.03 | 1.69× |

| Ranks | Migrants | PR8 full builds | PR9 full builds | PR9 repairs | PR8 rows searched | PR9 rows searched |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 | 40 | 2 | 0 | 2 | 128,000 | 40 |
| 4 | 160 | 7 | 0 | 7 | 448,000 | 160 |
| 8 | 260 | 10 | 0 | 10 | 640,000 | 280 |

A row is the search for partners of one owned lower-ID particle, including
particles with no partners. PR8 row counts equal full builds times particle
count. PR9 records actual searches. Migration runs at the end of each step
and the list is prepared before the next force evaluation.
At eight ranks the first repair includes 20 arrivals in the last warmup
step. Independent one-step checks counted 20 crossings in step 3 and
none in step 19, explaining the 280 searches for 260 timed migrations.
Retained pairs still require slot remapping. Ranks receiving new anchors
still bin local and ghost particles. Row counts exclude those costs.

At eight ranks, CpuVector spent 4.64% of aggregate rank time on local list
work, down from 23.86%. MPI calls accounted for 34.17%, including time
waiting for peers. The extended halo increased forward and reverse vector
payload from 1,598,160 to 1,759,680 bytes per step. The repair also sent
539,400 bytes per step of original build positions on average. Together
these measured vectors increased by 44%. Counts exclude IDs, migration
records and message overhead. Extra communication could cost more on a
cluster. The three eight-rank CpuVector repeats ranged from 58.94 to
87.82 ms in PR8 and 34.82 to 37.45 ms in PR9.

## Sustained drift

The additional 10,240-bead, four-rank test used −2 nm/ps over 128 timed
steps. It recorded 160 migrations per window on both revisions. PR8
performed ten full searches (102,400 rows). PR9 performed ten repairs
and one full search after accumulated displacement reached the half-skin
threshold (10,400 rows). In PR8, earlier full searches reset the origin
used to measure displacement.

| Kernel | PR8 median (range) | PR9 median (range) | Gain |
| --- | ---: | ---: | ---: |
| Scalar | 10.82 (10.75–11.39) | 8.87 (8.69–9.62) | 1.22× |
| CpuVector | 5.85 (5.80–6.70) | 6.26 (5.97–6.49) | 0.94× |

The small vector case had a 6.9% higher median with overlapping ranges.
Fewer spatial searches do not guarantee lower wall time.

## Zero initial velocity

These short windows had no migration or search in the timed interval.
The Scalar path gains the exclusion cache previously used by CpuVector.
There is no repair work to remove from these CpuVector runs.

| Beads | Ranks | Scalar PR8 | Scalar PR9 | Gain | CpuVector PR8 | CpuVector PR9 | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 1 | 27.19 | 21.63 | 1.26× | 14.69 | 14.95 | 0.98× |
| 10,240 | 2 | 15.45 | 12.84 | 1.20× | 7.98 | 8.45 | 0.95× |
| 10,240 | 4 | 13.13 | 9.49 | 1.38× | 4.94 | 5.32 | 0.93× |
| 10,240 | 8 | 12.27 | 9.46 | 1.30× | 6.82 | 6.65 | 1.03× |
| 64,000 | 1 | 175.03 | 135.95 | 1.29× | 90.15 | 91.29 | 0.99× |
| 64,000 | 2 | 93.43 | 81.37 | 1.15× | 47.95 | 51.42 | 0.93× |
| 64,000 | 4 | 63.57 | 47.90 | 1.33× | 29.94 | 31.82 | 0.94× |
| 64,000 | 8 | 65.58 | 46.24 | 1.42× | 33.48 | 30.72 | 1.09× |
| 309,760 | 1 | 1,093.19 | 648.14 | 1.69× | 431.87 | 434.00 | 1.00× |
| 309,760 | 2 | 585.81 | 348.87 | 1.68× | 233.38 | 242.74 | 0.96× |
| 309,760 | 4 | 395.76 | 237.02 | 1.67× | 148.01 | 153.30 | 0.97× |
| 309,760 | 8 | 336.47 | 187.18 | 1.80× | 127.27 | 132.34 | 0.96× |

In these runs native CPU took 4.67, 25.59 and 125.74 ms in the PR8 sweep
and 4.73, 26.30 and 128.00 ms in PR9, respectively. Native CPU remained
faster than the best MPI configuration at each size. The largest case
showed a 1.80× Scalar gain at eight ranks and a 4.0% higher vector median.

Over 128 steps at 64,000 beads without initial drift, four ranks had no
migration. Scalar changed from 58.35 to 50.19 ms and CpuVector from
25.81 to 32.21 ms. Eight ranks had 20 migrations. A full build became
one repair, with Scalar changing from 66.80 to 50.62 ms and CpuVector
from 48.54 to 36.53 ms. These runs cannot isolate scheduling effects.
We see no consistent vector speedup in the absence of migration.

## Correctness

Each precision passed 252 static iSoLF cases and 12-step trajectories
at one through four ranks. The multi-rank trajectories each kept one
initial build and repaired once. Maximum force-component errors against
Reference were 4.98e-14 kJ/(mol nm) for Scalar and 1.45e-4 kJ/(mol nm)
for CpuVector. Synthetic tests enumerate the exact multiset of eligible
pair IDs, exercise reactivation of masked terms, and verify cumulative
displacement and reverse forces through repeated migrations.

For the 36 matched MPI configurations, the 432 rank records on each
revision agreed on rank-local pair, ownership and migration counts.
The logged final energies per tile matched at the printed precision.
The additional sustained-drift runs also matched on these checks.
Neither comparison establishes long-trajectory equivalence.

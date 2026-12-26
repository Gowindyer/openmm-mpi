# Single-host iSoLF measurements

This is a fixed-slab baseline for [BenchmarkMpiPopc](README.md). The largest
case improved from 1,068.27 ms to 326.26 ms per step with eight ranks.
OpenMM CPU took 114.32 ms with eight threads. On this host, reducing local
nonbonded work is a higher priority than optimizing MPI payload size alone.

## Conditions

Apple M1, 8 physical cores, 8 GiB RAM, macOS arm64, MPICH 4.3.2, Release
build. Ranks and threads used OS scheduling without explicit pinning.
Performance and efficiency cores, thermal state and background activity
can affect these numbers. Each job ran separately. Each repeat started
from the same tiled input with a 1 fs Verlet step, three warmup steps
and 16 measured steps unless indicated. Numbers are medians over three
repeats, taking the slowest rank per window. The MPI profile was enabled
during timing. CPU used its standard pair path and MpiCpu used double
precision. These short runs measure a local workload and do not establish
long-trajectory throughput or multi-node scaling.

The initial 309,760-bead system had 247,808 bonds, 185,856 angles,
433,664 exclusions and 9,484,464 eligible pairs. Across all MPI cases
the maximum initial absolute errors against the saved Reference totals
were 3.97e-9 kJ/mol per tile and 5.32e-11 kJ/(mol nm) per force component.
The corresponding CPU errors were 1.01e-3 and 3.83e-2. Every MPI case
matched the expected initial pair count.

## Strong scaling with zero initial velocity

All times are milliseconds per step. Speedup compares eight MPI ranks
with one MPI rank. The CPU baseline uses the same model and integrator.

| Beads | MPI 1 | MPI 2 | MPI 4 | MPI 8 | Speedup | CPU 1 | CPU 2 | CPU 4 | CPU 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 26.90 | 14.39 | 7.79 | 11.76 | 2.29× | 13.61 | 7.25 | 4.04 | 3.35 |
| 64,000 | 173.71 | 92.34 | 53.37 | 61.64 | 2.82× | 85.91 | 45.71 | 24.73 | 20.16 |
| 309,760 | 1,068.27 | 586.74 | 363.07 | 326.26 | 3.27× | 410.51 | 222.85 | 143.46 | 114.32 |

At 64,000 beads a separate run with eight warmup steps and 128 measured
steps gave **59.58 ms** at four ranks (58.16–61.70) and **64.07 ms** at
eight ranks (63.60–66.80). The ordering held across both window lengths.
At 309,760 beads, doubling from four to eight ranks reduced step time by
10.1%. Eight-rank parallel efficiency was 40.9%.

## Where time went

Percentages use pooled rank time across repeats. Force return is a
subset of MPI time. Payload counts position and force vectors sent by
all ranks per step, in decimal MB. Pair imbalance is maximum divided by
mean rank pair count. No particle migrated during these 16-step windows.

| Beads | Ranks | Nonbonded | MPI calls | Force return | Payload (MB) | Pair imbalance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 4 | 92.59% | 6.11% | 5.46% | 0.283 | 1.041 |
| 10,240 | 8 | 53.80% | 44.91% | 29.83% | 0.664 | 1.055 |
| 64,000 | 4 | 96.39% | 2.46% | 2.29% | 0.829 | 1.011 |
| 64,000 | 8 | 70.38% | 28.29% | 18.32% | 1.604 | 1.062 |
| 309,760 | 4 | 97.13% | 1.64% | 1.54% | 1.825 | 1.005 |
| 309,760 | 8 | 86.85% | 11.79% | 7.61% | 3.529 | 1.033 |

At 64,000 beads, going from four to eight ranks reduced **mean**
nonbonded time by 6.94 ms per rank per step. Time inside the force
return calls rose by 10.38 ms and control collectives by 5.57 ms.
Both increases include waiting. At 309,760 beads and eight ranks, the
mean forward exchange took 0.60 ms per step and the reverse exchange
24.72 ms for the same vector volume. A rank can reach force return
early and wait for another rank to finish its pair loop. These timers
alone cannot assign the difference to bandwidth, scheduling or work skew.

At one rank, the 309,760-bead MPI path was 2.60× slower than CPU and
spent 99.17% of rank time in the nonbonded loop. That loop includes
candidate traversal, parameter lookups, exclusions, distance checks,
Lepton and force accumulation. Separate those costs before choosing
a kernel optimization. The repeated membrane has fairly even pair counts.
Use a heterogeneous fixture to assess a cell reassignment policy.

## Crossing slab boundaries

At 64,000 beads, giving all beads an initial x velocity of −2 nm/ps
triggered the following migrations during each 16-step measurement.
The maximum spread in final potential energy per tile across all short
64,000-bead MPI runs, including zero drift, was below 1e-8 kJ/mol.

| Ranks | ms/step | Migrants | List rebuilds | Local neighbor build | MPI calls |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 177.24 | 0 | 0 | 0.00% | 0.005% |
| 2 | 103.54 | 40 | 2 | 7.96% | 1.21% |
| 4 | 86.65 | 160 | 7 | 21.02% | 3.28% |
| 8 | 90.43 | 260 | 10 | 20.43% | 24.71% |

The four-rank run spent more time rebuilding local pairs than in all
blocking MPI calls combined. The current migration path invalidates
lists collectively. Before adding more ownership changes, measure how
often a move forces distant ranks to rebuild. Any change to list reuse
must preserve coverage across migration and periodic boundaries.

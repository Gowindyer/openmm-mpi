# PR8 · CPU vector expressions on distributed pairs

For 309,760 beads at eight ranks, the median step fell from **336.68 ms**
with Scalar to **129.06 ms** with CpuVector. The [PR7 archive](RESULTS.md)
recorded 326.26 ms. Native OpenMM CPU on eight threads took 100.48 ms
in the new sweep. The fastest MPI configuration still took 28% longer
than native CPU at this size.

## Measurement

The [benchmark](README.md) used the same periodic iSoLF membrane tilings,
1 fs Verlet integrator and force terms as PR7. This was one 8-core Apple M1
with 8 GiB, macOS arm64, Release, MPICH 4.3.2, OS scheduling and no pinning.
MPI used one thread per rank with profiling enabled. Each configuration
ran separately. The two kernels ran consecutively at each rank count,
with CpuVector first at one and four ranks, Scalar first at two and eight.

The table gives **milliseconds per step** for zero initial drift. For each
of three repeats, discard three warmup steps and take the maximum rank time
over 16 steps divided by 16. Report the median of those three values.
The two speedups divide the new Scalar or archived PR7 median by the new
CpuVector median, respectively. The last column repeats the new native
eight-thread result for each size. Single-host runs on heterogeneous cores
are sensitive to scheduling and thermal state. They provide no estimate of
inter-node scaling.

| Beads | Ranks | PR7 | Scalar | CpuVector | vs Scalar | vs PR7 | CPU 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 1 | 26.90 | 26.94 | 13.95 | 1.93× | 1.93× | 3.41 |
| 10,240 | 2 | 14.39 | 14.54 | 7.44 | 1.95× | 1.93× | 3.41 |
| 10,240 | 4 | 7.79 | 7.90 | 4.13 | 1.92× | 1.89× | 3.41 |
| 10,240 | 8 | 11.76 | 12.97 | 7.04 | 1.84× | 1.67× | 3.41 |
| 64,000 | 1 | 173.71 | 172.94 | 90.12 | 1.92× | 1.93× | 20.33 |
| 64,000 | 2 | 92.34 | 92.10 | 46.27 | 1.99× | 2.00× | 20.33 |
| 64,000 | 4 | 53.37 | 54.54 | 25.07 | 2.18× | 2.13× | 20.33 |
| 64,000 | 8 | 61.64 | 62.75 | 28.62 | 2.19× | 2.15× | 20.33 |
| 309,760 | 1 | 1,068.27 | 1,069.65 | 432.84 | 2.47× | 2.47× | 100.48 |
| 309,760 | 2 | 586.74 | 594.30 | 225.20 | 2.64× | 2.61× | 100.48 |
| 309,760 | 4 | 363.07 | 380.96 | 136.88 | 2.78× | 2.65× | 100.48 |
| 309,760 | 8 | 326.26 | 336.68 | 129.06 | 2.61× | 2.53× | 100.48 |

## Where the time went

For the largest case at eight ranks the CpuVector step range was
126.05–130.46 ms. Nonbonded work accounted for 81.5% of aggregate rank
time and MPI calls accounted for 15.0% (Scalar 86.6% and 12.0%).
Both sent 3,529,152 bytes per step in coordinate and force vectors across
all ranks. MPI time includes synchronization and waiting for other ranks.
The higher percentage alone does not imply slower transfers.

At 64,000 beads, the four-rank CpuVector run spent 3.3% of rank time
in MPI calls, rising to 34.5% at eight ranks. The four-rank advantage
in the 16-step window reversed in the longer run below. The ranking is
sensitive to window length on this machine.

| 64,000 beads | Ranks | Scalar ms | CpuVector ms | Speedup | Migrations | List rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 steps, no drift | 4 | 71.59 | 32.28 | 2.22× | 0 | 0 |
| 128 steps, no drift | 8 | 63.05 | 28.97 | 2.18× | 20 | 1 |
| 16 steps, −2 nm/ps | 1 | 179.47 | 90.41 | 1.99× | 0 | 0 |
| 16 steps, −2 nm/ps | 2 | 108.99 | 61.57 | 1.77× | 40 | 2 |
| 16 steps, −2 nm/ps | 4 | 84.85 | 57.65 | 1.47× | 160 | 7 |
| 16 steps, −2 nm/ps | 8 | 89.29 | 79.53 | 1.12× | 260 | 10 |

Long runs used eight warmup steps. Migration counts sum over ranks per
window. Each rebuild invalidates the exclusion cache. In the eight-rank
drift test, CpuVector spent 26.9% of rank time building neighbor lists
and 29.7% inside MPI. Nonbonded time includes the cost of refreshing
exclusions. Frequent migration reduces the benefit of the faster pair
path. Reducing rebuilds while preserving halo coverage and force return
is a separate optimization opportunity.

## Separating exclusion caching from vector evaluation

The main sweep combines two changes. To distinguish them, a second
experiment repeated two zero-drift configurations in three modes.
The middle timing column uses a temporary Scalar build. It refreshes
`updateExclusions(data)` once per neighbor-list generation and skips
cached candidate indices as in `executeBatches()`, keeping Scalar's
double-precision Lepton calls and force accumulation. This diagnostic
build adds no public kernel option. All three runs use the same 3+16
step protocol and three repeats.

| Beads | Ranks | Scalar ms | Scalar with cache ms | CpuVector ms | Cache gain | Additional vector gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64,000 | 4 | 56.13 | 41.99 | 33.52 | 1.34× | 1.25× |
| 309,760 | 8 | 348.51 | 197.29 | 124.01 | 1.77× | 1.59× |

The two Scalar builds matched pair counts exactly. Their final energies
per tile agreed within 1e-8 kJ/mol. On the larger fixture, skipping repeated
hash lookups saved more time than the subsequent change to batched mixed
precision. The additional gain includes packing and scattering pairs.
The smaller CpuVector run varied from 30.85 to 59.14 ms, so the exact
split there is uncertain. Keep these independently timed medians separate
from the main sweep.

## Numerical checks

The MPI neighbor list, ownership and reverse exchanges are unchanged.
Each tiled initial state passed the exact 19,596 × k² eligible-pair count
and a comparison of energy per tile and every force component against
the saved Reference totals. The maximum CpuVector errors were 6.68e-4
kJ/mol per tile and 1.30e-4 kJ/(mol nm) per component. Across all 18
matching MPI configurations, per-rank pair counts, ownership counts,
migrations, rebuilds, MPI call counts and vector payloads matched Scalar
in every repeat. Final energy per tile differed by at most 6.67e-4 kJ/mol.

On the untiled 640-bead fixture each kernel passed 252 static checks
including exact pair multisets. Over 12 Verlet steps with forced boundary
crossings, CpuVector differed from Reference by at most 6.72e-4 kJ/mol
in potential energy, 1.45e-4 kJ/(mol nm) per force component and 3.78e-11 nm
per position component. These checks cover this model and short windows.
Float expression evaluation can change discontinuous functions or table
indices on other inputs. Scalar remains the double-precision default.

# PR10 · MPI ranks and OpenMM worker threads

With eight compute threads, **two MPI ranks and four workers per rank**
were the fastest multi-rank CpuVector layout for both 64,000 and 309,760
beads. At 64,000 beads over 128 steps, 2×4 took 22.45 ms/step without
drift and 25.66 with drift, a 1.26× and 1.36× speedup over 8×1.
The corresponding native CPU times were 25.63 and 25.35 ms/step.
These results suggest starting with 2×4 on this host when exercising
domain decomposition. A single rank was competitive on the largest system.

## Protocol

The [benchmark commands](README.md#fixed-budget-of-eight-compute-threads)
use the same fixed-box iSoLF POPC tilings, exclusions, tabulated pair
expression, harmonic bonds and angles as [PR7](RESULTS.md). Each layout
has eight **compute** threads. A label such as 2×4 means two MPI ranks
with four workers each. At 1×8 there is no inter-rank communication or
particle migration. At 8×1 each MPI thread computes its own pairs directly.
The separate native CPU control uses eight threads and the same system,
velocities and 1 fs Verlet step. Scalar uses double precision. CpuVector
and native CPU use different mixed-precision paths.

This was one 8-core Apple M1 with 8 GiB RAM, macOS arm64, MPICH 4.3.2
and a Release build. Jobs ran sequentially with OS scheduling and no
explicit pinning. The main sweep uses three warmup steps and 16 timed
steps. Each entry is the median of three repeats in **ms/step**, using
the slowest rank per repeat. The longer checks use eight warmup steps
and 128 timed steps, with the layouts in reverse order. A drift of −2
means a uniform initial x velocity of −2 nm/ps. The last column divides
the 8×1 median by the fastest MPI median in that row. Timing includes
MPI profiling on MpiCpu, excludes state gathers and initialization,
and is subject to scheduling and thermal variation.

## CpuVector

| Beads | Steps | Drift | 1×8 | 2×4 | 4×2 | 8×1 | CPU 8 | Best vs 8×1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 16 | 0 | 3.07 | 3.34 | 3.53 | 5.88 | 3.57 | 1.91× |
| 10,240 | 16 | -2 | 3.42 | 3.84 | 4.06 | 17.01 | 3.55 | 4.98× |
| 10,240 | 128 | -2 | 4.09 | 4.28 | 4.24 | 6.79 | 4.56 | 1.66× |
| 64,000 | 16 | 0 | 20.76 | 18.74 | 19.51 | 30.22 | 21.49 | 1.61× |
| 64,000 | 16 | -2 | 20.13 | 19.73 | 22.60 | 33.34 | 20.85 | 1.69× |
| 64,000 | 128 | 0 | 25.52 | 22.45 | 23.09 | 28.20 | 25.63 | 1.26× |
| 64,000 | 128 | -2 | 25.49 | 25.66 | 26.50 | 34.94 | 25.35 | 1.37× |
| 309,760 | 16 | 0 | 102.40 | 104.13 | 110.20 | 122.19 | 111.33 | 1.19× |
| 309,760 | 16 | -2 | 116.83 | 120.67 | 131.76 | 139.74 | 124.66 | 1.20× |

The 10,240-bead drift case was noisy at 8×1, ranging from 7.54 to
24.27 ms/step in the short window. Use the 128-step result for that
comparison. The 4.98× ratio overstates the repeatable benefit.

At 309,760 beads, the short 1×8 and 2×4 timing ranges overlap both
with and without drift. The 2×4 layout was 1.17× faster than 8×1
without drift and 1.16× faster with drift. There is no long-window
measurement for this size.

## Scalar

| Beads | Steps | Drift | 1×8 | 2×4 | 4×2 | 8×1 | CPU 8 | Best vs 8×1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,240 | 16 | 0 | 4.69 | 4.82 | 5.79 | 8.96 | 3.57 | 1.91× |
| 10,240 | 16 | -2 | 4.73 | 5.74 | 5.93 | 9.90 | 3.55 | 2.09× |
| 64,000 | 16 | 0 | 35.58 | 28.96 | 31.46 | 37.73 | 21.49 | 1.30× |
| 64,000 | 16 | -2 | 28.38 | 29.29 | 35.54 | 45.92 | 20.85 | 1.62× |
| 309,760 | 16 | 0 | 165.01 | 164.00 | 165.13 | 182.65 | 111.33 | 1.11× |
| 309,760 | 16 | -2 | 174.89 | 197.82 | 196.79 | 212.82 | 124.66 | 1.22× |

Scalar benefits from sharing one slab across multiple workers, even
though the native CPU control remains faster in every Scalar case.
At 309,760 beads with zero initial velocity, the one-, two- and four-rank
medians are within one percent of each other.

## Communication and memory

For 64,000 beads in the short zero-drift CpuVector test, time in MPI calls
fell from 35.82% at 8×1 to 3.85% at 2×4. With drift the corresponding
fractions were 37.15% and 3.52%. Fractions use aggregate rank seconds
and include waiting. The wall-time benefit cannot be attributed solely
to communication. Layouts change the number of slab crossings and ghost
copies as well as the balance between serial and parallel work.

At 309,760 beads with drift, 2×4 had 88 migrations and two list repairs
per timed window, compared with 572 migrations and ten repairs at 8×1.
Peak allocated private force storage on one rank was 56.72 MiB at 1×8,
15.02 MiB at 2×4 and 4.02 MiB at 4×2. The direct 8×1 path has no private
thread buffers. These figures exclude the System, shared neighbor list,
bonded data, worker stacks and Lepton workspaces.

## Validation and limits

The targeted suite passed 25 tests. Both kernels ran with one and two
compute threads at one through four ranks. The 1,008 static POPC cases
checked exact eligible pair multisets as well as energies and forces.
In the 12-step tests with two workers per rank, maximum force-component
errors against Reference were below 5.00e-14 kJ/(mol nm) for Scalar and
1.45e-4 kJ/(mol nm) for CpuVector. Synthetic cases include simultaneous
Contexts, multiple terms, force masks, changing globals, periodic
migration, empty ranks and singular forces.

All workers contributed pairs in all 60 MPI configurations. Across
layouts, each timed window had the same total evaluated pairs as the
matching 8×1 run. Final potential energies per 640-bead tile differed
by at most 7.51e-10 kJ/mol for Scalar and 1.31e-10 for CpuVector
within each precision mode.

### Checking the default single-thread path

For all 12 short 8×1 cases, the PR9 and PR10 runs agreed on per-rank
ownership, pair counts, migrations, rebuilds, repairs, MPI call counts
and recorded payloads. Separate batches gave a median PR9/PR10 timing
ratio of 1.002, with individual ratios from 0.48 to 1.30. In those
batches PR10 took 7–16% longer on the largest size.

To check for order effects, we rebuilt the PR9 plugin and benchmark
from `9c07cdbb3` using the same compiler flags and OpenMM core.
We ran four pairs of fresh 8×1 jobs per case with three warmup steps
and 16 timed steps each. PR9 ran first in pairs 1 and 4, PR10 in 2
and 3. These medians are separate from the layout tables above.

| Beads | Kernel | Drift | PR9 ms/step | PR10 ms/step | PR10 time change |
| ---: | --- | ---: | ---: | ---: | ---: |
| 309,760 | CpuVector | 0 | 124.58 | 117.20 | −5.93% |
| 309,760 | Scalar | 0 | 182.18 | 180.29 | −1.03% |
| 10,240 | CpuVector | -2 | 7.55 | 7.45 | −1.28% |

All three cases had overlapping ranges, with each version faster in
some trials. The interleaved runs did not reproduce the earlier slowdown.
There is insufficient evidence for a consistent regression or speedup
on that path.

The measurements cover one host and repeated membranes. They cannot
predict multi-node scaling, long-trajectory behavior or performance on
other expressions. Rank ownership still uses fixed slabs. Only local
pair work is dynamically distributed among threads.

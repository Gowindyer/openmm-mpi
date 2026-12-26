# Dynamic MPI domains on nonuniform iSoLF POPC systems

Redistributing work helped most when several ranks started empty. With
81,920 beads concentrated in half the box, four ranks with two threads
each took 41.14 ms/step with fixed domains and 26.76 ms/step with
interaction weights. The largest relative speedup (1.59×) occurred at
eight ranks, where absolute time was still higher than at four.

## Method

[CGDYN, Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11032353/#Fig1)
describes recursive spatial partitioning by particle count. These runs
use contiguous one-dimensional slabs. `Particles` applies the particle-count
idea to x bins. `PairWork` is an OpenMM extension that adds the interactions
actually evaluated at each particle anchor to the particle weight.
It measures counts, with equal weight for a pair, bond or angle. See
[the algorithm and safeguards](../README.md#dynamic-mpi-domains).

- Apple M1, 8 cores, 8 GiB, macOS arm64, MPICH 4.3.2, Release build.
  One host, no explicit CPU affinity. Eight compute threads in every case.
- [Reproduction commands and layouts](README.md#dynamic-domains).
  All eight layers retain the iSoLF bonds, angles, exclusions and tabulated
  nonbonded term. The concentrated and dilute regions are synthetic spatial
  load tests. They make no claim about the stability of a membrane phase.
- `CpuVector`, blocking halo refresh, 1 fs Verlet, initial x velocity
  −2 nm/ps. `Off` runs the fixed partition in this implementation.
  Use the same layout, precision and rank count for each comparison.
- Three warmup steps, then 64 timed steps for 81,920 beads and 32 for
  327,680. The interval is eight steps, so the first check occurs on
  timed step five. Time includes sampling, migrating and rebuilding.
  Each launch resets to equal widths. Three trials rotate the three
  policies through each launch position, for 81 sequential launches.
- Step times are medians of the slowest rank in each trial. Speedup is
  the ratio of the fixed and PairWork medians. The last two columns
  compare Off → PairWork. Pair imbalance is the maximum divided by the
  mean at the final energy query outside the timer. MPI time is the
  arithmetic mean per rank per step over all trials, including waits
  and collectives. It is sensitive to imbalance and process scheduling.

## Measurements

| Layout | Beads | Ranks × threads | Off ms | Particles ms | PairWork ms | Speedup | Pair max/mean | MPI ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cluster | 81,920 | 2 × 4 | 40.85 | 30.94 | 30.77 | 1.33× | 2.00 → 1.00 | 20.08 → 2.81 |
| Cluster | 81,920 | 4 × 2 | 41.14 | 28.38 | 26.76 | 1.54× | 2.00 → 1.00 | 21.40 → 4.48 |
| Cluster | 81,920 | 8 × 1 | 61.47 | 38.61 | 38.67 | 1.59× | 2.00 → 1.00 | 35.79 → 11.15 |
| Cluster | 327,680 | 4 × 2 | 200.73 | 143.07 | 149.60 | 1.34× | 2.00 → 1.00 | 101.91 → 22.80 |
| Seam | 81,920 | 4 × 2 | 39.46 | 28.97 | 29.12 | 1.36× | 2.00 → 1.00 | 19.42 → 4.78 |
| Mixed | 81,920 | 2 × 4 | 20.30 | 20.92 | 19.52 | 1.04× | 1.61 → 1.03 | 6.29 → 1.86 |
| Mixed | 81,920 | 4 × 2 | 20.69 | 22.63 | 20.74 | 1.00× | 1.61 → 1.13 | 7.94 → 4.20 |
| Mixed | 81,920 | 8 × 1 | 31.29 | 31.17 | 31.73 | 0.99× | 1.61 → 1.16 | 14.90 → 13.82 |
| Even | 81,920 | 4 × 2 | 30.48 | 30.21 | 30.07 | 1.01× | 1.00 → 1.00 | 2.88 → 2.82 |

### When repartitioning helps

In Cluster, half the ranks initially had no beads. Both policies made
one change and found identical cuts. The resulting halos fit between
layers and carry no particle vectors. For four ranks with 81,920 beads,
the fixed range was 39.60–41.92 ms/step and PairWork took 26.64–27.92.
The eight checks cost 0.87 ms per rank in total for the histogram and
decision. The change moved 61,440 beads and took 3.37 ms per rank for
migration. One full neighbor rebuild followed. The decision and migration
timers are subsets of the measured wall time.

With 327,680 beads the change moved 245,760 beads. PairWork took
144.21–151.17 ms/step against 189.85–206.13 for Off. Particles was
fastest by median here. The two dynamic policies have overlapping ranges
and identical cuts, so these trials provide no evidence of a systematic
advantage for interaction weighting in this layout.

In Seam the periodic boundary splits a bilayer. Coordinate and reverse
force payloads grew from 493,944 to 956,544 bytes/step across ranks.
Both mean MPI time and total step time fell despite the extra traffic. In Even,
both policies checked eight times and kept all cuts. The measured
30.07 and 30.48 ms/step lie inside overlapping trial ranges.

### When pair counts hide other costs

Mixed gives each initial slab the same number of particles. At four
ranks, each owns 20,480 beads, yet fixed domains finish with 627,072
pairs on each dense rank and 153,408 on each dilute rank. Particles
leaves the cuts unchanged. PairWork reduces the peak-to-mean pair count
to 1.13. The first predicted **weighted** imbalance drops from 1.54 to
1.07. This metric also includes particles, bonds and angles.

The new boundaries cut through populated regions. With four ranks,
the extra traffic averages 931,325 vector bytes/step and migration
triggers 13 neighbor repairs after the full rebuild. The wall-time
ranges overlap (20.61–23.01 ms fixed and 20.48–22.86 ms PairWork).
At eight ranks there are 31 repairs and PairWork takes 30.46–38.02 ms
against 30.92–31.29 ms fixed. These runs show why the default stays
`Off`. A future cut criterion could account for the density near a
boundary and the predicted lifetime of the new partition. These short
single-host runs do not establish multi-node scaling.

## Correctness

- All 44 selected CTest cases passed, plus an eight-rank overlap run.
  Tests cover single and multiple workers, both expression kernels,
  three-rank cuts, rejected properties, a moving cluster compared with
  Reference, exact pair coverage, bonded ownership, force masks, repeated
  migrations, unsplittable work and interval resets.
- With equal particle counts and 495 eligible pairs initially on one
  rank, the four-rank peak weight divided by the mean went from 3.384
  to 1.079. With eight ranks it went from 5.614 to 1.065. These checks
  reconstruct the actual work after repartitioning.
- Across 360 rank records, the largest initial energy error was below
  0.000668 kJ/mol per tile and the largest initial force component error
  was below 0.000130 kJ/(mol nm). Within each of the nine matched cases
  the total pair evaluations during timing and at the final query agreed
  across modes and trials. The largest spread in final potential energy
  was below 2.1 × 10⁻¹¹ kJ/mol per tile.
- Timing used the development build. The final test run also covers a
  storage guard that releases oversized work buffers on a later sample.

"""Summarize rank CSVs from BenchmarkMpiPopc using only the standard library."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CONFIG = ("platform", "kernel", "tiles", "particles", "ranks", "threads", "drift", "warmup", "steps")
LOCAL = ("nonbonded", "bonded", "neighbors", "routes", "ghost", "reverse", "integrate", "migrate")
MPI = ("mpiControl", "mpiRoutes", "mpiGhost", "mpiReverse", "mpiMigrate")


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered)-1)*fraction
    lower = int(index)
    return ordered[lower]+(index-lower)*(ordered[math.ceil(index)]-ordered[lower])


def read(paths):
    runs = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        with path.open(newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV row in {path}")
                # Original PR7 logs predate the kernel selector.
                row.setdefault("kernel", "CPU" if row["platform"] == "CPU" else "Scalar")
                if row["kernel"] not in (("CPU",) if row["platform"] == "CPU" else ("Scalar", "CpuVector")):
                    raise ValueError(f"Invalid kernel in {path}")
                key = tuple(row[field] for field in CONFIG)
                repeat, rank = int(row["repeat"]), int(row["rank"])
                if row["platform"] not in ("CPU", "MpiCpu") or int(row["steps"]) < 1 or repeat < 0:
                    raise ValueError(f"Invalid benchmark configuration in {path}")
                ranks = runs[key][repeat]
                if rank in ranks:
                    raise ValueError(f"Duplicate rank {rank} in {key}, repeat {repeat}")
                values = {k: float(v) for k, v in row.items() if k not in ("platform", "kernel")}
                if not all(map(math.isfinite, values.values())) or values["wall_s"] <= 0:
                    raise ValueError(f"Invalid measurement in {path}")
                values["mpi_s"] = sum(values[k+"_s"] for k in MPI)
                values["other_s"] = values["wall_s"]-values["mpi_s"]-sum(values[k+"_s"] for k in LOCAL)
                if values["other_s"] < -1e-7:
                    raise ValueError(f"Overlapping phase times in {path}")
                ranks[rank] = values
            if not reader.line_num or reader.line_num == 1:
                raise ValueError(f"Empty input {path}")
    return runs


def summarize(key, repeats, phases):
    config = dict(zip(CONFIG, key))
    ranks, steps = int(config["ranks"]), int(config["steps"])
    mpi = config["platform"] == "MpiCpu"
    if set(repeats) != set(range(len(repeats))):
        raise ValueError(f"Missing repeat in {key}")
    walls, windows = [], []
    for repeat, records in sorted(repeats.items()):
        if set(records) != set(range(ranks)):
            raise ValueError(f"Missing ranks in {key}, repeat {repeat}")
        rows = list(records.values())
        if sum(row["owned"] for row in rows) != int(config["particles"]):
            raise ValueError(f"Invalid ownership in {key}")
        if sum(row["ghostBytes"]-row["reverseBytes"] for row in rows) != 0:
            raise ValueError(f"Forward/reverse payload mismatch in {key}")
        if mpi and (any(row["calls"] <= 0 for row in rows) or sum(row["pairs"] for row in rows) <= 0):
            raise ValueError(f"Missing MPI counters in {key}")
        windows.append(rows)
        walls.append(max(row["wall_s"] for row in rows)*1000/steps)
        if mpi:
            for field in ("wall", *LOCAL, *MPI, "mpi", "other"):
                times = [row[field+"_s"]*1000/steps for row in rows]
                phases.append(dict(**config, repeat=repeat, phase=field, mean_ms=mean(times),
                                   p50_ms=median(times), p95_ms=percentile(times, 0.95), max_ms=max(times)))
    all_rows = [row for rows in windows for row in rows]
    result = dict(**config, repeats=len(windows), ms_step=median(walls), min_ms=min(walls), max_ms=max(walls),
                  max_energy_error_per_tile=max(row["initialEnergyErrorPerTile"] for row in all_rows),
                  max_force_error=max(row["initialForceError"] for row in all_rows))

    def total(field):
        return sum(row[field] for row in all_rows)

    def imbalance(field):
        averages = [mean(row[field] for row in rows) for rows in windows]
        if min(averages) <= 0:
            return None
        return median(max(row[field] for row in rows)/average for rows, average in zip(windows, averages))

    if mpi:
        for field in (*LOCAL, *MPI, "mpi", "other"):
            result[field+"_pct"] = 100*total(field+"_s")/total("wall_s")
        result.update(pairs_per_step=total("pairs")/steps/len(windows), pair_max_mean=imbalance("pairs"),
                      nonbonded_max_mean=imbalance("nonbonded_s"), owned_max_mean=imbalance("owned"),
                      ghost_owned=total("ghosts")/total("owned"),
                      vector_bytes_step=(total("ghostBytes")+total("reverseBytes"))/steps/len(windows),
                      migrations_per_window=total("migrants")/len(windows), builds_per_window=total("builds")/len(all_rows),
                      bond_builds_per_window=total("bondBuilds")/len(all_rows), calls_per_step=total("calls")/steps/len(all_rows))
    return result


def write(path, rows):
    with path.open("w", newline="") as output:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    phases = []
    runs = read(args.inputs)
    summaries = [summarize(k, v, phases) for k, v in runs.items()]
    baselines, scalar = {}, {}
    for row in summaries:
        workload = row["tiles"], row["drift"], row["warmup"], row["steps"]
        if row["ranks"] == row["threads"] == "1":
            baselines[row["kernel"], workload] = row["ms_step"]
        if row["kernel"] == "Scalar":
            scalar[row["ranks"], workload] = row["ms_step"]
    for row in summaries:
        workload = row["tiles"], row["drift"], row["warmup"], row["steps"]
        baseline = baselines.get((row["kernel"], workload))
        if baseline:
            row["speedup"] = baseline/row["ms_step"]
            row["efficiency"] = row["speedup"]/(int(row["ranks"])*int(row["threads"]))
        if row["kernel"] == "CpuVector" and (row["ranks"], workload) in scalar:
            row["vs_scalar"] = scalar[row["ranks"], workload]/row["ms_step"]
    args.output.mkdir(parents=True, exist_ok=True)
    summaries.sort(key=lambda r: (int(r["particles"]), float(r["drift"]), int(r["steps"]),
                                  r["platform"], int(r["ranks"]), int(r["threads"]), r["kernel"]))
    write(args.output/"summary.csv", summaries)
    if phases:
        write(args.output/"phases.csv", phases)


if __name__ == "__main__":
    main()

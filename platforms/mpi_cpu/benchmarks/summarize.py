"""Summarize rank CSVs from BenchmarkMpiPopc using only the standard library."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


CONFIG = ("platform", "kernel", "tiles", "particles", "ranks", "threads", "drift", "warmup", "steps",
          "layout", "loadBalance", "balanceInterval")
LOCAL = ("nonbonded", "bonded", "neighbors", "routes", "ghost", "reverse", "integrate", "migrate")
MPI = ("mpiControl", "mpiRoutes", "mpiGhost", "mpiReverse", "mpiMigrate")


def percentile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered)-1)*fraction
    lower = int(index)
    return ordered[lower]+(index-lower)*(ordered[math.ceil(index)]-ordered[lower])


def defaults(row):
    # Read rank logs and summaries from before the kernel and partition selectors.
    row.setdefault("kernel", "CPU" if row["platform"] == "CPU" else "Scalar")
    row.setdefault("layout", "Sheet")
    row.setdefault("loadBalance", "Off")
    row.setdefault("balanceInterval", "100")


def read(paths):
    runs = defaultdict(lambda: defaultdict(dict))
    overlap_modes = set()
    for path in paths:
        with path.open(newline="") as source:
            reader = csv.DictReader(source)
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"Malformed CSV row in {path}")
                defaults(row)
                if (row["layout"] not in ("Sheet", "Cluster", "Even", "Seam", "Mixed")
                        or row["loadBalance"] not in ("Off", "Particles", "PairWork", "CommunicationAware")
                        or int(row["balanceInterval"]) < 1
                        or (row["loadBalance"] != "Off" and
                            (row["platform"] != "MpiCpu" or "balanceChecks" not in row))):
                    raise ValueError(f"Invalid partition settings in {path}")
                if row["platform"] == "MpiCpu":
                    overlap_modes.add(row.get("overlapHalo", "0"))
                    if len(overlap_modes) != 1 or not overlap_modes <= {"0", "1"}:
                        raise ValueError("Summarize each OverlapHalo setting in its own directory")
                if row["kernel"] not in (("CPU",) if row["platform"] == "CPU" else ("Scalar", "CpuVector")):
                    raise ValueError(f"Invalid kernel in {path}")
                key = tuple(row[field] for field in CONFIG)
                repeat, rank = int(row["repeat"]), int(row["rank"])
                if (row["platform"] not in ("CPU", "MpiCpu") or int(row["steps"]) < 1 or repeat < 0
                        or int(row["threads"]) < 1 or int(row["ranks"]) < 1):
                    raise ValueError(f"Invalid benchmark configuration in {path}")
                ranks = runs[key][repeat]
                if rank in ranks:
                    raise ValueError(f"Duplicate rank {rank} in {key}, repeat {repeat}")
                values = {k: float(v) for k, v in row.items() if k not in ("platform", "kernel", "layout", "loadBalance")}
                # PR7 and PR8 searched all owned rows on a rebuild. Ownership
                # can change within a window, so infer that total globally.
                values.setdefault("repairs", 0)
                values.setdefault("referenceBytes", 0)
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
        rows = [records[r] for r in range(ranks)]
        if mpi and "balanceChecks" in rows[0]:
            warmup, interval = int(config["warmup"]), int(config["balanceInterval"])
            checks = (steps+warmup)//interval-warmup//interval
            if ranks == 1 or config["loadBalance"] == "Off":
                checks = 0
            if "balanceInputBytes" in rows[0]:
                bins = 128*ranks
                elements = 3*bins+1 if config["loadBalance"] == "CommunicationAware" else bins
                if any(r["balanceInputBytes"] != checks*8*elements for r in rows):
                    raise ValueError(f"Invalid histogram payload in {key}")
            if (any(r["balanceChecks"] != checks or not 0 <= r["rebalances"] <= checks
                    or r["cutLeft"] >= r["cutRight"] or not 0 <= r["balanceMigrants"] <= r["migrants"]
                    or min(r["balance_s"], r["balanceMigration_s"], r["finalPairs"]) < 0 for r in rows)
                    or len({r["rebalances"] for r in rows}) != 1
                    or rows[0]["cutLeft"] != 0 or rows[-1]["cutRight"] != 1
                    or any(a["cutRight"] != b["cutLeft"] for a, b in zip(rows, rows[1:]))):
                raise ValueError(f"Inconsistent balance measurements in {key}")
        if sum(row["owned"] for row in rows) != int(config["particles"]):
            raise ValueError(f"Invalid ownership in {key}")
        if sum(row["ghostBytes"]-row["reverseBytes"]-row.get("snapshotExtraBytes", 0) for row in rows) != 0:
            raise ValueError(f"Forward/reverse payload mismatch in {key}")
        if mpi and "activeGhosts" in rows[0]:
            if any(not 0 <= r["activeGhosts"] <= r["ghosts"] or not 0 <= r["haloPeers"] < ranks for r in rows):
                raise ValueError(f"Invalid active halo size in {key}")
            if any(r["referenceBytes"] != 0 for r in rows):
                raise ValueError(f"Repair sent frozen positions in {key}")
        if mpi and "overlapHalo" in rows[0]:
            for row in rows:
                if not (0 <= row["overlapSteps"] <= row["haloRefreshes"] <= steps
                        and 0 <= row["earlyPairs"] <= min(row["earlyCandidates"], row["pairs"])
                        and 0 <= row["haloWait_s"] <= row["mpiGhost_s"]+1e-7
                        and bool(row["earlyCandidates"]) == bool(row["overlapSteps"])
                        and (row["overlapHalo"] or not row["overlapSteps"])):
                    raise ValueError(f"Inconsistent overlap measurements in {key}")
        if mpi and (any(row["calls"] <= 0 for row in rows) or sum(row["pairs"] for row in rows) <= 0):
            raise ValueError(f"Missing MPI counters in {key}")
        if mpi and any(len({row[field] for row in rows}) != 1 for field in ("builds", "repairs")):
            raise ValueError(f"Inconsistent list decisions in {key}")
        if mpi and "minWorkerPairs" in rows[0]:
            threads = int(config["threads"])
            for row in rows:
                if not 0 <= row["minWorkerPairs"]*threads <= row["pairs"] <= row["maxWorkerPairs"]*threads:
                    raise ValueError(f"Inconsistent worker counts in {key}")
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
        result["mpi_ghost_mean_ms"] = 1000*total("mpiGhost_s")/len(all_rows)/steps
        if "balanceChecks" in all_rows[0]:
            if "balanceInputBytes" in all_rows[0]:
                result["balance_input_bytes_rank_step"] = total("balanceInputBytes")/len(all_rows)/steps
            result.update(balance_checks=total("balanceChecks")/len(all_rows),
                          rebalances=total("rebalances")/len(all_rows),
                          balance_migrants=total("balanceMigrants")/len(windows),
                          balance_ms_rank=1000*total("balance_s")/len(all_rows),
                          balance_migration_ms_rank=1000*total("balanceMigration_s")/len(all_rows),
                          first_imbalance=median(rows[0]["firstImbalance"] for rows in windows),
                          first_prediction=median(rows[0]["firstPrediction"] for rows in windows),
                          final_pair_max_mean=imbalance("finalPairs"))
        if "overlapHalo" in all_rows[0]:
            result.update(overlap_halo=int(all_rows[0]["overlapHalo"]),
                          halo_refreshes_per_rank=total("haloRefreshes")/len(all_rows),
                          overlap_steps_per_rank=total("overlapSteps")/len(all_rows),
                          early_candidates_step=total("earlyCandidates")/steps/len(windows),
                          early_pairs_step=total("earlyPairs")/steps/len(windows),
                          halo_wait_mean_ms=1000*total("haloWait_s")/len(all_rows)/steps)
        if "activeGhosts" in all_rows[0]:
            result.update(active_ghost_owned=total("activeGhosts")/total("owned"),
                          max_halo_peers=max(row["haloPeers"] for row in all_rows),
                          halo_id_bytes_step=total("haloIdBytes")/steps/len(windows),
                          halo_mask_bytes_step=total("haloMaskBytes")/steps/len(windows),
                          snapshot_extra_bytes_step=total("snapshotExtraBytes")/steps/len(windows),
                          halo_messages_step=total("haloMessages")/steps/len(windows),
                          migration_windows=total("migrationWindows")/len(all_rows))
        if "peakWorkerForceBytes" in all_rows[0]:
            result["peak_worker_force_bytes_rank"] = max(row["peakWorkerForceBytes"] for row in all_rows)
            result["min_worker_pairs"] = min(row["minWorkerPairs"] for row in all_rows)
            result["max_worker_pairs"] = max(row["maxWorkerPairs"] for row in all_rows)
        for field in (*LOCAL, *MPI, "mpi", "other"):
            result[field+"_pct"] = 100*total(field+"_s")/total("wall_s")
        builds = total("builds")/len(all_rows)
        searched = total("searchedRows")/len(windows) if "searchedRows" in all_rows[0] else builds*int(config["particles"])
        result.update(mpi_mean_ms=1000*total("mpi_s")/len(all_rows)/steps,
                      pairs_per_step=total("pairs")/steps/len(windows), pair_max_mean=imbalance("pairs"),
                      nonbonded_max_mean=imbalance("nonbonded_s"), owned_max_mean=imbalance("owned"),
                      ghost_owned=total("ghosts")/total("owned"),
                      vector_bytes_step=(total("ghostBytes")+total("reverseBytes"))/steps/len(windows),
                      migrations_per_window=total("migrants")/len(windows), builds_per_window=builds,
                      repairs_per_window=total("repairs")/len(all_rows), searched_rows_per_window=searched,
                      reference_bytes_step=total("referenceBytes")/steps/len(windows),
                      bond_builds_per_window=total("bondBuilds")/len(all_rows), calls_per_step=total("calls")/steps/len(all_rows))
    return result


def write(path, rows):
    with path.open("w", newline="") as output:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare(summaries, baseline):
    """Match complete configurations so changing rank count or precision cannot inflate gains."""
    previous = {}
    with baseline.open(newline="") as source:
        for row in csv.DictReader(source):
            defaults(row)
            key = tuple(row[field] for field in CONFIG)
            wall = float(row["ms_step"])
            if key in previous or not math.isfinite(wall) or wall <= 0:
                raise ValueError(f"Duplicate or invalid baseline for {key}")
            previous[key] = row
    for row in summaries:
        key = tuple(row[field] for field in CONFIG)
        if key not in previous:
            raise ValueError(f"No matching baseline for {key}")
        old = previous[key]
        row["baseline_ms_step"] = float(old["ms_step"])
        row["vs_baseline"] = row["baseline_ms_step"]/row["ms_step"]
        if row["platform"] == "MpiCpu":
            for field in ("mpi_pct", "mpi_mean_ms", "mpi_ghost_mean_ms", "halo_wait_mean_ms",
                          "vector_bytes_step", "reference_bytes_step"):
                if old.get(field):
                    row["baseline_"+field] = float(old[field])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path, help="Earlier summary.csv with matching configurations")
    args = parser.parse_args()
    phases = []
    runs = read(args.inputs)
    summaries = [summarize(k, v, phases) for k, v in runs.items()]
    if args.baseline:
        compare(summaries, args.baseline)
    def workload_key(row):
        return tuple(row[field] for field in ("tiles", "particles", "drift", "warmup", "steps",
                                               "layout", "loadBalance", "balanceInterval"))

    def fixed_key(row):
        return tuple(row[field] for field in CONFIG if field != "loadBalance")

    baselines, scalar, pure_mpi, native, fixed, pair_work = {}, {}, {}, {}, {}, {}
    for row in summaries:
        workload = workload_key(row)
        if row["loadBalance"] == "Off":
            fixed[fixed_key(row)] = row["ms_step"]
        if row["loadBalance"] == "PairWork":
            pair_work[fixed_key(row)] = row["ms_step"]
        row["total_threads"] = int(row["ranks"])*int(row["threads"])
        if row["ranks"] == row["threads"] == "1":
            baselines[row["kernel"], workload] = row["ms_step"]
        if row["kernel"] == "Scalar":
            scalar[row["ranks"], row["threads"], workload] = row["ms_step"]
        if row["platform"] == "MpiCpu" and row["threads"] == "1":
            pure_mpi[row["kernel"], row["total_threads"], workload] = row["ms_step"]
        if row["platform"] == "CPU":
            native[row["total_threads"], workload] = row["ms_step"]
    for row in summaries:
        workload = workload_key(row)
        if row["loadBalance"] != "Off" and fixed_key(row) in fixed:
            row["vs_fixed"] = fixed[fixed_key(row)]/row["ms_step"]
        if row["loadBalance"] == "CommunicationAware" and fixed_key(row) in pair_work:
            row["vs_pair_work"] = pair_work[fixed_key(row)]/row["ms_step"]
        baseline = baselines.get((row["kernel"], workload))
        if baseline:
            row["speedup"] = baseline/row["ms_step"]
            row["efficiency"] = row["speedup"]/(int(row["ranks"])*int(row["threads"]))
        matched = row["ranks"], row["threads"], workload
        if row["kernel"] == "CpuVector" and matched in scalar:
            row["vs_scalar"] = scalar[matched]/row["ms_step"]
        if row["platform"] == "MpiCpu":
            mpi = pure_mpi.get((row["kernel"], row["total_threads"], workload))
            cpu = native.get((row["total_threads"], workload))
            if mpi:
                row["vs_pure_mpi"] = mpi/row["ms_step"]
            if cpu:
                row["vs_native_cpu"] = cpu/row["ms_step"]
    args.output.mkdir(parents=True, exist_ok=True)
    summaries.sort(key=lambda r: (int(r["particles"]), float(r["drift"]), int(r["steps"]),
                                  r["layout"], r["platform"], int(r["ranks"]), int(r["threads"]), r["kernel"],
                                  r["loadBalance"], int(r["balanceInterval"])))
    write(args.output/"summary.csv", summaries)
    if phases:
        write(args.output/"phases.csv", phases)


if __name__ == "__main__":
    main()

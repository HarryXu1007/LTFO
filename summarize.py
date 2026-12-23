"""Aggregate paired fixed-budget runs. Do not mix main and shared-pool timings."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from run import CFG, ROOT, DATASETS, SUITES


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    if rows:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{path} ({len(rows)} rows)")


def pairs_for(suite, folder, ds, group, repeat):
    results = read(folder / "results.csv")
    cal, = read(folder / "calibration.csv")
    blocks = read(folder / "blockers.csv")
    seeds = set((ROOT / f"inputs/seeds/{ds}_{group}.txt").read_text().split())
    if set(cal["seeds"].split()) != seeds or len(seeds) != 10:
        raise ValueError(f"Wrong seed set in {folder}")
    if len(results) != len(blocks) or len({row["evaluation_rng"] for row in results}) != 1:
        raise ValueError(f"Invalid paired results in {folder}")
    for row in results + blocks:
        if int(row["seed_set"]) != group or int(row["repeat"]) != repeat:
            raise ValueError(f"Wrong run key in {folder}")
    for b in blocks:
        ids = b["blockers"].split()
        if len(ids) != CFG["settings"]["budget"] or len(set(ids)) != len(ids) or seeds.intersection(ids):
            raise ValueError(f"Invalid blocker IDs in {folder}")

    def get(method, sampler="cdf"):
        row, = [r for r in results
                if r["method"] == method and r.get("sampler", "cdf") == sampler]
        return row

    def pair(a, b):
        ta, tb = float(a["training_ms"]), float(b["training_ms"])
        da, db = float(a["eid"]), float(b["eid"])
        p = float(cal["pilot_ms"])
        if min(ta, tb, da, db) <= 0:
            raise ValueError(f"Timing or EID ratio undefined in {folder}")
        return dict(dataset=ds, group=group, repeat=repeat, suite=suite,
                    baseline=a["method"], method=b["method"], baseline_eid=da, eid=db,
                    baseline_s=ta/1000, time_s=tb/1000, pilot_s=p/1000,
                    attempt_ratio=int(a["training_paths"])/int(b["training_paths"]),
                    speedup=ta/tb, speedup_with_pilot=(ta+p)/(tb+p),
                    kappa=1-db/da, retention=db/da,
                    base_selection_ms=a.get("selection_ms", ""),
                    selection_ms=b.get("selection_ms", ""),
                    ltfo_owned_fraction="", fewer_duplicates="", more_paths="",
                    owned_exceeds_raw_coverage="")

    if suite == "main":
        sampler = "linear" if ds in CFG["linear_greedy_pair"] else "cdf"
        f, l = get("FGrd", sampler), get("LTFO")
        yield pair(get("NGrd", sampler), f)
        yield pair(get("NGrd"), l)
        yield pair(f, l)
    else:
        a = get("RawScore" if suite == "ablation" else "FGrd")
        b = get("LTFO")
        for key in ("training_paths", "valid_training_paths", "sampling_ms", "index_ms"):
            if a[key] != b[key]:
                raise ValueError(f"Pool mismatch in {folder}")
        result = pair(a, b)
        if suite == "ablation":
            diag, = read(folder / "diagnostics.csv")
            owned = sum(int(row["ltfo_owned_path_count"]) for row in read(folder / "selected_scores.csv")
                        if row["method"] == "LTFO")
            covered = int(b["covered_training_paths"])
            raw = int(a["covered_training_paths"])
            if not 0 <= owned <= covered:
                raise ValueError("Invalid ownership bound")
            result.update(ltfo_owned_fraction=owned/covered,
                          fewer_duplicates=int(diag["ltfo_duplicate_credits"]) < int(diag["raw_duplicate_credits"]),
                          more_paths=covered > raw, owned_exceeds_raw_coverage=owned > raw)
        yield result


def summarize(base):
    rows = []
    groups = defaultdict(list)
    expected = CFG["groups"] * CFG["settings"]["repeats"]
    for ds in DATASETS:
        for g in range(1, CFG["groups"] + 1):
            for r in range(1, CFG["settings"]["repeats"] + 1):
                for suite in SUITES:
                    folder = base / ds / f"g{g}" / f"r{r}" / suite
                    if (folder / "COMPLETE").is_file():
                        for row in pairs_for(suite, folder, ds, g, r):
                            groups[ds, suite, row["baseline"], row["method"]].append(row)
                            rows.append(row)
    if not rows:
        raise SystemExit(f"No complete runs under {base}")
    main, shared, ablation = [], [], []
    for (ds, suite, ref, name), sample in groups.items():
        label = dict(dataset=ds, pairs=len(sample), complete=len(sample) == expected)
        if len(sample) < expected:
            print(f"Partial: {ds} {suite} {ref}/{name}, {len(sample)}/{expected} pairs")
        def col(k):
            return [s[k] for s in sample]
        times = col("time_s")
        base_times = col("baseline_s")
        if suite == "main":
            # First group of each local network lacked a matched calibration timer.
            include = [s["speedup_with_pilot"] for s in sample
                       if ds not in ("EEC", "FB", "EE") or s["group"] != 1]
            holdout = [s["speedup"] for s in sample if s["group"] != 1]
            loss = [100*x for x in col("kappa")]
            main.append(dict(**label, baseline=ref, method=name,
                mean_baseline_s=mean(base_times), mean_method_s=mean(times),
                median_speedup=median(col("speedup")), median_attempt_ratio=median(col("attempt_ratio")),
                min_loss_pct=min(loss), median_loss_pct=median(loss), max_loss_pct=max(loss),
                median_with_pilot=median(include) if include else "",
                median_excl_group1=median(holdout) if holdout else ""))
        elif suite == "shared":
            # Ratio of sums, with full pool cost charged to each selector.
            shared.append(dict(**label,
                fgrd_selection_pct=sum(float(x) for x in col("base_selection_ms")) * 100 / (1000*sum(base_times)),
                ltfo_selection_pct=sum(float(x) for x in col("selection_ms")) * 100 / (1000*sum(times))))
        else:
            gains = [-100*x for x in col("kappa")]
            ablation.append(dict(**label, higher=sum(g>0 for g in gains),
                min_gain_pct=min(gains), max_gain_pct=max(gains),
                mean_raw_s=mean(base_times), mean_ltfo_s=mean(times),
                overhead_pct=100*(mean(times)/mean(base_times)-1),
                fewer_duplicates=sum(col("fewer_duplicates")), more_paths=sum(col("more_paths")),
                owned_exceeds_raw_coverage=sum(col("owned_exceeds_raw_coverage")),
                median_owned_pct=100*median(col("ltfo_owned_fraction"))))
    write(base / "pairs.csv", rows)
    write(base / "main.csv", main)
    write(base / "selection_share.csv", shared)
    write(base / "ablation.csv", ablation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("work/fixed"))
    summarize(ROOT / parser.parse_args().out_dir)

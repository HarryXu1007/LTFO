#!/usr/bin/env python3
"""Run one four-method blocker-budget case or aggregate completed triples."""
import argparse
import csv
from pathlib import Path
import os
from statistics import median
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("EEC", "TW", "PK")
BUDGETS = (20, 40, 60, 80, 100)
REPEATS = (1, 2, 3)
METHODS = ("NGrd", "AG", "FGrd", "LTFO")


def read_run(path, dataset, budget, repeat, mode):
    with path.open(encoding="utf-8", newline="") as src:
        rows = list(csv.DictReader(src))
    if [r["method"] for r in rows] != list(METHODS):
        raise ValueError(f"Incomplete or unordered method records in {path}")
    for row in rows:
        if (row["dataset"], int(row["budget"]), int(row["repeat"]), row["mode"]) != (
                dataset, budget, repeat, mode):
            raise ValueError(f"Run identity differs in {path}")
        if (int(row["training_rng"]) != 303000 + repeat or
                int(row["evaluation_rng"]) != 404000 + repeat):
            raise ValueError(f"Stream mismatch in {path}")
        if len(set(row["blockers"].split())) != budget:
            raise ValueError(f"Blocker count differs in {path}")
    return {r["method"]: r for r in rows}


def filename(out, dataset, budget, repeat):
    return out / f"{dataset}_b{budget:03d}_r{repeat}.csv"


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def summary(out):
    # Only full-budget runs from the selected output directory contribute.
    figure, table = [], []
    for dataset in DATASETS:
        for b in BUDGETS:
            runs = []
            for r in REPEATS:
                path = filename(out, dataset, b, r)
                if path.is_file():
                    runs.append(read_run(path, dataset, b, r, "paper"))
            if len(runs) != 3:
                if runs:
                    print(f"Skipping incomplete triple {dataset}, b={b} ({len(runs)}/3)")
                continue
            if len({row["seeds"] for run in runs for row in run.values()}) != 1:
                raise ValueError(f"Different seed sets for {dataset}, b={b}")
            if len({row["L"] for run in runs for row in run.values()}) != 1:
                raise ValueError(f"Different calibrations for {dataset}, b={b}")
            times, counts = {}, {}
            for method in METHODS:
                group = [run[method] for run in runs]
                eid = [float(row["eid"]) for row in group]
                times[method] = median(float(row["running_ms"]) for row in group) / 1000
                if len({row["training_count"] for row in group}) != 1:
                    raise ValueError(f"Different sample counts for {dataset}, b={b}, {method}")
                counts[method] = int(group[0]["training_count"])
                figure.append(dict(dataset=dataset, budget=b, method=method,
                                   median_seconds=times[method], median_eid=median(eid),
                                   eid_r1=eid[0], eid_r2=eid[1], eid_r3=eid[2]))
            if dataset == "PK":
                table.append(dict(budget=b, L=float(runs[0]["LTFO"]["L"]),
                                  NGrd_attempts=counts["NGrd"], AG_worlds=counts["AG"],
                                  FGrd_attempts=counts["FGrd"], LTFO_attempts=counts["LTFO"],
                                  count_ratio=counts["NGrd"] / counts["LTFO"],
                                  time_ratio=times["NGrd"] / times["LTFO"]))
    if not figure:
        raise ValueError(f"No complete paper-mode triples in {out}")
    write_csv(out / "figure5.csv", figure)
    if table:
        write_csv(out / "table6.csv", table)
    print(f"Summarized {len(figure)//4}/15 budget settings, including {len(table)}/5 PK rows.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=str.upper, choices=DATASETS, nargs="?")
    parser.add_argument("budget", type=int, choices=BUDGETS, nargs="?")
    parser.add_argument("repeat", type=int, choices=REPEATS, nargs="?")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "work/sweep")
    parser.add_argument("--bin-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--graph-dir", type=Path, default=ROOT / "work/graphs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--summary", action="store_true", help="Figure 5 and Table 6 CSVs from complete triples")
    modes.add_argument("--smoke", action="store_true", help="Reduced counts, excluded from summaries")
    modes.add_argument("--calibrate-only", action="store_true", help="Print pilot and budgets without running the methods")
    args = parser.parse_args()
    if args.summary:
        if args.dataset is not None:
            parser.error("--summary takes no dataset, budget or repeat")
        return summary(args.out_dir)
    d, b, r = args.dataset, args.budget, args.repeat
    if None in (d, b, r):
        parser.error("Supply DATASET BUDGET REPEAT or --summary")
    exe = args.bin_dir.resolve() / ("sweep.exe" if os.name == "nt" else "sweep")
    graph = args.graph_dir / f"{d}.txt"
    seeds = ROOT / "inputs/seeds" / f"{d}_1.txt"
    if not graph.is_file():
        parser.error(f"Missing {graph}. Run python3 data/prepare.py {d}")
    mode = "calibrate" if args.calibrate_only else ("smoke" if args.smoke else "paper")
    out = args.out_dir / "smoke" if args.smoke else args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    dest = filename(out, d, b, r)
    cmd = [str(exe), d, str(graph), str(seeds), str(b), str(r), mode]
    if args.calibrate_only:
        return subprocess.run([*cmd, "-"], check=True)
    if dest.exists():
        read_run(dest, d, b, r, mode)
        print(f"Already complete: {dest}. Use a different --out-dir for a fresh run.")
        return
    print(f"{d}, b={b}, repeat {r}, mode={mode}", flush=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        partial = Path(tmp) / dest.name
        subprocess.run([*cmd, str(partial)], check=True)
        rows = read_run(partial, d, b, r, mode)
        partial.replace(dest)
    for k, row in rows.items():
        print(f"{k:4s}  {float(row['running_ms'])/1000:.6f} s  EID={float(row['eid']):.6f}")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError) as e:
        sys.exit(f"Error: {e}")

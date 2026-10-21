# -*- coding: utf-8 -*-
"""Evaluate BPMN soundness, fitness and precision for six D-SIM / PD-SIM datasets.

Put this script in the project root, at the same level as ``exp2`` and
``input_files``. Then just run::

    python evaluate_bpmn_quality.py

By default, all six datasets use the *_test.xes files ALREADY present in the
corresponding dataset folders (no new 80/20 split). To also evaluate training::

    python evaluate_bpmn_quality.py --split both

Other commands::

    python evaluate_bpmn_quality.py --list
    python evaluate_bpmn_quality.py --dataset mp
    python evaluate_bpmn_quality.py --metrics soundness
    python evaluate_bpmn_quality.py --metrics fitness
    python evaluate_bpmn_quality.py --metrics precision

Install: pip install "pm4py>=2.7,<3" pandas

Notes:
* Soundness is checked on the Petri net obtained by PM4Py's BPMN conversion.
* Fitness and precision use token-based replay against the selected log.
* Synthetic Start/End task labels are hidden by default for parity with the
  supplied MP models; adjust --boundary-labels if your logs contain real
  activities named Start/End.
* Test results are independent ONLY if the BPMN models were mined without
  using those test cases.
"""

import argparse
import csv
import re
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

# One folder beneath input_files/event_logs/exp_data for each dataset.
DATASET_TO_LOG_DIR = {
    "bpi12": "BPI_Challenge_2012_W_Two_TS",
    "bpi17": "BPI_Challenge_2017_W_Two_TS",
    "acr": "ConsultaDataMining201618",
    "cvs": "cvs_pharmacy",
    "mp": "Production",
    "p2p": "PurchasingExample",
}
METHOD_DIRS = {
    "D-SIM / Rims": "DSIM_bpmn",
    "PD-SIM": "PDSIM_bpmn",
}


def xes_files(folder: Path):
    if not folder.is_dir():
        raise FileNotFoundError(f"Log folder does not exist: {folder}")
    return sorted(
        (p for p in folder.rglob("*")
         if p.is_file() and (p.name.lower().endswith(".xes") or p.name.lower().endswith(".xes.gz"))),
        key=lambda p: str(p).casefold(),
    )


def _split_words(s: str):
    return set(filter(None, re.split(r"[^a-z0-9]+", s.lower())))


def find_log(folder: Path, split: str) -> Path:
    """Find an explicitly named train/test XES; NEVER fall back to full XES.

    Supports log_test.xes, log_train.xes, test.xes, train.xes, *.xes.gz,
    and test/train subdirectories holding an XES file.
    Ambiguities must be fixed rather than silently choosing a wrong log.
    """
    files = xes_files(folder)
    if not files:
        raise FileNotFoundError(f"No .xes or .xes.gz found in {folder}")
    wanted = {"test", "testing", "testset"} if split == "test" else {"train", "training", "trainset"}
    opposite = {"train", "training", "trainset"} if split == "test" else {"test", "testing", "testset"}
    matches = []
    for p in files:
        name_words = _split_words(p.name)
        if name_words & wanted and not name_words & opposite:
            matches.append(p)
            continue
        # Handles folder/test/log.xes, but avoids mixing full or opposite splits.
        if not name_words & (wanted | opposite):
            relative_parts = p.relative_to(folder).parts[:-1]
            parent_words = set().union(*(_split_words(x) for x in relative_parts)) if relative_parts else set()
            if parent_words & wanted and not parent_words & opposite:
                matches.append(p)
    if len(matches) == 1:
        return matches[0]
    files_str = ", ".join(str(p.relative_to(folder)) for p in files)
    if not matches:
        raise FileNotFoundError(
            f"No {split} XES under {folder}. Available: {files_str}. "
            f"Expected e.g. log_{split}.xes. No automatic re-splitting is performed."
        )
    raise ValueError(
        f"Ambiguous {split} XES under {folder}: "
        + ", ".join(str(p.relative_to(folder)) for p in matches)
        + ". Keep one, or rename/move extras."
    )


def find_bpmn(folder: Path) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(f"BPMN folder does not exist: {folder}")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".bpmn")
    if len(files) == 1:
        return files[0]
    if not files:
        raise FileNotFoundError(f"No BPMN in {folder}")
    raise ValueError(f"Multiple BPMN files in {folder}: {[p.name for p in files]}")


def bpmn_structure(path: Path):
    root = ET.parse(path).getroot()
    processes = [e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "process"]
    if not processes:
        raise ValueError(f"No <process> in BPMN: {path}")
    names = Counter(
        e.tag.rsplit("}", 1)[-1] for process in processes for e in process.iter()
    )
    return {
        "tasks": sum(names[x] for x in ("task", "userTask", "serviceTask", "scriptTask", "manualTask", "businessRuleTask", "sendTask", "receiveTask")),
        "xor_gateways": names["exclusiveGateway"],
        "and_gateways": names["parallelGateway"],
        "sequence_flows": names["sequenceFlow"],
    }


def preprocess_log(pm4py, pd, xes: Path, boundary_labels):
    """Read an EXISTING partition file. Never re-split by time or case id."""
    original = pm4py.read_xes(str(xes))
    df = pm4py.convert_to_dataframe(original).copy()
    required = {"case:concept:name", "concept:name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing XES event columns: {sorted(missing)}")

    initial_n = len(df)
    if "lifecycle:transition" in df.columns:
        life = df["lifecycle:transition"].fillna("").astype(str).str.strip().str.lower()
        keep = life.eq("complete")
        if keep.any():
            df = df.loc[keep].copy()
            print(f"    lifecycle=complete: {len(df)} / {initial_n} rows", flush=True)
        else:
            print("    no complete lifecycle values; keeping all events", flush=True)
    else:
        print("    lifecycle absent; keeping all events", flush=True)

    # Only for synthetic boundary labels. Use --boundary-labels '' to disable.
    if boundary_labels:
        before = len(df)
        df = df.loc[~df["concept:name"].isin(boundary_labels)].copy()
        if before != len(df):
            print(f"    removed {before-len(df)} synthetic boundary events", flush=True)

    df = df.dropna(subset=["case:concept:name", "concept:name"]).copy()
    if df.empty:
        raise ValueError(f"No events left after filtering: {xes}")

    df["_original_order"] = range(len(df))
    # Timestamp is optional for conformance but required by some PM4Py versions.
    if "time:timestamp" in df.columns:
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], errors="coerce", utc=True)
        if df["time:timestamp"].isna().any():
            raise ValueError(f"Invalid event timestamps in {xes}")
        df.sort_values(["case:concept:name", "time:timestamp", "_original_order"], kind="stable", inplace=True)
    else:
        print("    WARNING: no time:timestamp; preserving original XES event order", flush=True)
        df.sort_values(["case:concept:name", "_original_order"], kind="stable", inplace=True)
    df.drop(columns=["_original_order"], inplace=True)

    print(
        f"    evaluating {df['case:concept:name'].nunique()} cases, "
        f"{len(df)} events, {df['concept:name'].nunique()} activities", flush=True
    )
    return df


FIELDS = [
    "dataset", "split", "method", "bpmn_file", "xes_file",
    "soundness", "fitness", "precision", "average_trace_fitness", "fitting_traces_percent",
    "activity_coverage", "missing_activity_events", "missing_activity_labels",
    "cases", "events", "visible_model_activities", "tasks", "xor_gateways", "and_gateways", "sequence_flows",
    "soundness_diagnostics", "soundness_error", "fitness_error", "precision_error", "elapsed_seconds"
]


def blank_row(dataset, split, method, model_path, log_path):
    r = {k: "" for k in FIELDS}
    r.update(dataset=dataset, split=split, method=method, bpmn_file=str(model_path),
             xes_file=str(log_path) if log_path is not None else "",
             soundness="NOT_RUN", fitness="NOT_RUN", precision="NOT_RUN")
    return r


def save_csv(rows, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_one(pm4py, df, model_path, boundary_labels, row, metrics, soundness_cache):
    begin = time.perf_counter()
    row.update(bpmn_structure(model_path))
    bpmn = pm4py.read_bpmn(str(model_path))
    net, im, fm = pm4py.convert_to_petri_net(bpmn)
    for t in net.transitions:
        if t.label in boundary_labels:
            t.label = None

    if df is not None:
        activities = {t.label for t in net.transitions if t.label is not None}
        counts = df["concept:name"].value_counts()
        uncovered = {str(a): int(n) for a, n in counts.items() if a not in activities}
        row.update(
            cases=int(df["case:concept:name"].nunique()), events=len(df),
            visible_model_activities=len(activities),
            missing_activity_events=sum(uncovered.values()),
            missing_activity_labels="; ".join(f"{a}:{n}" for a, n in uncovered.items()),
            activity_coverage=round(1 - sum(uncovered.values()) / len(df), 6),
        )
        print(f"    Activity coverage: {row['activity_coverage']:.4f}", flush=True)

    if metrics in ("all", "soundness"):
        print("    Computing Soundness (WOFLAN)...", flush=True)
        cached = soundness_cache.get(model_path)
        if cached is None:
            try:
                result = pm4py.check_soundness(net, im, fm)
                value, diagnostics = (result[0], result[1]) if isinstance(result, tuple) else (result, None)
                cached = (bool(value), str(diagnostics)[:1600] if diagnostics and not value else "", "")
            except Exception as exc:
                cached = ("ERROR", "", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
            soundness_cache[model_path] = cached
        row["soundness"], row["soundness_diagnostics"], row["soundness_error"] = cached
        print(f"    Soundness = {row['soundness']}", flush=True)

    if metrics in ("all", "fitness", "precision") and df is None:
        row["fitness_error"] = row["precision_error"] = "No valid train/test log available"
        row["fitness"] = row["precision"] = "ERROR"
        row["elapsed_seconds"] = round(time.perf_counter() - begin, 3)
        return row

    kwargs = {"activity_key": "concept:name", "case_id_key": "case:concept:name"}
    if df is not None and "time:timestamp" in df.columns:
        kwargs["timestamp_key"] = "time:timestamp"

    if metrics in ("all", "fitness"):
        print("    Computing Fitness (token replay)...", flush=True)
        try:
            fit = pm4py.fitness_token_based_replay(df, net, im, fm, **kwargs)
            row["fitness"] = round(float(fit["log_fitness"]), 6)
            row["average_trace_fitness"] = round(float(fit.get("average_trace_fitness", float("nan"))), 6)
            row["fitting_traces_percent"] = round(float(fit.get("perc_fit_traces", float("nan"))), 4)
            print(f"    Fitness = {row['fitness']}", flush=True)
        except Exception as exc:
            row["fitness"] = "ERROR"
            row["fitness_error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    if metrics in ("all", "precision"):
        print("    Computing Precision (token replay)...", flush=True)
        try:
            p = pm4py.precision_token_based_replay(df, net, im, fm, **kwargs)
            row["precision"] = round(float(p), 6)
            print(f"    Precision = {row['precision']}", flush=True)
        except Exception as exc:
            row["precision"] = "ERROR"
            row["precision_error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    row["elapsed_seconds"] = round(time.perf_counter() - begin, 3)
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate soundness / fitness / precision on existing XES splits")
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                   help="Project root, default: script's folder")
    p.add_argument("--dataset", choices=["all", *DATASET_TO_LOG_DIR], default="all",
                   help="Which dataset; default is ALL SIX")
    p.add_argument("--split", choices=["test", "train", "both"], default="test",
                   help="Which EXISTING XES partition; default is TEST")
    p.add_argument("--metrics", choices=["all", "soundness", "fitness", "precision"], default="all")
    p.add_argument("--boundary-labels", default="Start,End",
                   help="Synthetic labels to remove from log and hide in net (default: Start,End). '' disables.")
    p.add_argument("--list", action="store_true", help="Only verify/disclose input paths")
    p.add_argument("--output", type=Path, default=None, help="CSV output path")
    args = p.parse_args(argv)

    root = args.root.resolve()
    datasets = list(DATASET_TO_LOG_DIR) if args.dataset == "all" else [args.dataset]
    splits = ["train", "test"] if args.split == "both" else [args.split]
    boundaries = {x.strip() for x in args.boundary_labels.split(",") if x.strip()}
    output = args.output or (root / "evaluate" / f"bpmn_quality_{args.dataset}_{args.split}_{args.metrics}.csv")
    if not output.is_absolute():
        output = root / output
    print(f"Project root: {root}", flush=True)
    print(f"Datasets: {', '.join(datasets)} | partitions: {', '.join(splits)}", flush=True)

    jobs = []
    problems = []
    for dataset in datasets:
        models = {}
        for method, folder_name in METHOD_DIRS.items():
            folder = root / "exp2" / folder_name / dataset
            try:
                models[method] = find_bpmn(folder)
                print(f"  [{dataset}] {method}: {models[method].relative_to(root)}")
            except Exception as exc:
                print(f"  [{dataset}] MODEL ERROR ({method}): {exc}", file=sys.stderr)
                problems.append(str(exc))
        for split in splits:
            logdir = root / "input_files" / "event_logs" / "exp_data" / DATASET_TO_LOG_DIR[dataset]
            try:
                log = find_log(logdir, split)
                print(f"  [{dataset}][{split}] XES: {log.relative_to(root)}")
                log_error = ""
            except Exception as exc:
                log = None
                log_error = str(exc)
                if args.metrics != "soundness":
                    problems.append(log_error)
                print(f"  [{dataset}][{split}] LOG ERROR: {log_error}", file=sys.stderr)
            jobs.append((dataset, split, log, log_error, models))
    if args.list:
        return 1 if problems else 0

    try:
        import pm4py
        import pandas as pd
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Run: pip install 'pm4py>=2.7,<3' pandas", file=sys.stderr)
        return 2

    print(f"PM4Py: {getattr(pm4py, '__version__', 'unknown')}", flush=True)
    rows, soundness_cache = [], {}
    for dataset, split, log, log_error, models in jobs:
        print(f"\n======== {dataset.upper()} / {split.upper()} ========", flush=True)
        df = None
        if args.metrics != "soundness" and log is not None:
            try:
                df = preprocess_log(pm4py, pd, log, boundaries)
            except Exception as exc:
                log_error = f"Failed reading XES: {type(exc).__name__}: {exc}"
                print(f"  {log_error}", file=sys.stderr)
                traceback.print_exc()
                problems.append(log_error)
        for method in METHOD_DIRS:
            if method not in models:
                continue
            model = models[method]
            row = blank_row(dataset, split, method, model, log)
            print(f"  >>> {method}", flush=True)
            try:
                evaluate_one(pm4py, df, model, boundaries, row, args.metrics, soundness_cache)
            except Exception as exc:
                err = f"Model conversion / evaluation error: {type(exc).__name__}: {exc}"
                print(f"    {err}", file=sys.stderr)
                traceback.print_exc()
                problems.append(err)
                for name in ("soundness", "fitness", "precision"):
                    if args.metrics in ("all", name):
                        row[name] = "ERROR"
                        row[f"{name}_error"] = err
            if log_error and args.metrics != "soundness":
                if args.metrics in ("all", "fitness"):
                    row["fitness_error"] = log_error
                if args.metrics in ("all", "precision"):
                    row["precision_error"] = log_error
            rows.append(row)
            save_csv(rows, output)  # Save partial results as each model completes.

    print("\nSUMMARY (full diagnostics are in the CSV)")
    print(f"{'Dataset':<9} {'Split':<6} {'Method':<13} {'Sound':<9} {'Fitness':<10} {'Precision':<10}")
    print("-" * 64)
    for r in rows:
        print(f"{r['dataset']:<9} {r['split']:<6} {r['method']:<13} "
              f"{str(r['soundness']):<9} {str(r['fitness']):<10} {str(r['precision']):<10}")
    print(f"\nSaved CSV: {output.resolve()}")
    errors = any(r[k] for r in rows for k in ("soundness_error", "fitness_error", "precision_error"))
    return 1 if problems or errors else 0


if __name__ == "__main__":
    sys.exit(main())

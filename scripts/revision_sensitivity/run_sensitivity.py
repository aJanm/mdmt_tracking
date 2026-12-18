#!/usr/bin/env python3
"""One-factor-at-a-time MDMT sensitivity experiments; orchestration uses stdlib only.

Existing inference/evaluation code is called unchanged. No model training or
automatic selection of the best test-set setting is performed.
"""
import argparse
import csv
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import time

PAIRS = (26, 31, 34, 48, 52, 55, 56, 57, 59, 61, 62, 68, 71, 73)
STEMS = {"{}-{}".format(p, v) for p in PAIRS for v in (1, 2)}
FLAGS = {
    "nms": "--nms-thr", "iou": "--xview-iou-thr",
    "center": "--xview-center-thr", "ransac": "--homography-ransac-thresh",
    "ema": "--homography-ema-alpha", "match": "--xview-match-thres",
    "supplement": "--supplement-thres", "min_points": "--homography-min-points",
    "stride": "--homography-stride",
}
EVAL_FILES = ("json_2_txt_argparse_20260421.py", "txttxt_test_argparse_20260421.py",
              "mango_eval_MDA_perImage_argparse_20260421.py")
HELPERS = ("matching_pure_patched_v2_20260121.py",
           "common_patched_v2_20260121_persistfix.py",
           "trans_matrix_patched_v3_fast_noglobal_20260122_fixed.py",
           "supplement_patched_v2_20260121.py")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
    temporary.replace(path)


def fingerprint(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest()}


def plan(config, extended=False):
    baseline = config["baseline"]
    if set(baseline) != set(FLAGS):
        raise ValueError("Baseline keys must equal: " + ", ".join(FLAGS))
    for name, value in baseline.items():
        validate_value(name, value)
    jobs = [{"variant": "baseline", "parameter": "baseline", "value": "default",
             "settings": dict(baseline)}]
    sweeps = dict(config["core"])
    if extended:
        sweeps.update(config["extended"])
    for name, values in sweeps.items():
        if name not in FLAGS or len(values) != len(set(values)):
            raise ValueError("Unknown parameter or duplicate sweep values: " + name)
        for value in values:
            validate_value(name, value)
            if value == baseline[name]:
                raise ValueError("Sweep must exclude the baseline value: " + name)
            settings = dict(baseline)
            settings[name] = value
            jobs.append({"variant": name + "_" + str(value).replace(".", "p"),
                         "parameter": name, "value": value, "settings": settings})
    return jobs


def validate_value(name, value):
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("Non-numeric parameter: " + name)
    if name in ("nms", "iou", "ema"):
        valid = 0 < value <= 1
    elif name in ("stride", "min_points"):
        valid = int(value) == value and value >= (4 if name == "min_points" else 1)
    else:
        valid = value > 0
    if not valid:
        raise ValueError("Out-of-range parameter: " + name)


def worker(argv):
    # Invoked in a fresh subprocess so PYTHONHASHSEED takes effect before imports.
    seed, repo, inference = int(argv[0]), Path(argv[1]), Path(argv[2])
    runtime_paths = [os.environ[key] for key in ("MDMT_RUNTIME_OVERLAY", "MDMT_RUNTIME_DEPS")
                     if os.environ.get(key)]
    sys.path[:0] = runtime_paths + [str(inference.parent), str(repo / "demo"), str(repo), str(repo.parent)]
    import random
    import numpy as np
    import torch
    import cv2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cv2.setRNGSeed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("[seed] seed={} torch={} numpy={} opencv={}".format(
        seed, torch.__version__, np.__version__, cv2.__version__), flush=True)
    # These settings reduce run-to-run variation; they do not guarantee that
    # every custom CUDA/MMCV operation is deterministic.
    sys.argv = [str(inference)] + argv[3:]
    runpy.run_path(str(inference), run_name="__main__")


def execute(command, repo, logfile, seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1")
    logfile.parent.mkdir(parents=True, exist_ok=True)
    print("[execute] {}\n[log] {}".format(subprocess.list2cmdline(command), logfile), flush=True)
    # Stream directly to disk: large per-frame debug output cannot exhaust RAM.
    with open(logfile, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(command, cwd=str(repo), env=env, stdout=f, stderr=subprocess.STDOUT)
        while True:
            try:
                code = proc.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                print("[running] {} (PID {})".format(logfile.name, proc.pid), flush=True)
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
    if code:
        with open(logfile, encoding="utf-8", errors="replace") as f:
            print("[error tail]\n" + "".join(deque(f, maxlen=35)), flush=True)
        raise RuntimeError("Exit {}: inspect {}".format(code, logfile))


def check_json_outputs(folder):
    actual = {p.stem for p in folder.glob("*.json")}
    if actual != STEMS:
        raise ValueError("Expected exactly 28 JSONs; missing={} extra={}".format(
            sorted(STEMS - actual), sorted(actual - STEMS)))
    for pair in PAIRS:
        a = read_json(folder / (str(pair) + "-1.json"))
        b = read_json(folder / (str(pair) + "-2.json"))
        if not a or list(a) != list(b):
            raise ValueError("Empty or unsynchronized frame keys in pair " + str(pair))


def collect_metrics(attempt):
    mot = read_json(attempt / "mot_summary.json")
    per_view = {r["sequence"]: r for r in mot["per_sequence"]}
    if set(per_view) != STEMS or len(mot["per_sequence"]) != 28:
        raise ValueError("MOT evaluation did not cover exactly 28 views")
    with open(attempt / "per_image_mda.csv", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        expected = {"seq_" + str(p) for p in PAIRS}
        if set(reader.fieldnames or []) != expected:
            raise ValueError("MDA evaluation did not cover all 14 pairs")
        columns = {key: [] for key in reader.fieldnames}
        for row in reader:
            for key, value in row.items():
                if value != "":
                    columns[key].append(float(value))
    pairs = []
    legacy = read_json(attempt / "mda_summary.json") if (attempt / "mda_summary.json").is_file() else None
    if legacy and set(legacy["per_pair"]) != {str(p) for p in PAIRS}:
        raise ValueError("Legacy MDA summary does not cover all 14 pairs")
    for pair in PAIRS:
        views = [per_view["{}-{}".format(pair, v)] for v in (1, 2)]
        if not columns["seq_" + str(pair)]:
            raise ValueError("Empty per-frame MDA for pair " + str(pair))
        pairs.append({"pair": pair,
                      "mota": 100 * statistics.mean(v["mota"] for v in views),
                      "idf1": 100 * statistics.mean(v["idf1"] for v in views),
                      "mda": 100 * (legacy["per_pair"][str(pair)] if legacy
                                    else statistics.mean(columns["seq_" + str(pair)]))})
    metrics = {name: statistics.mean(p[name] for p in pairs) for name in ("mota", "idf1", "mda")}
    if not all(math.isfinite(v) for p in pairs for k, v in p.items() if k != "pair"):
        raise ValueError("Non-finite metrics; inspect evaluator logs")
    if not math.isclose(metrics["mota"], 100 * mot["avg_mota"], abs_tol=1e-8) or not math.isclose(
            metrics["idf1"], 100 * mot["avg_idf1"], abs_tol=1e-8):
        raise ValueError("MOT aggregation mismatch")
    # Preserve equal-sequence weighting: first average frames within each pair,
    # then average the 14 pair scores (not all frames pooled together).
    return {"metrics": metrics, "per_pair": pairs}


def save_csv(path, rows):
    if not rows:
        return
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    done = [read_json(p) for p in sorted(root.glob("*/done.json"))]
    baseline = {d["seed"]: d for d in done if d["parameter"] == "baseline"}
    rows, pair_rows = [], []
    for d in done:
        reference = baseline.get(d["seed"])
        row = {"variant": d["variant"], "parameter": d["parameter"],
               "value": d["value"], "seed": d["seed"]}
        for metric in ("mota", "idf1", "mda"):
            row[metric + "_pct"] = d["metrics"][metric]
            row["delta_" + metric + "_pp"] = (d["metrics"][metric] - reference["metrics"][metric]
                                               if reference else "")
        rows.append(row)
        ref_pairs = {p["pair"]: p for p in reference["per_pair"]} if reference else {}
        for pair in d["per_pair"]:
            pr = dict(variant=d["variant"], parameter=d["parameter"], value=d["value"],
                      seed=d["seed"], pair=pair["pair"])
            for metric in ("mota", "idf1", "mda"):
                pr[metric + "_pct"] = pair[metric]
                pr["delta_" + metric + "_pp"] = (pair[metric] - ref_pairs[pair["pair"]][metric]
                                                   if ref_pairs else "")
            pair_rows.append(pr)
    save_csv(root / "summary_runs.csv", rows)
    save_csv(root / "summary_pairs.csv", pair_rows)
    aggregates = []
    for variant in sorted({r["variant"] for r in rows}, key=lambda v: (v != "baseline", v)):
        group = [r for r in rows if r["variant"] == variant]
        ar = {"variant": variant, "parameter": group[0]["parameter"], "value": group[0]["value"],
              "n_seeds": len(group)}
        for metric in ("mota", "idf1", "mda"):
            values = [r[metric + "_pct"] for r in group]
            ar[metric + "_mean_pct"] = statistics.mean(values)
            ar[metric + "_sd_pp"] = statistics.stdev(values) if len(values) > 1 else ""
            deltas = [r["delta_" + metric + "_pp"] for r in group
                      if r["delta_" + metric + "_pp"] != ""]
            ar["delta_" + metric + "_mean_pp"] = statistics.mean(deltas) if deltas else ""
        aggregates.append(ar)
    save_csv(root / "summary_aggregated.csv", aggregates)
    if aggregates:
        lines = [r"\begin{tabular}{llrrr}", r"\hline",
                 r"Parameter & CLI value & MOTA (\%) & IDF1 (\%) & MDA (\%) \\", r"\hline"]
        for r in aggregates:
            label = r["parameter"].replace("_", r"\_")
            cells = [label, str(r["value"])]
            for m in ("mota", "idf1", "mda"):
                cell = "{:.2f}".format(r[m + "_mean_pct"])
                if r[m + "_sd_pp"] != "":
                    cell += r" $\pm$ " + "{:.2f}".format(r[m + "_sd_pp"])
                cells.append(cell)
            lines.append(" & ".join(cells) + r" \\")
        lines.extend([r"\hline", r"\end{tabular}"])
        (root / "table_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return aggregates


def inputs_and_preflight(args, repo, inference):
    files = [Path(__file__).resolve(), inference, Path(args.config).resolve()]
    files += [Path(args.config1), Path(args.config2), Path(args.checkpoint1), Path(args.checkpoint2)]
    files += [Path(args.eval_dir) / name for name in EVAL_FILES]
    if args.mda_protocol == "legacy":
        files += [Path(args.legacy_mda_script), Path(__file__).with_name("evaluate_mda_legacy.py").resolve()]
    search = [inference.parent, repo / "demo", repo, repo.parent]
    for name in HELPERS:
        candidates = [base / "utils" / name for base in search]
        files.append(next((p for p in candidates if p.is_file()), candidates[0]))
    for folder in (args.input, args.xml_dir, args.gt_mot, args.gt_mda):
        if not Path(folder).is_dir():
            raise FileNotFoundError("Missing directory: " + str(folder))
    for gt in (Path(args.gt_mot), Path(args.gt_mda)):
        files += [gt / (stem + ".txt") for stem in sorted(STEMS)]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError("Missing file: " + str(path))
    source = inference.read_text(encoding="utf-8-sig")
    for flag in list(FLAGS.values()) + ["--persist-coid", "--nms-before-match", "--skip_vis"]:
        if flag not in source:
            raise ValueError("Inference does not expose " + flag)
    return [fingerprint(p) for p in files]


def inference_command(args, repo, inference, job, seed, attempt):
    command = [sys.executable, str(Path(__file__).resolve()), "_worker", str(seed), str(repo), str(inference),
               "--config1", args.config1, "--config2", args.config2,
               "--checkpoint1", args.checkpoint1, "--checkpoint2", args.checkpoint2,
               "--input", str(Path(args.input)) + os.sep, "--xml_dir", str(Path(args.xml_dir)) + os.sep,
               "--result_dir", str(attempt / "json"), "--method", "tracks",
               "--device", args.device, "--skip_vis", "--persist-coid", "--nms-before-match"]
    for name, value in job["settings"].items():
        command += [FLAGS[name], str(value)]
    return command


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        worker(sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--inference", required=True)
    parser.add_argument("--config", default=str(Path(__file__).with_name("sensitivity_config.json")))
    parser.add_argument("--eval-dir", help="Directory containing the three 20260421 evaluators")
    parser.add_argument("--runtime-overlay", help="Isolated copy of this checkout's mmtrack package")
    parser.add_argument("--dependency-dir", help="Packages installed with pip --target for this interpreter")
    parser.add_argument("--mda-protocol", choices=("legacy", "20260421"), default="legacy")
    parser.add_argument("--legacy-mda-script", help="Default: REPO/demo/eval/mango_eval_MDA_perImage.py")
    for key in ("config1", "config2", "checkpoint1", "checkpoint2", "input", "xml-dir", "gt-mot", "gt-mda"):
        parser.add_argument("--" + key)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--only", nargs="+", help="baseline or parameter names; baseline is always included")
    parser.add_argument("--run-id", default="reviewer1_comment2_v1")
    parser.add_argument("--out", help="Default: REPO/demo/logs_revision_sensitivity/RUN_ID")
    parser.add_argument("--plan", action="store_true", help="Print plan without importing ML libraries or writing files")
    parser.add_argument("--check", action="store_true", help="Validate server paths/imports; do not run inference")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    repo, inference = Path(args.repo).resolve(), Path(args.inference).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("run-id must contain only letters, digits, underscores and hyphens")
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**31 for s in args.seeds):
        parser.error("seeds must be distinct integers in [0, 2**31)")
    defaults = {
        "config1": repo / "configs/mot/bytetrack/COCO_1.py",
        "config2": repo / "configs/mot/bytetrack/COCO_2.py",
        "checkpoint1": repo.parent / "mmdetection-2.22.0/wordir/COCO_1/epoch_9.pth",
        "checkpoint2": repo.parent / "mmdetection-2.22.0/wordir/COCO_2/epoch_6.pth",
        "input": repo / "dataset/MDMT_dataset/test/1",
        "xml_dir": repo / "dataset/MDMT_dataset/new_xml",
        "gt_mot": repo / "demo/txt/gt_true", "gt_mda": repo / "demo/eval/test",
        "eval_dir": (Path(__file__).resolve().parent / "eval"
                     if (Path(__file__).resolve().parent / "eval" / EVAL_FILES[0]).is_file()
                     else repo / "demo/eval"),
        "legacy_mda_script": repo / "demo/eval/mango_eval_MDA_perImage.py",
    }
    for key, default in defaults.items():
        setattr(args, key, str(Path(getattr(args, key) or default).resolve()))
    config = read_json(args.config)
    jobs = plan(config, args.extended)
    if args.only:
        unknown = set(args.only) - {j["parameter"] for j in jobs}
        if unknown:
            parser.error("Unknown/unselected parameters: " + ", ".join(sorted(unknown)))
        jobs = [j for j in jobs if j["parameter"] == "baseline" or j["parameter"] in args.only]
    root = Path(args.out).resolve() if args.out else repo / "demo/logs_revision_sensitivity" / args.run_id
    print("{} configurations x {} seeds = {} full-dataset runs".format(
        len(jobs), len(args.seeds), len(jobs) * len(args.seeds)), flush=True)
    for job in jobs:
        print("{}: {}".format(job["variant"], json.dumps(job["settings"], sort_keys=True)), flush=True)
    if args.plan:
        return
    runtime_files = []
    for key, env_key in (("runtime_overlay", "MDMT_RUNTIME_OVERLAY"),
                         ("dependency_dir", "MDMT_RUNTIME_DEPS")):
        value = getattr(args, key)
        if value:
            path = Path(value).resolve()
            if not path.is_dir():
                raise FileNotFoundError("Missing runtime directory: " + str(path))
            setattr(args, key, str(path))
            os.environ[env_key] = str(path)
            runtime_files += sorted(path.rglob("*.py")) if key == "runtime_overlay" else sorted(path.glob("*.dist-info/METADATA"))
        else:
            os.environ.pop(env_key, None)
    if args.dependency_dir:
        os.environ["PYTHONPATH"] = args.dependency_dir + os.pathsep + os.environ.get("PYTHONPATH", "")
    signatures = inputs_and_preflight(args, repo, inference)
    manifest = {"schema": 1, "config": config, "files": signatures,
                "inputs": {k: getattr(args, k) for k in defaults},
                "python": sys.executable, "python_version": sys.version, "device": args.device,
                "flags": ["--persist-coid", "--nms-before-match", "--skip_vis"],
                "old_id_enabled": False, "low_confidence_refresh_enabled": False}
    manifest["mda_protocol"] = args.mda_protocol
    manifest["runtime"] = {"overlay": args.runtime_overlay, "dependency_dir": args.dependency_dir,
                           "files": [fingerprint(p) for p in runtime_files]}
    if root.exists():
        if not args.resume or not (root / "manifest.json").is_file():
            raise ValueError("Output already exists; use --resume with its matching manifest or a new run-id")
        if read_json(root / "manifest.json") != manifest:
            raise ValueError("Code/config/GT/checkpoints/paths changed; use a NEW run-id")
    else:
        root.mkdir(parents=True)
        write_json(root / "manifest.json", manifest)
    # Save exact helper implementation for checking EMA convention and quality
    # gates before revising the manuscript; do not infer a tau_q from CLI help.
    geometry_path = next(Path(f["path"]) for f in signatures
                         if Path(f["path"]).name == HELPERS[2])
    (root / "geometry_implementation.txt").write_text(
        geometry_path.read_text(encoding="utf-8-sig"), encoding="utf-8")
    if args.check:
        execute([sys.executable, str(Path(__file__).resolve()), "_worker", "0", str(repo),
                 str(inference), "--help"], repo, root / "preflight_inference_help.log", 0)
        for index, name in enumerate(EVAL_FILES):
            execute([sys.executable, str(Path(args.eval_dir) / name), "--help"], repo,
                    root / ("preflight_eval_{}.log".format(index)), 0)
        if args.mda_protocol == "legacy":
            execute([sys.executable, "-c",
                     "import importlib.util,sys; s=importlib.util.spec_from_file_location('mda_check',sys.argv[1]); "
                     "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                     "assert all(callable(getattr(m,n,None)) for n in ['read_result','read_gt','assign_gt_to_frames','calAAS'])",
                     args.legacy_mda_script], repo, root / "preflight_legacy_mda.log", 0)
        print("[checked] paths/imports OK; geometry source saved to " + str(root / "geometry_implementation.txt"))
        return
    for seed in args.seeds:
        for job in jobs:
            folder = root / (job["variant"] + "_seed" + str(seed))
            if (folder / "done.json").is_file():
                print("[resume] completed " + folder.name, flush=True)
                continue
            folder.mkdir(exist_ok=True)
            attempts = sorted(folder.glob("attempt_*"))
            # Completed inference can be reused after evaluation failure.
            if attempts and (attempts[-1] / "inference_done.json").is_file():
                attempt = attempts[-1]
            else:
                attempt = folder / ("attempt_{:04d}".format(len(attempts) + 1))
                attempt.mkdir()
                command = inference_command(args, repo, inference, job, seed, attempt)
                write_json(attempt / "commands.json", {"inference": command, "seed": seed,
                                                       "settings": job["settings"]})
                start = time.monotonic()
                execute(command, repo, attempt / "1_inference.log", seed)
                check_json_outputs(attempt / "json/tracks")
                write_json(attempt / "inference_done.json", {"seconds": time.monotonic() - start})
            check_json_outputs(attempt / "json/tracks")
            scripts = [Path(args.eval_dir) / name for name in EVAL_FILES]
            eval_commands = [
                [sys.executable, str(scripts[0]), "--sequences_result", str(attempt / "json/tracks"),
                 "--output_dir", str(attempt / "txt")],
                [sys.executable, str(scripts[1]), "--test_file_dir", str(attempt / "txt"),
                 "--gt_file_dir", args.gt_mot, "--summary_json", str(attempt / "mot_summary.json")],
                [sys.executable, str(scripts[2]), "--json_root_dir", str(attempt / "json/tracks"),
                 "--gt_dir", args.gt_mda, "--csv_out", str(attempt / "per_image_mda.csv")],
            ]
            if args.mda_protocol == "legacy":
                eval_commands[2] = [sys.executable, str(Path(__file__).with_name("evaluate_mda_legacy.py").resolve()),
                                    "--legacy-script", args.legacy_mda_script,
                                    "--json_root_dir", str(attempt / "json/tracks"),
                                    "--gt_dir", args.gt_mda, "--csv_out", str(attempt / "per_image_mda.csv"),
                                    "--summary_json", str(attempt / "mda_summary.json")]
            command_record = read_json(attempt / "commands.json")
            command_record["evaluation"] = eval_commands
            write_json(attempt / "commands.json", command_record)
            for index, command in enumerate(eval_commands, 2):
                execute(command, repo, attempt / (str(index) + "_eval.log"), seed)
            result = dict(job, seed=seed, attempt=str(attempt), **collect_metrics(attempt))
            write_json(folder / "done.json", result)
            summarize(root)
            print("[done] {} seed={} {}".format(job["variant"], seed, result["metrics"]), flush=True)
    summarize(root)
    print("[finished] " + str(root / "summary_aggregated.csv"), flush=True)


if __name__ == "__main__":
    main()

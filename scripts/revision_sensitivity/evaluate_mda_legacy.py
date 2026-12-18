#!/usr/bin/env python3
"""CLI adapter calling the original MDA functions without altering their math."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-script", required=True)
    parser.add_argument("--json_root_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--csv_out", required=True)
    parser.add_argument("--summary_json", required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("mdmt_legacy_mda", args.legacy_script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # __main__ block and hard-coded output paths do not run.
    source, gt = Path(args.json_root_dir), Path(args.gt_dir)
    pairs = (26, 31, 34, 48, 52, 55, 56, 57, 59, 61, 62, 68, 71, 73)
    scores, columns = {}, {}
    for pair in pairs:
        a, b = str(pair) + "-1", str(pair) + "-2"
        frames = module.read_result(str(source / (a + ".json")), str(source / (b + ".json")))
        ga = module.read_gt(str(gt / (a + ".txt")), 1)
        gb = module.read_gt(str(gt / (b + ".txt")), 2)
        frames = module.assign_gt_to_frames(frames, ga, gb)
        result = module.calAAS(frames)
        if not isinstance(result, tuple) or len(result) != 3:
            raise ValueError("Expected original per-image evaluator calAAS -> (score, frames, cumulative)")
        score, per_frame, _ = result
        scores[str(pair)] = float(score)
        columns["seq_" + str(pair)] = per_frame
    average = sum(scores.values()) / len(scores)
    print("Total AAS:", average)
    output = Path(args.csv_out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(max(map(len, columns.values()))):
            writer.writerow([values[i] if i < len(values) else "" for values in columns.values()])
    # Some legacy versions cap the CSV frame values but not the accumulated
    # sequence score. Use the returned sequence score for exact compatibility.
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump({"protocol": "legacy-functions", "script": str(Path(args.legacy_script).resolve()),
                   "per_pair": scores, "avg_mda": average}, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

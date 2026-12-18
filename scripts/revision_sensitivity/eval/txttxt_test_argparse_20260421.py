from __future__ import annotations

import json
import os
from argparse import ArgumentParser

import motmetrics as mm


SEQ_VIEW1 = ["26-1", "31-1", "34-1", "48-1", "52-1", "55-1", "56-1", "57-1", "59-1", "61-1", "62-1", "68-1", "71-1", "73-1"]
SEQ_VIEW2 = ["26-2", "31-2", "34-2", "48-2", "52-2", "55-2", "56-2", "57-2", "59-2", "61-2", "62-2", "68-2", "71-2", "73-2"]


def collect_txt_files(test_dir: str):
    files = []
    for name in sorted(os.listdir(test_dir)):
        if name.endswith(".txt"):
            files.append(name)
    return files


def compute_metrics(gt_file: str, ts_file: str):
    metrics = list(mm.metrics.motchallenge_metrics)
    gt = mm.io.loadtxt(gt_file, min_confidence=1)
    ts = mm.io.loadtxt(ts_file)
    acc = mm.utils.compare_to_groundtruth(gt, ts, "iou", distth=0.5)
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=metrics, name=os.path.splitext(os.path.basename(ts_file))[0])
    return mh, summary


def main():
    parser = ArgumentParser(description="Evaluate MDMT MOT txt results and summarize A/B view metrics.")
    parser.add_argument("--test_file_dir", required=True, help="Directory containing result txt files.")
    parser.add_argument(
        "--gt_file_dir",
        default="./demo/txt/gt_true",
        help="Directory containing GT txt files.",
    )
    parser.add_argument(
        "--summary_json",
        default="",
        help="Optional path to save a json summary.",
    )
    args = parser.parse_args()

    result_rows = []
    a_idf1 = []
    b_idf1 = []
    a_mota = []
    b_mota = []

    for name in collect_txt_files(args.test_file_dir):
        seq = os.path.splitext(name)[0]
        gt_file = os.path.join(args.gt_file_dir, name)
        ts_file = os.path.join(args.test_file_dir, name)
        if not os.path.isfile(gt_file):
            print(f"[txt-eval][skip] missing_gt={gt_file}")
            continue

        mh, summary = compute_metrics(gt_file, ts_file)
        idf1 = float(summary["idf1"])
        mota = float(summary["mota"])
        result_rows.append({"sequence": seq, "idf1": idf1, "mota": mota})

        if seq in SEQ_VIEW1:
            a_idf1.append(idf1)
            a_mota.append(mota)
        elif seq in SEQ_VIEW2:
            b_idf1.append(idf1)
            b_mota.append(mota)

        print(f"[txt-eval] sequence={seq}")
        print(mm.io.render_summary(summary, formatters=mh.formatters, namemap=mm.io.motchallenge_metric_names))

    avg_idf1 = (sum(a_idf1) + sum(b_idf1)) / max(1, (len(a_idf1) + len(b_idf1)))
    avg_mota = (sum(a_mota) + sum(b_mota)) / max(1, (len(a_mota) + len(b_mota)))
    A_idf1 = sum(a_idf1) / max(1, len(a_idf1))
    B_idf1 = sum(b_idf1) / max(1, len(b_idf1))
    A_mota = sum(a_mota) / max(1, len(a_mota))
    B_mota = sum(b_mota) / max(1, len(b_mota))

    print(f"avg idf1: {avg_idf1}")
    print(f"avg mota: {avg_mota}")
    print(f"A idf1: {A_idf1}")
    print(f"B idf1: {B_idf1}")
    print(f"A mota: {A_mota}")
    print(f"B mota: {B_mota}")

    if args.summary_json:
        os.makedirs(os.path.dirname(args.summary_json), exist_ok=True)
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "per_sequence": result_rows,
                    "avg_idf1": avg_idf1,
                    "avg_mota": avg_mota,
                    "A_idf1": A_idf1,
                    "B_idf1": B_idf1,
                    "A_mota": A_mota,
                    "B_mota": B_mota,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[txt-eval] summary_json={args.summary_json}")


if __name__ == "__main__":
    main()

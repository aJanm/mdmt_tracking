from __future__ import annotations

import json
import os
from argparse import ArgumentParser


def iter_json_files(input_dir: str):
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".json"):
            continue
        yield name, os.path.join(input_dir, name)


def frame_index_from_key(key: str) -> int:
    if "=" in key:
        return int(key.split("=")[-1])
    return int(key)


def convert_one_json(json_path: str, out_txt_path: str) -> int:
    with open(json_path, "r", encoding="utf-8") as f:
        frame_dict = json.load(f)

    rows = []
    for key, values in frame_dict.items():
        frame_idx = frame_index_from_key(key)
        for value in values:
            if len(value) < 5:
                continue
            track_id = int(value[0])
            x1 = float(value[1])
            y1 = float(value[2])
            x2 = float(value[3])
            y2 = float(value[4])
            rows.append(
                (
                    frame_idx,
                    track_id,
                    x1,
                    y1,
                    x2 - x1,
                    y2 - y1,
                    1,
                    1,
                    1,
                )
            )

    rows.sort(key=lambda x: (x[0], x[1]))
    os.makedirs(os.path.dirname(out_txt_path), exist_ok=True)
    with open(out_txt_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(
                "{},{},{:.6f},{:.6f},{:.6f},{:.6f},{},{},{}\n".format(
                    row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8]
                )
            )
    return len(rows)


def main():
    parser = ArgumentParser(description="Convert MDMT json tracking outputs to MOT txt format.")
    parser.add_argument("--sequences_result", required=True, help="Directory containing per-sequence json files.")
    parser.add_argument("--output_dir", required=True, help="Directory to save converted MOT txt files.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    converted = 0
    total_rows = 0
    for name, json_path in iter_json_files(args.sequences_result):
        seq_name = os.path.splitext(name)[0]
        out_txt_path = os.path.join(args.output_dir, f"{seq_name}.txt")
        row_count = convert_one_json(json_path, out_txt_path)
        converted += 1
        total_rows += row_count
        print(f"[json2txt] {name} -> {out_txt_path} ({row_count} rows)")

    print(f"[json2txt] converted_files={converted}")
    print(f"[json2txt] total_rows={total_rows}")
    print(f"[json2txt] output_dir={args.output_dir}")


if __name__ == "__main__":
    main()

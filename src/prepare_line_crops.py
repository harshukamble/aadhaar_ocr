# src/prepare_line_crops.py
#!/usr/bin/env python3
import os, json, csv, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "trocr_lines"
OUT.mkdir(parents=True, exist_ok=True)

def gather_labels(label_dirs):
    rows = []
    for ld in label_dirs:
        labels_path = DATA / ld / "labels"
        images_path = DATA / ld / "images"
        if not labels_path.exists():
            continue
        for j in labels_path.glob("*.json"):
            with open(j, 'r', encoding='utf-8') as f:
                obj = json.load(f)
            img = obj.get("image")
            fields = obj.get("fields", {})
            # we will include several types of line transcriptions
            # Name, Aadhaar, Mobile, DOB, Address (address may be multi-line)
            candidates = []
            if fields.get("Name"):
                candidates.append(fields["Name"].get("value"))
            if fields.get("Aadhaar"):
                candidates.append(fields["Aadhaar"].get("value"))
            if fields.get("Mobile"):
                candidates.append(fields["Mobile"].get("value"))
            if fields.get("DOB"):
                candidates.append(fields["DOB"].get("value"))
            if fields.get("Address"):
                candidates.append(fields["Address"].get("value"))
            for t in candidates:
                if not t: continue
                rows.append({"image_path": str(images_path / img), "transcription": t})
    return rows

if __name__ == "__main__":
    # label dir names to include (synthetic + real)
    label_dirs = ["synthetic_data", "real_labels"]
    rows = gather_labels(label_dirs)
    random.shuffle(rows)
    n = len(rows)
    val_n = max(500, int(0.05 * n))  # keep ~5% or at least 500 for val
    train = rows[val_n:]
    val = rows[:val_n]
    train_csv = OUT / "train.csv"
    val_csv = OUT / "val.csv"
    with open(train_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=["image_path","transcription"])
        w.writeheader()
        w.writerows(train)
    with open(val_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=["image_path","transcription"])
        w.writeheader()
        w.writerows(val)
    print(f"Wrote {len(train)} train / {len(val)} val samples to {OUT}")

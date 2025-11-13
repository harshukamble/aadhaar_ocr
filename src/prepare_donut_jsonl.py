# src/prepare_donut_jsonl.py
#!/usr/bin/env python3
import os, json, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_TRAIN = DATA / "donut_train.jsonl"
OUT_VAL = DATA / "donut_val.jsonl"

def gather(label_dirs):
    rows = []
    for ld in label_dirs:
        labels_path = DATA / ld / "labels"
        images_path = DATA / ld / "images"
        if not labels_path.exists():
            continue
        for j in labels_path.glob("*.json"):
            obj = json.load(open(j, 'r', encoding='utf-8'))
            img = obj.get("image")
            fields = obj.get("fields", {})
            # normalize minimal fields if present
            doc = {}
            for k in ["Name","DOB","Aadhaar","Mobile","Gender","Address"]:
                v = fields.get(k, {}).get("value")
                if v:
                    doc[k] = v
            if not doc:
                continue
            rows.append({"image": str(images_path / img), "target": json.dumps(doc, ensure_ascii=False)})
    return rows

if __name__ == "__main__":
    label_dirs = ["synthetic_data", "real_labels"]
    rows = gather(label_dirs)
    random.shuffle(rows)
    n = len(rows)
    val_n = max(500, int(0.05*n))
    train = rows[val_n:]
    val = rows[:val_n]
    with open(OUT_TRAIN, 'w', encoding='utf-8') as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_VAL, 'w', encoding='utf-8') as f:
        for r in val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("Wrote", len(train), "train and", len(val), "val samples for Donut")

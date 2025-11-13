\
#!/usr/bin/env python3
import json, os, sys
import Levenshtein as lv
from validators import normalize_aadhaar, parse_dob, normalize_mobile

def evaluate(test_labels_dir, predictions_json):
    with open(predictions_json, 'r', encoding='utf-8') as f:
        preds = json.load(f)
    files = [f for f in os.listdir(test_labels_dir) if f.endswith('.json')]
    results = {"aadhaar_exact":0, "aadhaar_total":0,
               "mobile_exact":0, "mobile_total":0,
               "dob_exact":0, "dob_total":0,
               "name_cer_sum":0.0, "name_count":0}
    for fn in files:
        gt = json.load(open(os.path.join(test_labels_dir, fn), 'r', encoding='utf-8'))
        img = gt.get("image")
        pred = preds.get(img, {})
        gt_a = normalize_aadhaar(gt['fields'].get('Aadhaar'))
        pr_a = normalize_aadhaar(pred.get('Aadhaar'))
        results['aadhaar_total'] += 1
        if gt_a and pr_a and gt_a == pr_a:
            results['aadhaar_exact'] += 1
        gt_m = normalize_mobile(gt['fields'].get('Mobile'))
        pr_m = normalize_mobile(pred.get('Mobile'))
        results['mobile_total'] += 1
        if gt_m and pr_m and gt_m == pr_m:
            results['mobile_exact'] += 1
        gt_d = parse_dob(gt['fields'].get('DOB'))
        pr_d = parse_dob(pred.get('DOB'))
        results['dob_total'] += 1
        if gt_d and pr_d and gt_d == pr_d:
            results['dob_exact'] += 1
        gt_name = gt['fields'].get('Name','').strip().lower()
        pr_name = pred.get('Name','').strip().lower()
        results['name_cer_sum'] += lv.distance(gt_name, pr_name)
        results['name_count'] += max(1, len(gt_name))
    aadhaar_acc = results['aadhaar_exact'] / max(1, results['aadhaar_total'])
    mobile_acc = results['mobile_exact'] / max(1, results['mobile_total'])
    dob_acc = results['dob_exact'] / max(1, results['dob_total'])
    name_cer = results['name_cer_sum'] / max(1, results['name_count'])
    print("Aadhaar exact match:", aadhaar_acc)
    print("Mobile exact match:", mobile_acc)
    print("DOB exact match:", dob_acc)
    print("Name CER:", name_cer)

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python evaluate_fields.py path/to/test_labels_dir predictions.json")
    else:
        evaluate(sys.argv[1], sys.argv[2])

\
#!/usr/bin/env python3
import os, json, re, sys
from preprocess_utils import preprocess_for_ocr
from validators import normalize_aadhaar, format_aadhaar, normalize_mobile, parse_dob, normalize_gender
import easyocr

READER = easyocr.Reader(['en','hi'], gpu=False)

def easyocr_extract(enhanced_img):
    try:
        raw = READER.readtext(enhanced_img)
        lines = []
        for bbox, text, prob in raw:
            xs = [p[0] for p in bbox]; ys = [p[1] for p in bbox]
            lines.append({'text': text.strip(), 'p': float(prob),
                          'x': (min(xs)+max(xs))/2, 'y': (min(ys)+max(ys))/2,
                          'area': (max(xs)-min(xs))*(max(ys)-min(ys))})
        lines.sort(key=lambda l: l['y'])
        return lines
    except Exception as e:
        print("EasyOCR error:", e)
        return []

def simple_rule_extract(lines):
    text_blob = " ".join([l['text'] for l in lines])
    aad = None
    m = re.search(r'(\d{4}\s*\d{4}\s*\d{4})', text_blob)
    if m:
        aad = re.sub(r'\D','',m.group(1))
    mm = re.search(r'(?:\+91[-\s]?|0)?([6-9]\d{9})', text_blob)
    mobile = mm.group(1) if mm else None
    dob_m = re.search(r'(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{4})', text_blob)
    dob = dob_m.group(1) if dob_m else None
    name = None
    for l in lines:
        t = l['text']
        if not any(ch.isdigit() for ch in t) and len(t.split())<=6 and len(t.strip())>3:
            name = t
            break
    gender = None
    if re.search(r'\b(MALE|FEMALE|TRANSGENDER|M|F)\b', text_blob, re.I):
        g = re.search(r'\b(MALE|FEMALE|TRANSGENDER|M|F)\b', text_blob, re.I).group(1)
        gender = normalize_gender(g)
    return {'Name': name, 'DOB': dob, 'Aadhaar': aad, 'Mobile': mobile, 'Gender': gender, 'Address': None}

def ensemble_and_validate(easy_out, donut_out=None, recognizer_out=None):
    result = {}
    easy_fields = simple_rule_extract(easy_out)
    def pick(field):
        candidates = []
        if donut_out and donut_out.get(field):
            candidates.append(('donut', donut_out.get(field), 0.92))
        if recognizer_out and recognizer_out.get(field):
            candidates.append(('recognizer', recognizer_out.get(field), 0.88))
        if easy_fields.get(field):
            candidates.append(('easyocr', easy_fields.get(field), 0.6))
        for src, val, conf in candidates:
            if not val: continue
            if field == 'Aadhaar':
                n = normalize_aadhaar(val)
                if n:
                    return n, conf, src
            if field == 'Mobile':
                n = normalize_mobile(val)
                if n:
                    return n, conf, src
            if field == 'DOB':
                n = parse_dob(val)
                if n:
                    return n, conf, src
            if field == 'Gender':
                n = normalize_gender(val)
                if n:
                    return n, conf, src
            return val, conf, src
        return None, 0.0, None

    for f in ['Name','DOB','Aadhaar','Mobile','Gender','Address']:
        value, conf, src = pick(f)
        result[f] = {'value': format_aadhaar(value) if f=='Aadhaar' and value else value,
                     'confidence': conf, 'source': src}
    return result

def process_image(path, donut_infer_func=None, recognizer_infer_func=None):
    enhanced, gray, th = preprocess_for_ocr(path)
    easy_lines = easyocr_extract(enhanced)
    donut_out = donut_infer_func(enhanced) if donut_infer_func else None
    recognizer_out = recognizer_infer_func(enhanced) if recognizer_infer_func else None
    final = ensemble_and_validate(easy_lines, donut_out=donut_out, recognizer_out=recognizer_out)
    return final

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python inference_pipeline.py path/to/image.jpg')
        sys.exit(1)
    out = process_image(sys.argv[1])
    print(json.dumps(out, indent=2))

\
#!/usr/bin/env python3
import easyocr, json, sys
from preprocess_utils import preprocess_for_ocr
READER = easyocr.Reader(['en','hi'], gpu=False)

def run_easyocr(path):
    enhanced, gray, th = preprocess_for_ocr(path)
    out = READER.readtext(enhanced)
    lines = []
    for bbox, text, prob in out:
        lines.append({'text': text, 'prob': float(prob), 'bbox': bbox})
    return lines

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python easyocr_runner.py path/to/image.jpg")
        sys.exit(1)
    print(json.dumps(run_easyocr(sys.argv[1]), indent=2, ensure_ascii=False))

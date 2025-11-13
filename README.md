\
# Aadhaar OCR Robust Framework

This repository contains a complete framework to build a high-accuracy Aadhaar card OCR and field-extraction pipeline.
It includes synthetic data generator, preprocessing, validators, inference ensemble, evaluation, and training script templates for TrOCR and Donut-style end-to-end models.

**Important:** Aadhaar data is sensitive. Ensure you have legal permission to process these images and secure them (encryption, access control).

---
## Quick Start (recommended order)

1. Create Python virtual environment and install dependencies:
   ```bash
   python -m venv ocrenv
   source ocrenv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. Generate synthetic training data (fast):
   ```bash
   python src/synthetic_aadhaar_generator.py
   ```
   This creates `data/synthetic_data/images` and `data/synthetic_data/labels`.

3. Preprocess and debug a real image (inspect outputs):
   ```bash
   python -m src.preprocess_utils path/to/real_image.jpg
   ```
   This will save `debug_enhanced.jpg`, `debug_gray.jpg`, `debug_th.jpg` into the current working directory.

4. Run easy-OCR baseline inference on one image:
   ```bash
   python src/inference_pipeline.py path/to/real_image.jpg
   ```

5. Prepare and label real data:
   - Put real images in `data/real_images/` and create per-image JSON ground-truth files in `data/real_labels/train/` and a held-out test `data/real_labels/test/` (500 images recommended).

6. Prepare line crops for recognizer training (use labeled data + synthetic data).

7. Train TrOCR recognizer (see `src/train_trocr.py`) — after training plug the recognizer into `src/inference_pipeline.py`.

8. Train Donut end-to-end (see `src/train_donut.py`) and plug Donut inference wrapper into the inference pipeline.

9. Evaluate using `src/evaluate_fields.py` and iterate with active learning (label low-confidence failures and retrain).

---
## Project layout

```
aadhaar_ocr/
├─ data/
│  ├─ real_images/
│  ├─ real_labels/
│  └─ synthetic_data/
│     ├─ images/
│     └─ labels/
├─ src/
│  ├─ synthetic_aadhaar_generator.py
│  ├─ preprocess_utils.py
│  ├─ validators.py
│  ├─ inference_pipeline.py
│  ├─ evaluate_fields.py
│  ├─ easyocr_runner.py
│  ├─ train_trocr.py
│  └─ train_donut.py
├─ experiments/
└─ requirements.txt
```

---
## Notes and tips
* Start with TrOCR training (improves raw text transcription especially digits) then Donut end-to-end for layout-aware extraction.
* Use heavy augmentations and synthetic data to cover grayscale, rotated, blurred, and low-light images.
* Always keep a held-out test set (500 images) and measure Aadhaar exact-match, DOB exact-match, mobile exact-match, and name CER.
* Use human-in-the-loop for low-confidence items and continuously add corrected samples to training data.

If you want, I can next run the training/data-conversion scripts on your machine (if you provide compute) or help adapt these templates to your dataset structure.

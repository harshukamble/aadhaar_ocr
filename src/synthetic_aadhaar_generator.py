\
#!/usr/bin/env python3
# Synthetic Aadhaar data generator (images + per-image JSON labels)
import os, json, random
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from faker import Faker
from pathlib import Path

fake = Faker("en_IN")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "synthetic_data"
IMAGES_DIR = OUT_DIR / "images"
LABELS_DIR = OUT_DIR / "labels"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

# Optional: point to local .ttf fonts if available
FONT_PATHS = [
    "./fonts/Roboto-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
]
FONTS = [p for p in FONT_PATHS if Path(p).exists()]
DEFAULT_FONT = FONTS[0] if FONTS else None

def random_aadhaar():
    n = ''.join(str(random.randint(0,9)) for _ in range(12))
    return ' '.join([n[i:i+4] for i in range(0, 12, 4)]), n

def random_mobile():
    return str(random.choice([9,8,7,6])) + ''.join(str(random.randint(0,9)) for _ in range(9))

def draw_field(draw, text, xy, font, max_width=None):
    if not font:
        draw.text(xy, text, fill=(0,0,0))
        return
    if max_width:
        words = text.split()
        line = ""
        y = xy[1]
        for w in words:
            test_line = (line + " " + w).strip()
            width = draw.textsize(test_line, font=font)[0]
            if width > max_width and line:
                draw.text((xy[0], y), line, font=font, fill=(0,0,0))
                y += font.getsize(line)[1] + 2
                line = w
            else:
                line = test_line
        if line:
            draw.text((xy[0], y), line, font=font, fill=(0,0,0))
        return
    draw.text(xy, text, font=font, fill=(0,0,0))

def make_synthetic_sample(idx):
    base_w, base_h = 1240, 780
    base = Image.new("RGB", (base_w, base_h), (255,255,255))
    draw = ImageDraw.Draw(base)
    font_large = ImageFont.truetype(DEFAULT_FONT, 36) if DEFAULT_FONT else None
    font_med = ImageFont.truetype(DEFAULT_FONT, 28) if DEFAULT_FONT else None
    font_small = ImageFont.truetype(DEFAULT_FONT, 20) if DEFAULT_FONT else None

    name = fake.name().upper()
    dob = fake.date_of_birth(minimum_age=18, maximum_age=80).strftime("%d-%m-%Y")
    aadhaar_spacing, aadhaar_digits = random_aadhaar()
    mobile = random_mobile()
    address = fake.address().replace("\\n", ", ")

    mx = random.randint(-12,12)
    positions = {
        "Name": (120+mx, 150 + random.randint(-10,10)),
        "DOB": (120+mx, 200 + random.randint(-10,10)),
        "Aadhaar": (120+mx, 250 + random.randint(-10,10)),
        "Mobile": (120+mx, 300 + random.randint(-10,10)),
        "Address": (120+mx, 350 + random.randint(-10,10)),
    }

    draw_field(draw, "Name: " + name, positions["Name"], font_med)
    draw_field(draw, "DOB: " + dob, positions["DOB"], font_med)
    draw_field(draw, "Aadhaar: " + aadhaar_spacing, positions["Aadhaar"], font_large)
    draw_field(draw, "Mobile: " + mobile, positions["Mobile"], font_med)
    draw_field(draw, "Address: " + address, positions["Address"], font_small, max_width=900)

    if random.random() < 0.35:
        angle = random.uniform(-6,6)
        base = base.rotate(angle, expand=True, fillcolor=(255,255,255))
    if random.random() < 0.35:
        base = base.filter(ImageFilter.GaussianBlur(radius=random.uniform(0,1.5)))

    fname = f"synthetic_{idx:06d}.jpg"
    img_path = IMAGES_DIR / fname
    label_path = LABELS_DIR / (fname.replace(".jpg", ".json"))
    base.save(img_path, quality=random.randint(70,95))

    label = {
        "image": fname,
        "fields": {
            "Name": {"value": name},
            "DOB": {"value": dob},
            "Aadhaar": {"value": aadhaar_digits},
            "Mobile": {"value": mobile},
            "Address": {"value": address}
        }
    }
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump(label, f, ensure_ascii=False, indent=2)

def generate(n=2000):
    for i in range(n):
        make_synthetic_sample(i)
    print("Done. Images in:", IMAGES_DIR, "Labels in:", LABELS_DIR)

if __name__ == "__main__":
    generate(n=2000)

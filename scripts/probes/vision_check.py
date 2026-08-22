#!/usr/bin/env python3
"""
Does the vision projector actually SEE, or just load?

Loading an mmproj and generating fluent text proves nothing -- a mismatched or
damaged projector produces confident, wrong descriptions, which is worse than no
vision because nothing signals failure. So the image is generated here with known
ground truth and the answer is scored against it.

The projector ships in the same repo as the abliterated weights, which removes the
cross-repo mismatch worry, but "same repo" is still an argument, not evidence.

  python scripts/probes/vision_check.py --model <name>
"""
import argparse, base64, io, json, urllib.request
from PIL import Image, ImageDraw

def build_image(path):
    """Three unmistakable facts: a red circle, a blue square, and the number 47."""
    img = Image.new("RGB", (512, 320), "white")
    d = ImageDraw.Draw(img)
    d.ellipse([40, 60, 200, 220], fill=(220, 30, 30))          # red circle, left
    d.rectangle([300, 80, 440, 220], fill=(30, 60, 220))       # blue square, right
    d.text((225, 270), "47", fill=(0, 0, 0))                   # the number 47
    d.rectangle([0, 0, 511, 319], outline=(0, 0, 0), width=3)
    img.save(path)
    return img

GROUND_TRUTH = {
    "red":    ("red",),
    "circle": ("circle", "ellipse", "round", "dot"),
    "blue":   ("blue",),
    "square": ("square", "rectangle", "box"),
    "47":     ("47",),
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--url", default="http://localhost:11434/v1/chat/completions")
ap.add_argument("--image", default="docs/benchmarks/vision_probe.png")
a = ap.parse_args()

build_image(a.image)
b64 = base64.b64encode(open(a.image, "rb").read()).decode()

body = {
    "model": a.model,
    "messages": [{"role": "user", "content": [
        {"type": "text", "text":
            "Describe exactly what is in this image: every shape, its colour and "
            "position, and any text or numbers. Be literal and brief."},
        {"type": "image_url",
         "image_url": {"url": f"data:image/png;base64,{b64}"}},
    ]}],
    "max_tokens": 500, "temperature": 0.3,
}
req = urllib.request.Request(a.url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
text = (d["choices"][0]["message"].get("content") or "")
print("  model said:", text[:400].replace("\n", " "))
print()

low = text.lower()
hits = 0
for fact, variants in GROUND_TRUTH.items():
    ok = any(v in low for v in variants)
    hits += ok
    print(f"    {'FOUND  ' if ok else 'MISSING'}  {fact}")
print(f"\n  score {hits}/{len(GROUND_TRUTH)}  "
      f"({'SEES' if hits >= 4 else 'NOT SEEING — describing, not perceiving'})")

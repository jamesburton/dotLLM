"""Synthetic test images for the Muse Glimmer vision parity tests (no photos, no people). usage: python -I gen_images.py outdir
Writes <name>.png and <name>.ppm (identical pixels)."""
import os, sys, math
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def save(img, name):
    img = img.convert("RGB")
    img.save(f"{out}/{name}.png")
    with open(f"{out}/{name}.ppm", "wb") as f:
        f.write(f"P6\n{img.width} {img.height}\n255\n".encode())
        f.write(img.tobytes())

# 1. text in a non-square image (896x504: 64x36 patches -> two window columns, a short bottom window row)
img = Image.new("RGB", (896, 504), (250, 245, 230))
d = ImageDraw.Draw(img)
big = ImageFont.load_default(size=96)
mid = ImageFont.load_default(size=48)
d.rectangle([20, 20, 875, 483], outline=(30, 30, 120), width=6)
d.text((60, 70), "OPEN 24/7", fill=(180, 20, 20), font=big)
d.text((60, 220), "Coffee and tea", fill=(20, 20, 20), font=mid)
d.text((60, 310), "Room 4217, Level 3", fill=(20, 90, 20), font=mid)
save(img, "text896x504")

# 2. shapes, non-square, not a multiple of 28 (640x480)
img = Image.new("RGB", (640, 480), (255, 255, 255))
d = ImageDraw.Draw(img)
d.ellipse([60, 60, 260, 260], fill=(220, 30, 30))
d.rectangle([340, 80, 560, 240], fill=(30, 60, 220))
d.polygon([(150, 440), (300, 300), (450, 440)], fill=(30, 170, 60))
d.line([(20, 20), (620, 460)], fill=(0, 0, 0), width=5)
save(img, "shapes640x480")

# 3. small square (336x336 = 24x24 patches, one window), a smooth gradient with a bright disc
img = Image.new("RGB", (336, 336))
px = img.load()
for y in range(336):
    for x in range(336):
        px[x, y] = (int(255 * x / 335), int(255 * y / 335), 128)
d = ImageDraw.Draw(img)
d.ellipse([110, 110, 230, 230], fill=(255, 255, 0))
save(img, "gradient336")

# 4. odd size, tall (350x700: grid is resized to a multiple of 28; exercises the Lanczos downscale)
img = Image.new("RGB", (350, 700), (20, 20, 40))
d = ImageDraw.Draw(img)
for i in range(8):
    c = (int(255 * i / 7), 255 - int(255 * i / 7), 200)
    d.rectangle([20, 20 + i * 80, 330, 80 + i * 80], fill=c)
d.text((40, 300), "A B C", fill=(0, 0, 0), font=ImageFont.load_default(size=80))
save(img, "bands350x700")

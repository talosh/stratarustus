#!/usr/bin/env python3
"""V1: the synthetic pictures of bench/serve/vision_test.py (needs Pillow and DejaVuSans).

    python3 bench/serve/make_vision_images.py DIR

quadrants.png: 512x512, red / green / blue / yellow clockwise from top-left (catches swapped M-RoPE h / w);
ocr.png and ocr2.png: 800x300 invoices of the same size (the same picture-token grid: only the picture's key tells
them apart). zidane.jpg (two men) and webcam.jpg (a C615 frame through ikuri's /frame) are added by hand.
"""
import sys
from PIL import Image, ImageDraw, ImageFont

d = sys.argv[1]
im = Image.new("RGB", (512, 512))
dr = ImageDraw.Draw(im)
for x, y, c in [(0, 0, "red"), (256, 0, "green"), (0, 256, "blue"), (256, 256, "yellow")]:
    dr.rectangle([x, y, x + 255, y + 255], fill=c)
im.save(f"{d}/quadrants.png")
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 44)
for name, lines in (("ocr", ("INVOICE 4471-B", "Total due: 318.25 EUR", "Pay by 2026-12-31")),
                    ("ocr2", ("INVOICE 9902-K", "Total due: 742.60 EUR", "Pay by 2027-01-15"))):
    im = Image.new("RGB", (800, 300), "white")
    dr = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        dr.text((30, 40 + 80 * i), t, fill="black", font=font)
    im.save(f"{d}/{name}.png")

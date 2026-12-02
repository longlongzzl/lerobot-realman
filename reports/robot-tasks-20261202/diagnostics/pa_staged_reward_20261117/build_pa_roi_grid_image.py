"""Overlay measured object pixels and predicted ROI on the original training camera."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

artifacts = Path(sys.argv[1])
data = json.loads((artifacts / "ROI_RESULT.json").read_text())
z = np.load(artifacts / "ROI_TRACE.npz")
tiles = [x["tile"] for x in data["modes"]["original"]["lanes"] if not x["attempts"]]
assert len(tiles) == 6
tick = 80
rgb = z[f"original_{tick}_rgb"]
mask = z[f"original_{tick}_truth"]
bboxes = z["original_predicted_box"][tick]
coverage = z["original_base_cover"][tick]
font_dir = Path("/usr/share/fonts/truetype/dejavu")
font = ImageFont.truetype(str(font_dir / "DejaVuSans.ttf"), 15)
title_font = ImageFont.truetype(str(font_dir / "DejaVuSans-Bold.ttf"), 23)
width = 256
pad, gap, header, cell_label = 16, 10, 92, 34
canvas = Image.new("RGB", (2 * pad + 3 * width + 2 * gap, header + 2 * (width + cell_label) + gap + pad), "#101723")
draw = ImageDraw.Draw(canvas)
draw.text((pad, 12), "CP3062  /  Six scenes with no grasp attempt", font=title_font, fill="#f8fafc")
draw.text((pad, 48), "Training camera at control 80 (4.0 s)", font=font, fill="#cad5e3")
draw.text((pad, 69), "Cyan: object pixels", font=font, fill="#80f8e2")
draw.text((pad + 181, 69), "Red: predicted object box", font=font, fill="#ff8a86")
for col_idx, tile in enumerate(tiles):
    lane = tile - 1
    left = pad + (col_idx % 3) * (width + gap)
    top = header + (col_idx // 3) * (width + cell_label + gap)
    box = bboxes[lane].tolist()
    pixels = rgb[lane].copy()
    pixels[mask[lane]] = np.round(.56 * pixels[mask[lane]] + .44 * np.array([56, 249, 223])).astype(np.uint8)
    picture = Image.fromarray(pixels).resize((width, width), Image.Resampling.NEAREST)
    canvas.paste(picture, (left, top))
    y0, x0, y1, x1 = box
    if x1 > x0 and y1 > y0:
        draw.rectangle((left + x0 * 2, top + y0 * 2, left + x1 * 2 - 1, top + y1 * 2 - 1),
                       outline="#ff6967", width=2)
    draw.rectangle((left, top + width, left + width - 1, top + width + cell_label - 1), fill="#1d2a3c")
    draw.text((left + 8, top + width + 8), f"{tile:02d}  |  Object in main crop {coverage[lane]:.0%}",
              font=font, fill="#e2e8f0")
canvas.save(artifacts / "CP3062_six_no_attempt_ROI.png")


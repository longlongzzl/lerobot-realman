"""Assemble synchronized side-view clips and attach measurements from the recorded frame."""
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def write_section(writer, folder, title, filenames, titles, records):
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    title_font = ImageFont.truetype(font_path, 25)
    label_font = ImageFont.truetype(font_path, 19)
    obs_font = ImageFont.truetype(font_path, 17)
    sources = [cv2.VideoCapture(str(folder/name)) for name in filenames]
    try:
        lengths = [int(s.get(cv2.CAP_PROP_FRAME_COUNT)) for s in sources]
        assert len(set(lengths)) == 1 and lengths[0] > 0
        assert all(abs(s.get(cv2.CAP_PROP_FPS)-4) < .001 for s in sources)
        assert all(len(x) == lengths[0] for x in records)
        cell_width = 1056 // len(sources)
        for i in range(lengths[0]):
            page = Image.new('RGB', (1056, 408), (20, 24, 29))
            draw = ImageDraw.Draw(page)
            draw.text((14, 6), title, font=title_font, fill='white')
            draw.text((888, 9), f'{(i*5+1)/20:.2f} 秒', font=label_font, fill='white')
            for j, (source, caption, obs) in enumerate(zip(sources, titles, records)):
                ok, pixels = source.read()
                assert ok
                x = j*cell_width
                draw.text((x+12, 48), caption, font=label_font, fill=(190, 215, 228))
                frame = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
                frame = frame.resize((350, 250), Image.Resampling.LANCZOS)
                page.paste(frame, (x+(cell_width-350)//2, 80))
                first, second = obs[i]
                draw.text((x+12, 339), first, font=obs_font, fill='white')
                draw.text((x+12, 368), second, font=obs_font, fill='white')
            writer.append_data(np.asarray(page))
    finally:
        for source in sources:
            source.release()


def main(folder):
    with (folder/'matched_trace.json').open(encoding='utf-8') as f:
        natural = json.load(f)
    modes = ['v44_delta', 'trained_absolute', 'trained_delta']
    records = []
    for name in modes:
        records.append([
            (f"累计抓住  {'是' if t['grasped'] else '否'}      抽屉开度  {t['extension_mm']:.0f} mm",
             f"柜体最大位移  {t['base_mm']:.1f} mm") for t in natural[name]
        ])
    filename = folder/'V44_自由柜_同起点抓取与归位对照.mp4'
    with imageio.get_writer(filename, fps=4, codec='libx264', macro_block_size=None, ffmpeg_params=['-threads', '1']) as writer:
        write_section(writer, folder, '自然起点 · 同一柜体位置与初始机械臂姿态',
                      ['matched_'+m+'.mp4' for m in modes],
                      ['原 V44 · 实测角增量', '微调 · 绝对夹爪', '微调 · 实测角增量'], records)
        tails = ['absolute', 'current_delta']
        records = []
        for mode in tails:
            with np.load(folder/f'tail_{mode}.npz') as z:
                lane = int(np.flatnonzero(z['valid'])[0])
                c = z['columns'].tolist()
                rows = z['history'][::5,lane]
                records.append([
                    (f"最大关节误差  {r[c.index('home_error')]:.2f} rad      归位容差  0.15 rad",
                     f"夹爪间距  {r[c.index('gap')]*1000:.0f} mm      离柄后滑轨最大变化  {r[c.index('rail_slide')]*1000:.1f} mm")
                    for r in rows
                ])
        write_section(writer, folder, '已松爪离柄起点 · 同一姿态开始自主归位',
                      [f'tail_{m}_matched.mp4' for m in tails], ['微调 · 绝对夹爪', '微调 · 实测角增量'], records)
    print(filename)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())

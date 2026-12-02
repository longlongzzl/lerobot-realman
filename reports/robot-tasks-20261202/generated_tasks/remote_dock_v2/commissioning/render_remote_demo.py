"""Capture the native simulator cameras and encode a short MP4."""
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import sapien
from scipy.spatial.transform import Rotation


WIDTH, HEIGHT, FPS = 960, 540, 25
FONT_ROOT = Path('C:/Windows/Fonts')
PHASES = {
    'ready':'起始位置', 'approach':'靠近遥控器', 'grasp':'双指夹取',
    'lift':'抬起离桌', 'turn':'转正遥控器', 'above_dock':'移到收纳座上方',
    'insert':'放入宽口收纳座', 'release':'松手', 'withdraw':'撤回夹爪', 'hold':'遥控器留在座中'
}


def view(scene, name, eye, target, fovy):
    p = np.asarray(eye, dtype=np.float32)
    forward = np.asarray(target) - p
    forward /= np.linalg.norm(forward)
    left = np.cross([0,0,1],forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward,left)
    basis = np.column_stack((forward,left,up))
    q = Rotation.from_matrix(basis).as_quat(scalar_first=True)
    cam = scene.add_camera(name, width=WIDTH,height=HEIGHT,fovy=fovy, near=.012,far=8.)
    cam.entity.pose = sapien.Pose(p,q)
    return cam


class Record:
    def __init__(self, scene, output, holder, source, system='RM75  ·  脚本仿真'):
        self.scene = scene
        self.full = view(scene,'table_view',[.945,-.535,.493],[.273,.010,.128],.54)
        self.closeup = view(scene,'dock_view',[holder[0]-.270,holder[1]-.216,.244],[*holder,.067],.51)
        self.system = system
        self.hold_start = None
        self.frames = 0
        self.title = ImageFont.truetype(str(FONT_ROOT/'msyhbd.ttc'),29)
        self.label = ImageFont.truetype(str(FONT_ROOT/'msyh.ttc'),20)
        self.small = ImageFont.truetype(str(FONT_ROOT/'msyh.ttc'),15)
        command = [imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-n',
                   '-f','rawvideo','-pixel_format','rgb24','-video_size',f'{WIDTH}x{HEIGHT}',
                   '-framerate',str(FPS),'-i','pipe:0','-an','-c:v','libx264',
                   '-pix_fmt','yuv420p','-crf','20','-movflags','+faststart',str(output)]
        self.encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                                        stdout=subprocess.DEVNULL)

    def frame(self, phase, time):
        self.scene.update_render()
        if phase == 'hold':
            if self.hold_start is None:
                self.hold_start = time
            camera = self.closeup if time-self.hold_start >= .35 else self.full
        else:
            camera = self.full
        camera.take_picture()
        rgba = camera.get_picture('Color')
        pixels = (rgba[..., :3] * 255).clip(0,255).astype(np.uint8)
        pic = Image.fromarray(pixels)
        lay = Image.new('RGBA', pic.size)
        draw = ImageDraw.Draw(lay)
        draw.rounded_rectangle((24,22,220,94),radius=13,fill=(15,25,30,222))
        draw.text((40,32),'遥控器归位',font=self.title,fill=(245,250,247,255))
        draw.text((41,69),self.system,font=self.small,fill=(177,211,204,255))
        label = PHASES[phase]
        bounds = draw.textbbox((0,0),label,font=self.label)
        draw.rounded_rectangle((24,477,57+bounds[2],518),radius=11,fill=(15,25,30,224))
        draw.text((40,485),label,font=self.label,fill=(244,250,248,255))
        pic.paste(lay,(0,0),lay)
        self.encoder.stdin.write(pic.tobytes())
        self.frames += 1

    def close(self):
        self.encoder.stdin.close()
        stderr = self.encoder.stderr.read().decode(errors='replace')
        code = self.encoder.wait(timeout=45)
        if code:
            raise RuntimeError(stderr)
        if self.frames < 200:
            raise RuntimeError(f'Too few frames: {self.frames}')

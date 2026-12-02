from pathlib import Path
import zipfile,shutil,json,hashlib
import trimesh
import imageio_ffmpeg
from dock_assets import OUT

src=Path(__file__).resolve().parent
tmp=OUT.parents[1]/'tmp/remote_dock_v2'
publish=OUT/'outputs'
publish.mkdir(exist_ok=True)
with zipfile.ZipFile(publish/'遥控器与高底座_STL.zip','w',zipfile.ZIP_DEFLATED) as archive:
    for n,folder in [('remote_mm.stl',OUT),('dock_mm.stl',OUT),('打印说明.txt',src)]:
        archive.write(folder/n,n)
with zipfile.ZipFile(publish/'遥控器与高底座_STL.zip') as archive:
    assert archive.testzip() is None
    for n in ('remote_mm.stl','dock_mm.stl'):
        from io import BytesIO
        mesh=trimesh.load_mesh(BytesIO(archive.read(n)),file_type='stl')
        assert mesh.is_volume and mesh.body_count==1
        print(n,mesh.extents)
v=tmp/'remote_dock_v2.mp4'
assert json.loads((tmp/'remote_dock_v2.json').read_text())['success']
frames,seconds=imageio_ffmpeg.count_frames_and_secs(str(v))
assert frames==286 and abs(seconds-11.44)<.01
for p in (v,src/'归位任务.txt',OUT/'contact_reward_audit.json'):
    shutil.copy2(p,publish/p.name)
    assert hashlib.sha256(p.read_bytes()).digest()==hashlib.sha256((publish/p.name).read_bytes()).digest()
source=OUT/'commissioning'
source.mkdir(exist_ok=True)
for name in ('dock_assets.py','dock_trial.py','dock_ik.py','dock_reward.py','remote_return.py','render_remote_demo.py',
             'audit_dock_reward.py','env_methods.txt','build_dock_job.py','package_print.py','打印说明.txt','归位任务.txt'):
    shutil.copy2(src/name,source/name)
print(frames,seconds)

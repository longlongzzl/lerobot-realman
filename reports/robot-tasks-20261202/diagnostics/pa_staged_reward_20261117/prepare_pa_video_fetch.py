from pathlib import Path
r=Path.cwd();s=(r/'fetch_mixed_pa_video.py').read_text(encoding='utf8')
s=s.replace('PA_MIXED_START_TRAIN_VIEW_4X4_20261130','PA_MIXED_START_TRAIN_VIEW_4X4_20261201').replace('poll_mixed_video22_22.json','poll_pa_video_20261201_22.json').replace('PA_4177920_mixed_start_4x4.mp4','PA_8437760_mixed_start_4x4.mp4').replace('pa_current_video_20261130/mixed_native.mp4','pa_video_20261201/mixed_native.mp4').replace('pa_closed20_mixed_video_20261130_r1','pa_closed20_mixed_video_20261201_r1')
(r/'fetch_pa_video_20261201.py').write_text(s,encoding='utf8')

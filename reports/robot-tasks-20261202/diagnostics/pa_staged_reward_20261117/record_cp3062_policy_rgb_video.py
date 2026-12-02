"""Render all sixteen native lanes of one matched CP3062 evaluation."""
import hashlib
import json
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pa_grasp_training import classify_rollout
from pa_grasp_attempts import summarize

SEED = 300104
HORIZON = 320
TILE_WIDTH, TILE_HEIGHT, STRIP = 384, 384, 32
MARGIN, GAP, HEADER = 16, 8, 56
SIZE = (2 * MARGIN + 4 * TILE_WIDTH + 3 * GAP,
        HEADER + 4 * (TILE_HEIGHT + STRIP) + 3 * GAP + MARGIN)
FINAL_PAUSE_FRAMES = 30


def policy_rgb(observation):
    pixels=observation["rgb_0"].detach().cpu().numpy()
    assert pixels.shape==(16,128,128,3) and pixels.dtype==np.uint8,(pixels.shape,pixels.dtype)
    return pixels


def lane_label(case, tick, current_grasp, lifted, held):
    active = [a for a in case["attempts"] if a["start_tick"] <= tick]
    attempt = active[-1]["index"] if active else 0
    if lifted and held:
        text = "Regrasp lift" if case["stable_lift_after_retry"] else "Lifted"
        return text, "#76e0b0"
    if lifted:
        return "Lifted earlier", "#efc18a"
    if current_grasp:
        text = f"Regrasped  |  Try {attempt}" if attempt > 1 else "Grasped"
        return text, "#99c9ef"
    if active and active[-1]["failure_tick"] is not None and active[-1]["failure_tick"] <= tick:
        return "Miss  |  Seeking next grip", "#ffc47f"
    if attempt:
        return f"Try {attempt}", "#ebeff6"
    return "Approach", "#a8b5c5"


def compose(pixels, cases, tick, fps, grasp, lift, held, header_font, label_font):
    board = Image.new("RGB", SIZE, "#101722")
    draw = ImageDraw.Draw(board)
    recovered = sum(lift[i] and case["stable_lift_after_retry"] for i,case in enumerate(cases))
    title = "CP3062   /   Policy RGB   /   Scene group 300104"
    draw.text((MARGIN,14),title,font=header_font,fill="#f1f5fb")
    status = f"{tick/fps:05.2f}s   |   {tick:03d}/{HORIZON}   |   Lift {sum(lift)}/16   |   Regrasp {recovered}"
    right=SIZE[0]-MARGIN
    draw.text((right-draw.textlength(status,font=header_font),14),status,font=header_font,fill="#b7c7db")
    for lane,case in enumerate(cases):
        x = MARGIN + lane % 4 * (TILE_WIDTH + GAP)
        y = HEADER + lane // 4 * (TILE_HEIGHT + STRIP + GAP)
        tile=Image.fromarray(pixels[lane]).resize((TILE_WIDTH,TILE_HEIGHT),Image.Resampling.NEAREST)
        board.paste(tile,(x,y))
        text,color=lane_label(case,tick,grasp[lane],lift[lane],held[lane])
        sy=y+TILE_HEIGHT
        draw.rectangle((x,sy,x+TILE_WIDTH-1,sy+STRIP-1),fill="#1b2839")
        draw.text((x+9,sy+5),f"{lane+1:02d}   {text}",font=label_font,fill=color)
    return board


def record(root, env, agent, sample, reset, step, budget, save, source_digest, physical_frames):
    archive=json.loads((root/"ARCHIVED_SEED.json").read_text())
    expected=archive["trace"]
    archived_cases=archive["lanes"]
    assert len(expected)==HORIZON and len(archived_cases)==16
    cases=[dict(attempts=[],stable_lift_after_retry=False) for _ in archived_cases]
    agent.eval()
    obs,info=reset(SEED,True,"eval_grid_video_3062")
    seed_reset=json.loads((root/"artifacts"/"LATEST_RESET.json").read_text())
    assert seed_reset["model_ids"]==archive["reset"]["model_ids"]
    assert np.allclose(seed_reset["scale"],archive["reset"]["scale"],atol=1e-7,rtol=0)

    fps=int(env.control_freq)
    assert fps==20
    fonts="/usr/share/fonts/truetype/dejavu/"
    header_font=ImageFont.truetype(fonts+"DejaVuSans-Bold.ttf",21)
    label_font=ImageFont.truetype(fonts+"DejaVuSans.ttf",17)
    output=root/"artifacts"/"CP3062_training_view_4x4_seed300104.mp4"
    encoder_args=[imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-n",
        "-f","rawvideo","-pix_fmt","rgb24","-s","%dx%d"%SIZE,"-r",str(fps),"-i","pipe:0",
        "-an","-c:v","libx264","-threads","3","-preset","fast","-crf","20","-pix_fmt","yuv420p",
        "-movflags","+faststart",str(output)]
    max_action_difference=0.
    rgb_hash=hashlib.sha256()
    rgb_frames=0
    match_count=0
    live_flags=[]
    with (root/"artifacts"/"encoder.log").open("wb") as log:
        with subprocess.Popen(encoder_args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log) as encoder:
            for tick in range(HORIZON+1):
                if tick:
                    action=sample(obs,info,True)[0]
                    obs,_,_,_,info=step(action,"evaluation")
                    old=expected[tick-1]
                    diff=float(np.abs(action.detach().cpu().numpy()-np.asarray(old["action"])).max())
                    max_action_difference=max(max_action_difference,diff)
                    flags={k:info[name].detach().cpu().tolist() for k,name in (
                        ("grasp","grasp_ever"),("lift","lift_ever"),("held","home_valid_hold"))}
                    match_count+=sum(actual==archived for k in flags for actual,archived in zip(flags[k],old[k]))
                    live_flags.append(flags)
                    cases,_=classify_rollout(physical_frames)
                else:
                    flags={k:[False]*16 for k in ["grasp","lift","held"]}
                grasp=(info["grasp_hold_steps"]>=3).detach().cpu().tolist()
                pixels=policy_rgb(obs)
                rgb_hash.update(pixels.tobytes(order="C"))
                rgb_frames+=len(pixels)
                board=compose(pixels,cases,tick,fps,grasp,flags["lift"],flags["held"],header_font,label_font)
                if tick==160:
                    np.save(root/"artifacts"/"POLICY_RGB_CONTROL160.npy",pixels)
                frame=board.tobytes()
                encoder.stdin.write(frame)
                if tick==HORIZON:
                    for _ in range(FINAL_PAUSE_FRAMES):
                        encoder.stdin.write(frame)
                if tick and tick%40==0:
                    save("VIDEO_PROGRESS.json",dict(control=tick,total=HORIZON,physical_controls=tick*16))
                    print("GRID_VIDEO",tick,HORIZON,flush=True)
            encoder.stdin.close()
            assert encoder.wait(timeout=90)==0

    assert len(physical_frames)==HORIZON+1 and len(live_flags)==HORIZON
    assert rgb_frames==(HORIZON+1)*16
    verified,_=classify_rollout(physical_frames)
    assert verified==cases
    stats=summarize(verified)
    assert [stats[k] for k in ('ever_grasp','ever_lift','hold_end')]==[sum(live_flags[-1][k]) for k in ('grasp','lift','held')]
    save('LIVE_GRID_LANES.json',dict(seed=SEED,lanes=verified))
    ledger=budget.read()
    assert ledger["evaluation_attempted"]==ledger["evaluation_completed"]==16*HORIZON
    assert ledger["training_attempted"]==ledger["optimizer_attempted"]==0
    encoded=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=width,height,codec_name,nb_read_frames,avg_frame_rate","-of","json",str(output)],
        universal_newlines=True))["streams"][0]
    assert (encoded["width"],encoded["height"])==SIZE
    frame_count=HORIZON+1+FINAL_PAUSE_FRAMES
    assert int(encoded["nb_read_frames"])==frame_count and encoded["codec_name"]=="h264"
    save("VIDEO_RESULT.json",dict(status="completed",seed=SEED,checkpoint_iteration=3062,lanes=16,
        filename=output.name,bytes=output.stat().st_size,width=SIZE[0],height=SIZE[1],fps=fps,
        frames=frame_count,simulation_frames=HORIZON+1,model_digest=source_digest,
        matched_archived_flags=match_count,max_abs_action_delta=max_action_difference,
        stats=stats,retry_lift_tiles=[i+1 for i,x in enumerate(verified) if x["stable_lift_after_retry"]],
        deterministic_actor=True,labels_from_video_trajectory=True,interventions=0,model_ids_and_scale_match=True,
        video_source="actor observation rgb_0",capture_tensor_shape=[16,128,128,3],recorded_observation_images=rgb_frames,
        rgb_sequence_sha256=rgb_hash.hexdigest(),added_observer_cameras=0,budget=ledger))


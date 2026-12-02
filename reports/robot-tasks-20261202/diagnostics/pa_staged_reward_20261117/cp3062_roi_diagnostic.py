"""Frozen intervention on only the object ROI of the CP3062 actor."""
import hashlib
import json

import numpy as np
import torch

from pa_grasp_training import classify_rollout
from pa_grasp_attempts import summarize
from ppo_rgb_pick_anything_v1 import _bboxes_to_roi_mask

SEED, HORIZON, SIZE, LANES = 300104, 320, 128, 16
MODES = ("original", "fixed_center", "true_box")


def to_array(tensor):
    return tensor.detach().cpu().numpy().copy()


def fraction_covered(roi, target, denominator):
    return ((roi[:, 0] > 0) & target).sum(dim=(1, 2)) / denominator


def object_roi(box):
    return _bboxes_to_roi_mask(box[:, None], SIZE, SIZE)


def describe_window(rows, lane, end):
    valid = rows["target_pixels"][:end, lane] > 0
    distances = rows["finger_distance"][:end, lane]
    result = dict(steps=end, visible=int(valid.sum()), initial_distance_m=float(distances[0]),
                  min_distance_m=float(distances.min()), final_distance_m=float(distances[-1]))
    if not valid.any():
        return result
    for key in ("object_cover", "center_only_cover", "base_cover", "context_cover"):
        values = rows[key][:end, lane][valid]
        result[key] = dict(mean=float(values.mean()), below_10pct=int((values < .1).sum()),
                           completely_missing=int((values == 0).sum()))
    result["base_attention_on_object_mean"] = float(rows["target_attention"][:end, lane][valid].mean())
    result["base_attention_on_rest_of_roi_mean"] = float(rows["background_attention"][:end, lane][valid].mean())
    result["visibility_median"] = float(np.median(rows["confidence"][:end, lane][valid]))
    result["shift_px_median"] = float(np.median(rows["shift_px"][:end, lane][valid]))
    return result


def run(root, env, agent, sample, reset, step, budget, save, source_digest,
        physical_frames, rng_snapshot, rng_restore):
    agent.eval()
    encoder = agent.feature_net.extractors["rgb_0"]
    predictor = encoder.roi_predictor
    original_append = env._append_visual_info
    observed = {}
    roi = {}

    def capture_object_mask(obs, info):
        result = original_append(obs, info)
        cameras = obs.get("sensor_data", {})
        if cameras and "roi_bbox_0_object" in result:
            camera = next(iter(cameras.values()))
            actor_seg = camera["segmentation"][..., 0]
            ids = env._segmentation_ids_by_roi["object"].to(actor_seg.device)
            if ids.shape[0] == actor_seg.shape[0]:
                mask = (actor_seg[..., None] == ids[:, None, None, :]).any(dim=-1)
            else:
                mask = torch.isin(actor_seg, ids.reshape(-1))
            observed["mask"] = mask
            observed["bbox"] = result["roi_bbox_0_object"]
        return result

    def choose_box(module, inputs, predicted):
        assert predicted.shape == (LANES, 2, 4)
        gated = module.last_pred_bboxes_float[:, 1]
        confidence = module.last_vis[:, 1]
        ungated = gated / confidence[:, None].clamp_min(1e-6)
        gated_center = (gated[:, :2] + gated[:, 2:]) / 2
        original_center = (ungated[:, :2] + ungated[:, 2:]) / 2
        shift = original_center - gated_center
        centered = (gated + shift.repeat(1, 2)).round().long().clamp(0, SIZE)
        centered = torch.where((confidence > 1e-6)[:, None], centered, predicted[:, 1])
        selected = predicted
        if roi["mode"] == "fixed_center":
            selected = predicted.clone()
            selected[:, 1] = centered
        elif roi["mode"] == "true_box":
            selected = predicted.clone()
            selected[:, 1] = torch.where(roi["visible"][:, None], roi["truth_box"], predicted[:, 1])
        roi.update(predicted=predicted, centered=centered, selected=selected,
                   confidence=confidence, shift_px=torch.linalg.vector_norm(shift, dim=1))
        return selected if selected is not predicted else None

    first = None
    results = {}
    trace_arrays = {}
    frame_samples = {}
    start_rng = rng_snapshot()
    env._append_visual_info = capture_object_mask
    hook = predictor.register_forward_hook(choose_box)
    try:
        for mode in MODES:
            rng_restore(start_rng)
            observed.clear()
            obs, info = reset(SEED, True, "eval_roi_diagnostic_" + mode)
            reset_receipt = json.loads((root / "artifacts/LATEST_RESET.json").read_text())
            assert tuple(obs["rgb_0"].shape) == (LANES, SIZE, SIZE, 3)
            rgb = to_array(obs["rgb_0"])
            state = to_array(obs["state"])
            pose = getattr(getattr(env, "obj", None), "pose", None)
            object_pose = to_array(pose.raw_pose) if pose is not None else None
            first_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
            if first is None:
                first = (reset_receipt, rgb, state, object_pose)
            initial = dict(
                seed=SEED, rgb_sha256=first_sha,
                same_model_ids=reset_receipt["model_ids"] == first[0]["model_ids"],
                max_scale_delta=float(np.max(np.abs(np.asarray(reset_receipt["scale"]) - first[0]["scale"]))),
                exact_rgb=bool(np.array_equal(rgb, first[1])),
                initial_rgb_lanes_matching=int((rgb == first[1]).all(axis=(1, 2, 3)).sum()),
                max_actor_state_delta=float(np.max(np.abs(state - first[2]))),
                max_object_pose_delta=float(np.max(np.abs(object_pose - first[3]))) if object_pose is not None else None)
            assert initial["same_model_ids"] and initial["max_scale_delta"] < 1e-7, initial
            print("ROI_RESET", mode, json.dumps(initial), flush=True)
            frames = []
            for frame in range(HORIZON):
                target = observed["mask"]
                assert target.shape == (LANES, SIZE, SIZE)
                box = info["roi_bbox_0_object"]
                assert torch.equal(box, observed["bbox"])
                pixels = target.sum(dim=(1, 2))
                visible = pixels > 0
                roi.clear()
                roi.update(mode=mode, visible=visible, truth_box=box.round().long().clamp(0, SIZE))
                action = sample(obs, info, True)[0]
                predicted = roi["predicted"]
                actual = roi["selected"]
                assert torch.equal(encoder.last_pred_bboxes, actual)
                if frame == 0:
                    assert torch.equal(encoder.last_roi_mask, _bboxes_to_roi_mask(actual, SIZE, SIZE))
                    assert bool((fraction_covered(object_roi(roi["truth_box"]), target, pixels.clamp_min(1))[visible] == 1).all())
                denominator = pixels.clamp_min(1)
                fractions = dict(
                    object_cover=fraction_covered(object_roi(predicted[:, 1]), target, denominator),
                    center_only_cover=fraction_covered(object_roi(roi["centered"]), target, denominator),
                    base_cover=fraction_covered(encoder.last_roi_mask, target, denominator),
                    context_cover=fraction_covered(encoder.last_context_roi_mask, target, denominator))
                attention = encoder.last_attn.reshape(LANES, 1, *encoder.last_attn.shape[-2:])
                attention = torch.nn.functional.interpolate(attention, size=(SIZE, SIZE), mode="nearest")[:, 0]
                remainder = (encoder.last_roi_mask[:, 0] > 0) & ~target
                target_attention = (attention * target).sum(dim=(1, 2)) / denominator
                background_attention = (attention * remainder).sum(dim=(1, 2)) / remainder.sum(dim=(1, 2)).clamp_min(1)
                frames.append({k: to_array(v) for k, v in dict(
                    target_pixels=pixels, shift_px=roi["shift_px"], confidence=roi["confidence"],
                    finger_distance=info["finger_center_distance"].reshape(LANES),
                    target_attention=target_attention, background_attention=background_attention,
                    truth_box=roi["truth_box"], predicted_box=predicted[:, 1], selected_box=actual[:, 1],
                    centered_box=roi["centered"], action=action, **fractions).items()})
                if frame in (0, 40, 80, 119, 160):
                    frame_samples[f"{mode}_{frame}_rgb"] = to_array(obs["rgb_0"])
                    frame_samples[f"{mode}_{frame}_truth"] = to_array(target)
                observed.clear()
                obs, _, _, _, info = step(action, "evaluation")
                if (frame + 1) % 40 == 0:
                    save("ROI_PROGRESS.json", dict(mode=mode, step=frame + 1, horizon=HORIZON,
                                                   completed_modes=list(results), ledger=budget.read()))
                    print("ROI_PROGRESS", mode, frame + 1, HORIZON, flush=True)
            assert len(physical_frames) == HORIZON + 1
            lanes, _ = classify_rollout(physical_frames)
            rows = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
            trace_arrays.update({f"{mode}_{k}": v for k, v in rows.items()})
            for i, lane in enumerate(lanes):
                end = lane["attempts"][0]["start_tick"] if lane["attempts"] else HORIZON
                lane.update(tile=i + 1, first120=describe_window(rows, i, 120),
                            before_attempt=describe_window(rows, i, max(1, end)))
            results[mode] = dict(initial=initial, stats=summarize(lanes), lanes=lanes)
            save("ROI_PARTIAL.json", results)
    finally:
        hook.remove()
        env._append_visual_info = original_append
    ledger = budget.read()
    assert ledger["evaluation_attempted"] == ledger["evaluation_completed"] == LANES * HORIZON * len(MODES)
    assert ledger["training_attempted"] == ledger["optimizer_attempted"] == 0
    np.savez_compressed(root / "artifacts/ROI_TRACE.npz", **trace_arrays, **frame_samples)
    save("ROI_RESULT.json", dict(seed=SEED, modes=results, ledger=ledger, model_digest=source_digest,
                                 context_blend=float(agent.feature_context_gate.weight.detach().item())))


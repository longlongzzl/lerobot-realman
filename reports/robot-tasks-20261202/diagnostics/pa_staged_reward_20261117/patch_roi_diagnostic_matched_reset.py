from pathlib import Path

module = Path('cp3062_roi_diagnostic.py')
s = module.read_text(encoding='ascii')
s = s.replace('def describe_window(rows, lane, end):','def describe_window(rows, lane, end):')
s = s.replace('result = dict(steps=end, visible=int(valid.sum()))',
'''distances = rows["finger_distance"][:end, lane]
    result = dict(steps=end, visible=int(valid.sum()), initial_distance_m=float(distances[0]),
                  min_distance_m=float(distances.min()), final_distance_m=float(distances[-1]))''')
s = s.replace('    result["visibility_median"]',
'''    result["base_attention_on_object_mean"] = float(rows["target_attention"][:end, lane][valid].mean())
    result["base_attention_on_rest_of_roi_mean"] = float(rows["background_attention"][:end, lane][valid].mean())
    result["visibility_median"]''')
s = s.replace('                frames.append({k: to_array(v)',
'''                attention = encoder.last_attn.reshape(LANES, 1, *encoder.last_attn.shape[-2:])
                attention = torch.nn.functional.interpolate(attention, size=(SIZE, SIZE), mode="nearest")[:, 0]
                remainder = (encoder.last_roi_mask[:, 0] > 0) & ~target
                target_attention = (attention * target).sum(dim=(1, 2)) / denominator
                background_attention = (attention * remainder).sum(dim=(1, 2)) / remainder.sum(dim=(1, 2)).clamp_min(1)
                frames.append({k: to_array(v)''')
s = s.replace('                    target_pixels=pixels, shift_px=roi["shift_px"], confidence=roi["confidence"],',
'''                    target_pixels=pixels, shift_px=roi["shift_px"], confidence=roi["confidence"],
                    finger_distance=info["finger_center_distance"].reshape(LANES),
                    target_attention=target_attention, background_attention=background_attention,''')
module.write_text(s, encoding='ascii')
stage = Path('roi_stage_template.py')
s = stage.read_text(encoding='ascii').replace('pa_cp3062_roi_diagnostic_22_20261126_r1','pa_cp3062_roi_diagnostic_22_20261126_r2')
s = s.replace('compile(worker, str(W/', '''# Paired variants intentionally replay identical material draws.
reset_audit = "   else:runtime_audit.capture(env)"
matched_reset = """   elif tag in ('eval_roi_diagnostic_fixed_center','eval_roi_diagnostic_true_box'):
    save('MATCHED_RESET_MATERIALS_'+tag+'.json',dict(materials=runtime_audit.readback(u),intentional_same_seed=True))
   else:runtime_audit.capture(env)"""
assert worker.count(reset_audit) == 1
worker = worker.replace(reset_audit, matched_reset)
compile(worker, str(W/''')
stage.write_text(s, encoding='ascii')
builder = Path('build_pa_roi_diagnostic.py')
builder.write_text(builder.read_text(encoding='utf-8-sig').replace('pa_cp3062_roi_diagnostic_22_20261126_r1','pa_cp3062_roi_diagnostic_22_20261126_r2'),encoding='utf-8')
poll = Path('poll_pa_cp3062_roi_diagnostic_22_remote.py')
new = poll.read_text(encoding='ascii').replace('pa_cp3062_roi_diagnostic_22_20261126_r1','pa_cp3062_roi_diagnostic_22_20261126_r2')
poll.with_name('poll_pa_cp3062_roi_diagnostic_r2_22_remote.py').write_text(new,encoding='ascii')
summary = Path('summarize_pa_cp3062_roi_diagnostic.py')
s = summary.read_text(encoding='ascii').replace('poll_pa_cp3062_roi_diagnostic_22_remote_22.json','poll_pa_cp3062_roi_diagnostic_r2_22_remote_22.json')
s = s.replace("              'shift',round(f.get('shift_px_median',0),2))", """
              'shift',round(f.get('shift_px_median',0),2),
              'dist_min',round(f.get('min_distance_m',0),3),
              'attention',[round(f.get(k,0),3) for k in ('base_attention_on_object_mean','base_attention_on_rest_of_roi_mean')])""")
summary.write_text(s,encoding='ascii')


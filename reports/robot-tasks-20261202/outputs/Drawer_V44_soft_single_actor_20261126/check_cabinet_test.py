"""Aggregate matched episodes, check physical readbacks and render the preselected camera lane."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CONDITIONS = ['original_1kg','original_5kg','original_15kg','large_5kg','large_15kg']
RAILS = ['rail_easy','rail_native','rail_friction','rail_damped']
RAIL_NAMES = {'rail_native':'原滑轨','rail_easy':'低阻力','rail_friction':'恢复标称关节摩擦','rail_damped':'提高滑轨阻尼'}
POLICIES = ['v44','hold','finetuned']
SEEDS = [761101,761102]
SELECTION = {'seed':761101,'lane':0}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def assemble(folder):
    assert (folder/'COMPLETED.json').exists()
    contract = read(folder/'RUN_CONTRACT.json')
    rails=contract['kind']=='frozen_policy_rail_force_evaluation'
    conditions=RAILS if rails else CONDITIONS
    assert contract['training_cap_per_arm']==0
    assert contract.get('policy_evaluation_steps',contract.get('evaluation_steps'))==len(conditions)*2*3*32*240
    original = folder.parents[2]/'diagnostics/ckpt_901_success0.812_v44_drawer.pt'
    assert hashlib.sha256(original.read_bytes()).hexdigest()==contract['weight']=='1e6c12cf96facc1a2ac3f5ae700a2dd9fa3cbf29c0052638133ef19c4f3f780c'
    refs, outputs, all_lanes = {}, {}, {}
    health = {x['source']:x for x in map(json.loads,(folder/'health.jsonl').read_text().splitlines())}
    assert len(health)==len(conditions)*6
    for condition in conditions:
        outputs[condition] = {}
        for policy in POLICIES:
            rows = []
            for seed in SEEDS:
                prefix = 'cabinet_'+condition+'_'+str(seed)+'_'+policy
                path = folder/(prefix+'.npz')
                meta = read(folder/(prefix+'.json'))
                assert health[path.name]['source_hash']==hashlib.sha256(path.read_bytes()).hexdigest()
                assert meta['n']==32 and meta['seed']==seed and meta['grip_mapping_error_rad']<2e-5
                physics = meta['physics']
                expected_mass=5 if rails else int(condition.split('_')[1][:-2])
                assert physics['free_root'] and abs(physics['mass_kg']-expected_mass)<2e-4
                with np.load(path) as z:
                    start = z['start']
                    reference = refs.setdefault(seed,start)
                    np.testing.assert_allclose(reference,start,atol=2e-5,rtol=0)
                    row = {k:z[k] for k in z.files if k!='start'}
                    assert all(v.shape==(32,) and np.isfinite(v).all() for v in row.values())
                    rows.append(row)
            records = {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            all_lanes[condition,policy] = records
            counts = {k:int(records[k].sum()) for k in ('grasp','opened','opened_before_disturbance','opened_without_disturbance','moved','home')}
            rr = records['discounted_return']
            cost = records['discounted_cabinet_motion_cost']
            outputs[condition][policy] = dict(n=len(rr),**counts,mean_discounted_return=float(rr.mean()),
                mean_discounted_cabinet_motion_cost=float(cost.mean()),rescored_without_cabinet_motion=float((rr+cost).mean()),
                median_peak_displacement_mm=float(np.median(records['peak_displacement_mm'])))
            outputs[condition]['physics'] = physics
        hold = all_lanes[condition,'hold']
        for policy in ['v44','finetuned']:
            rec = all_lanes[condition,policy]
            delta = rec['discounted_return']-hold['discounted_return']
            off = delta+rec['discounted_cabinet_motion_cost']-hold['discounted_cabinet_motion_cost']
            outputs[condition][policy].update(return_minus_hold=float(delta.mean()),higher_return_than_hold=int((delta>0).sum()),
                rescored_advantage_over_hold=float(off.mean()),rescored_higher_than_hold=int((off>0).sum()))
        if rails:
            gauges=read(folder/(condition+'_force.json'))
            assert gauges['n']==32 and gauges['physics']['rail_joint']==outputs[condition]['physics']['rail_joint']
            with np.load(folder/(condition+'_force.npz')) as z:
                for test,measurement in gauges['measurements'].items():
                    mask=z[test+'_valid'];upper=z[test+'_hi']
                    assert int(mask.sum())==measurement['valid']
                    if mask.any():
                        lo=z[test+'_lo']
                        assert ((upper>=lo-1e-6)|(upper==0)).all()
                        assert np.isfinite(upper).all()
                        measurement['median_N']=float(np.median(upper[mask]))
                        measurement['p10_p90_N']=np.percentile(upper[mask],[10,90]).tolist()
            outputs[condition]['force_gauge']=gauges['measurements']
    baseline = all_lanes['rail_native' if rails else 'original_5kg','v44']['moved']
    for condition in conditions:
        moved = all_lanes[condition,'v44']['moved']
        outputs[condition]['paired_with_baseline'] = {'moved_only_in_baseline':int((baseline & ~moved).sum()),
                                                  'moved_only_in_variant':int((moved & ~baseline).sum())}
    final = dict(conditions=outputs,seed_list=SEEDS,draws_per_seed=32,physics_horizon=240,
                 reward_horizon=192,control_hz=20,gamma=.99,clip_selection=SELECTION,original_sha256=contract['weight'])
    prior=folder.parent/'drawer_v44_soft_probe_20261126_r3'
    moment_counts={'total_moved':0,'before_first_grasp':0,'before_first_78mm':0}
    baseline_name='rail_native' if rails else 'original_5kg'
    for seed in SEEDS:
        with np.load(prior/f'free_before_base_current_delta_{seed}.npz') as old, np.load(folder/f'cabinet_{baseline_name}_{seed}_v44.npz') as replay:
            h=old['history'];cols=old['columns'].tolist()
            moved=(h[:,:,cols.index('base')]>.010)|(h[:,:,cols.index('lift')]>.005)|(h[:,:,cols.index('angle')]>np.deg2rad(3))
            np.testing.assert_array_equal(replay['moved'],moved.any(axis=0))
            np.testing.assert_array_equal(replay['grasp'],h[-1,:,cols.index('grasp')].astype(bool))
            def first(event):
                return np.where(event.any(axis=0),event.argmax(axis=0),len(event))
            motion=first(moved)
            moment_counts['total_moved']+=int(moved.any(axis=0).sum())
            moment_counts['before_first_grasp']+=int((motion<first(h[:,:,cols.index('grasp')]>0)).sum())
            moment_counts['before_first_78mm']+=int((motion<first(h[:,:,cols.index('extension')]>=.078)).sum())
    final['native_pretrained_timing']=moment_counts
    (folder/'comparison.json').write_text(json.dumps(final,indent=2,allow_nan=False),encoding='utf-8')
    return final


def render(folder):
    intro = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    body = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
    videos, traces = [], []
    rails=read(folder/'RUN_CONTRACT.json')['kind']=='frozen_policy_rail_force_evaluation'
    conditions=RAILS if rails else CONDITIONS
    for name in conditions:
        prefix = 'cabinet_'+name+'_'+str(SELECTION['seed'])+'_v44'
        videos.append(cv2.VideoCapture(str(folder/(prefix+'.mp4'))))
        traces.append(read(folder/(prefix+'.json'))['clip_metrics'])
    output = folder/('V44_同起点_四种滑轨.mp4' if rails else 'V44_同起点_五种柜体.mp4')
    with imageio.get_writer(output,fps=4,codec='libx264',macro_block_size=None,ffmpeg_params=['-threads','1']) as out:
        for t in range(48):
            canvas = Image.new('RGB',(600 if rails else 900,544),(20,23,27))
            draw = ImageDraw.Draw(canvas)
            draw.text((12,5),'同一 V44、同一起点',font=intro,fill='white')
            draw.text((canvas.width-120,8),f'{(t*5+1)/20:.2f} 秒',font=body,fill='white')
            for j,cap in enumerate(videos):
                ok,raw = cap.read()
                assert ok
                cols=2 if rails else 3
                x=(j%cols)*300+(150 if not rails and j>=3 else 0)
                y=42+(j//cols)*248
                if rails:
                    label=RAIL_NAMES[conditions[j]]
                else:
                    size,mass=conditions[j].split('_')
                    label=('原尺寸' if size=='original' else '加宽加深')+'  '+mass
                draw.text((x+7,y),label,font=body,fill='white')
                frame = Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)).resize((278,198),Image.Resampling.LANCZOS)
                canvas.paste(frame,(x+7,y+23))
                _,opening,drift=traces[j][t]
                drift_text=f'{drift:.0f}' if drift<=500 else '>500'
                draw.text((x+7,y+222),f'开度 {opening:.0f} mm   柜体最大位移 {drift_text} mm',font=body,fill='white')
            out.append_data(np.asarray(canvas))
    for cap in videos:cap.release()


if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    result=assemble(folder)
    for k,c in result['conditions'].items():
        print(k,{p:[c[p][m] for m in ('grasp','moved','opened_without_disturbance','mean_discounted_return')] for p in POLICIES})
    render(folder)

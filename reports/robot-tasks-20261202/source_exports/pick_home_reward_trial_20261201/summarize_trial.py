from pathlib import Path
import json
import math
from statistics import median, mean
import shutil

RUN = Path(r'D:\codex_project\机器人\diagnostics\pick_home_reward_trial_20261201')
PROJECT = Path(r'D:/codex_project/机器人')
DEST = PROJECT / 'outputs/Pick_回位奖励微调实测_20261201'
CHAT = Path(r'C:/Users/86156/Documents/Codex/2026-12-01/bang/outputs')

def read(name):
    receipt=json.loads((RUN/name).read_text(encoding='utf-8-sig'))
    if receipt['rc'] != 0:
        raise RuntimeError(name+': remote read failed')
    return receipt['data']

def mid(data):
    return median(data) if data else None

def project_native(row):
    held=row['held']; errors=row['errors']
    assert len(held)==len(errors)==len(row['home'])==32
    return dict(seed=row['seed'],step=None if row['eval_iteration'] is None else (row['eval_iteration']-1)*40960,
                held=sum(held),home=sum(row['home']),all_capped_mean=mean(min(e,3) if h else 3. for e,h in zip(errors,held)),
                held_end_median=mid([e for e,h in zip(errors,held) if h]))

def native_pair(a,b):
    counts=dict(n=len(a['held']),both=0,only_a=0,only_b=0,neither=0)
    delta=[]
    for x,y,ea,eb in zip(a['held'],b['held'],a['errors'],b['errors']):
        counts['both' if x and y else 'only_a' if x else 'only_b' if y else 'neither']+=1
        if x and y:
            delta.append(eb-ea)
    counts.update(median_B_minus_A_error=mid(delta),B_closer=sum(x<0 for x in delta))
    return counts

def policy_summary(x):
    physical=[r['e_end'] for r in x if r['strict_lift_end']]
    stage=[r['e_lift_minus_grasp'] for r in x if r['e_lift_minus_grasp'] is not None]
    return dict(physical_held_median_l2=mid(physical), eligible_stage_pairs=len(stage),median_lift_minus_grasp_rad=mid(stage),
                closer_at_lift=sum(v<0 for v in stage),all_lane_capped_distance=mean(min(v['e_end'],3.) if v['strict_lift_end'] else 3. for v in x))

def fresh_pair(a,b):
    deltas=[]; stages=[]
    for l,r in zip(a,b):
        assert (l['seed'],l['lane'])==(r['seed'],r['lane'])
        if l['strict_lift_end'] and r['strict_lift_end']: deltas.append(r['e_end']-l['e_end'])
        if l['e_lift_minus_grasp'] is not None and r['e_lift_minus_grasp'] is not None:
            stages.append(r['e_lift_minus_grasp']-l['e_lift_minus_grasp'])
    return dict(common_held=len(deltas),B_closer=sum(v<0 for v in deltas),held_median_B_minus_A_rad=mid(deltas),
                common_lifted=len(stages),grasp_lift_median_B_minus_A_rad=mid(stages))

def num(x):
    return '—' if x is None else f'{x:.3f}'

def write_results():
    a=read('a_archived_lanes_7009.json')
    b=read('status_trial_7009.json')
    h=read('status_holdout_7009.json')
    if b['status']!='completed' or h['status']!='completed':
        raise RuntimeError('Terminal queue evidence missing')
    g=h['result']
    assert b['exit_code']==h['exit_code']==0 and g['lane_controls']==92160 and g['optimizer_updates']==0
    assert g['seeds']==[942811,942812,942813]
    assert len(a['lanes'])==len(b['lanes'])==len(b['all_physical'])==13
    initial_a,initial_b=a['lanes'][0],b['lanes'][0]
    assert initial_a['seed']==initial_b['seed']==20261010
    hist=[]
    for ax,bx,px in zip(a['lanes'],b['lanes'],b['all_physical']):
        assert ax['seed']==bx['seed']==px['seed'] and ax['eval_iteration']==bx['eval_iteration']
        hist.append(dict(A=project_native(ax),B=project_native(bx),pair=native_pair(ax,bx),physical_B=px['counts']))
    absolute={}
    labels={'parent':'稳定夹持父策略','A':'旧奖励 k=1','B':'新奖励 α=0.5'}
    for role in labels:
        lanes=g['lanes'][role];assert len(lanes)==96
        absolute[role]={**g['results'][role],**policy_summary(lanes)}
        phases=[v for v in h.get('stages',{}).get(role,[]) if v['e1'] is not None]
        carried=[v for v in phases if v['held']]
        absolute[role].update(lifted_only_grasp_l2=mid([v['e0'] for v in phases]),
                              lifted_only_lift_l2=mid([v['e1'] for v in phases]),
                              held_only_end_minus_lift=mid([v['e2']-v['e1'] for v in carried]),
                              held_only_count=len(carried),
                              closer_or_equal_during_grasp_lift=sum(v["e1"]<=v["e0"] for v in phases),
                              closer_after_lift_among_held=sum(v["e2"]<v["e1"] for v in carried))
    expected=g['initial_state_comparison']
    assert len(expected)==9 and max(abs(v) for bag in expected for v in bag['max_abs_deviation'].values())<=1e-5
    paired=fresh_pair(g['lanes']['A'],g['lanes']['B'])
    a_stages,b_stages=h["stages"]["A"],h["stages"]["B"]
    shared=[(x,y) for x,y in zip(a_stages,b_stages) if x["held"] and y["held"]]
    post_diff=[(y["e2"]-y["e1"])-(x["e2"]-x["e1"]) for x,y in shared]
    paired.update(postlift_median_B_minus_A_rad=mid(post_diff),postlift_improved=sum(v<0 for v in post_diff))
    selection=g['selection']
    assert b['init']['checkpoint_sha256']==selection['parent']['sha256']
    data=dict(experiment=b['id'],heldout_experiment=h['id'],A_reference='ours_pick_dense_home_decay1_finetune_7009_20261201_r1',
              training_steps=2048000,new_adam_updates=b['updates']['actual'],train_seed=1,alpha=0.5,
              final_B_hash=b['final_sha'][0],seeds=g['seeds'],fresh=absolute,paired=paired,matched_cells=g['paired'],
              selection=selection,train_and_original_test_curve=hist,initial_state_comparison=expected,
              new_lane_controls=g['lane_controls'],holdout_optimizer_updates=g['optimizer_updates'])
    DEST.mkdir(parents=True,exist_ok=True)
    js=DEST/'Pick_回位奖励微调_实测结果.json'
    js.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    lines=['Pick 回位奖励微调仿真实测｜2026-12-01 启动',
      'A 为已归档的 k=1 稳定抓取父权重微调；B 从相同父权重出发，把原抬升持续分的一半移到无桌面支撑、保持夹持且更接近本局 HOME 的状态。两者各训练 2,048,000 步，训练种子1、每步20Hz。B 新做 '+str(b['updates']['actual'])+' 次 Adam 更新。父策略为训练前策略。',
      '', '三个未参与选权重的种子（942811、942812、942813），每个32局；同一批初态分别跑父策略、A 和 B。每组均以全部96个自然起点作分母。']
    for role,name in labels.items():
        v=absolute[role];c=v['counts']
        lines.append(f"{name}：合格抬起 {c['strict_lift_ever']}/96，末帧物理持物 {c['strict_lift_end']}/96，严格末帧 HOME {c['strict_home_end']}/96，全程维持净空且持物回 HOME {c['continuous_clear_home_end']}/96。持物局末帧关节误差中位 {num(v['physical_held_median_l2'])} rad。夹稳→首次合格抬起的关节误差中位变化 {num(v['median_lift_minus_grasp_rad'])} rad（负数表示靠近；{v['eligible_stage_pairs']} 局可计算）。")
    lines.extend(['',f"在 A 和 B 都物理持到末帧的 {paired['common_held']} 局中，B 相对 A 的配对误差中位变化 {num(paired['held_median_B_minus_A_rad'])} rad，其中 {paired['B_closer']} 局更近。所有局均计入的有上限平均距离（未持物按 3 rad 计）是 A {num(absolute['A']['all_lane_capped_distance'])}、B {num(absolute['B']['all_lane_capped_distance'])} rad。",
                  '', '原训练终权重在常规留出（941214、941216）上的成绩，规范同原 k=1 实验。'])
    lines.insert(-2, f"新奖励的 {absolute['B']['eligible_stage_pairs']} 局合格抬升中，从夹稳到确认抬起有 {absolute['B']['closer_at_lift']} 局更接近 HOME。新旧共同末帧持物的 {len(shared)} 局中，抬起→末帧误差变化的 B−A 配对中位数为 {num(paired['postlift_median_B_minus_A_rad'])} rad，{paired['postlift_improved']} 局改善；新奖励自身在 {absolute['B']['held_only_count']} 个末帧持物场景中仅 {absolute['B']['closer_after_lift_among_held']} 局在末帧比抬起时更靠近 HOME。")
    for key in ('A','B'):
        subset=[row[key] for row in hist if row[key]['seed']!=20261010]
        lines.append(f"{labels[key]}：原生末帧持物 {sum(v['held'] for v in subset)}/64，原生严格 HOME {sum(v['home'] for v in subset)}/64。")
    lines+=['','开发（20261010）选点方式预先固定：只选发生训练更新的检查点，首先比较原生严格成功数，然后看持物是否达到初始局数减2，随后比较全部32局带上限3 rad的平均误差，平分选较早者。']
    for role in ('parent','A','B'):
        q=selection[role];lines += [f"{labels[role]}：新增训练 {q['trained_steps']:,} 步。SHA256 {q['sha256']}。7009 权重位置 {q['path']}"]
    lines+=['','物理持物以双侧夹稳、手不碰桌、旋转后方块最低点 >4 cm、方块桌面支撑力 <0.05 N 连续10步为准。HOME 还须七轴关节 L2 误差 <0.2 rad 且最大关节速度 <0.2 rad/s，联合连续10步。全程净空从首次合格抬起后逐帧检查。本研究只涉及 Pick 仿真和一个训练种子。开发曲线、逐种子统计、配对表和初态校验均在同目录 JSON。']
    txt=DEST/'Pick_回位奖励微调_实测简报.txt'
    txt.write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    for p in (txt,js):
        shutil.copyfile(p,CHAT/p.name)
        assert p.read_bytes()==(CHAT/p.name).read_bytes()
    print('\n'.join(lines[:12]))
if __name__=='__main__':
    write_results()


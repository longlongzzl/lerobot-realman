import hashlib
import json
import pathlib
import zipfile

root=pathlib.Path(__file__).resolve().parent
adapter=root/'drive_adapter'
out=root.parents[1]/'outputs'/'Pick_独立带物回位_20261201'
out.mkdir(parents=True,exist_ok=True)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
source=json.loads((adapter/'RESULT.json').read_bytes())
assert sha(adapter/'home_adapter.pt')==source['adapter_sha']
assert sha(root/'parent_full_hold.pt')==source['parent_sha']
stats={}
keys=['n','picked','switches','qualified_at_switch','held_end','strict_end','strict_ever','native_end']
for mode in ['parent','physical_gate','autonomous']:
    rows=[x for x in source['cases'] if x['mode']==mode]
    assert len(rows)==3
    totals={k:sum(r[k] for r in rows) for k in keys}
    assert totals['n']==96
    stats[mode]=dict(**totals,seed_results=[(r['seed'],r['strict_end'],r['n']) for r in rows])
    for r in rows:
        own=json.loads((adapter/f"{mode}_{r['seed']}.json").read_bytes())
        ref=json.loads((adapter/f"parent_{r['seed']}.json").read_bytes())
        assert own['initial_cube']==ref['initial_cube'] and own['home']==ref['home']
        assert sum(own['strict_flags'])==own['strict_end']
all_results=json.loads((root/'STUDY_SUMMARY.json').read_bytes())
all_results['autonomous_adapter']=dict(source_summary=source,conditions=stats,
            reset_match='exact initial cube translation and seven reset arm joint values for every seed and lane',
            parent_local_path=str(root/'parent_full_hold.pt'),parent_sha=source['parent_sha'],
            remote_sim_host='22',remote_job='pick_home_drive_adapter_22_20261201_r1')
(out/'HOME研究结果.json').write_text(json.dumps(all_results,ensure_ascii=False,indent=2),encoding='utf-8')
def line(mode):
    d=stats[mode]
    return f"{d['held_end']}/{d['n']} 末帧仍持物，{d['strict_end']}/{d['n']} 严格带物回位"
guide=f"""Pick 带物回 HOME 独立仿真研究  ·  2026-12-01

本包提供原稳定抓取策略的一个附加模块。原生策略继续负责自然起点的接近和抓取。拟合出的阶段分类器决定何时切换，拟合出的动作模块用本局 HOME 和当前七轴驱动目标的差生成增量指令，同时维持夹紧。适用控制为 20 Hz 的 pd_joint_target_delta_pos 与绝对夹爪；此文件不是原策略的完整 state_dict。

本次全新留出 942621、942622、942623，每个种子 32 局。原策略 {line('parent')}。使用物理真值切换的机制对照 {line('physical_gate')}。自主策略 {line('autonomous')}。自主阶段只读取机器人关节位置、驱动目标、腕部高度、夹爪开度及指令历史，通过连续 3 步的阶段判断后接管；物体接触和高度只用于训练标签、机制对照和成绩判定。三个种子与256局正式验收属于不同规模，结果仅限此次仿真。

文件及复用
home_adapter.pt 是附加模块权重。home_study.py 中的 HomeAdapter、features 及 trial 的 autonomous 分支是此轮实际推理逻辑；重新使用时复用原视觉策略的 deterministic 动作。模块每次 reset 都要按环境重新清零阶段、计数及上一动作，并保存本局实际初始 q_home。重复此次评测应按 RESULT.json 的种子与原项目锁定环境进行。parent_full_hold.pt 单独保存在项目磁盘，路径如下。
{root/'parent_full_hold.pt'}
父权重 SHA-256 {source['parent_sha']}
附加模块 SHA-256 {source['adapter_sha']}

严格成绩要求连续双指持物且夹爪未碰桌、方块最低点离桌大于4 cm、方块桌面支持力小于0.05 N、七轴关节 L2 误差小于0.20 rad、最大关节速度小于0.20 rad/s，并维持连续10步。原生严格末帧指标另列在 JSON 中。各组从自然起点运行。种子和初始位姿匹配，独立物理重放的具体抓取轨迹有差异。

完整仿真输入、权重和逐局原件位于 {root}。两轮原动作头监督微调生成的普通权重分别在其根目录和 target_ramp 子目录的 home_finetuned.pt；两份均未取得严格末帧回位。附加模块与这两份普通权重须分开使用。
"""
(out/'使用说明.txt').write_text(guide,encoding='utf-8')
package=out/'Pick_HOME_微调模块.zip'
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for path in [adapter/'home_adapter.pt',adapter/'home_study.py',adapter/'RESULT.json',out/'使用说明.txt',out/'HOME研究结果.json']:
        z.write(path,path.name)
with zipfile.ZipFile(package) as z:
    assert z.testzip() is None
    assert hashlib.sha256(z.read('home_adapter.pt')).hexdigest()==source['adapter_sha']
print(json.dumps(stats,ensure_ascii=False));print(package,package.stat().st_size)


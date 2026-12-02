# 机器人任务周报审阅与卡点诊断反馈 · 2026-12-02

[返回任务总览](README.md)

- **审阅对象**：分支 `reports/robot-tasks-20261202`（基于提交 `9030ef3`）
- **审阅范围**：总览与全部 17 项任务文档、奖励与环境源码、训练入口及评估回执 JSON
- **核心结论**：本周报的实验纪律与证据留存非常规范（权重 SHA-256 固定、同起点配对、显式区分 dev/heldout 与新旧口径），但多个长期停滞任务共享 **4 类底层共性根因**——多数“训不动”并非算力/步数不足，而是**控制器隐形积分饱和、过严二值门控/奖励局部最优、课程与观测失配，或超参/续训策略缺陷**。

---

## 一、卡住任务优先级总览与共性根因

| 严重度 | 任务 | 当前卡点指标 | 源码/回执定位到的核心根因 | 建议动作 |
|---|---|---|---|---|
| **P0 急需止损/改代码** | [Pick 抓取回位](tasks/pick.md) | 严格 HOME `0/96`、`0/32`；接管 `54/54` 落桌 | `pd_joint_target_delta_pos` 导致 `drive_to_actual` 高达 **6.19 rad**（隐形积分饱和）；`signed2` 续训 `lr=2e-5` 几乎纹丝不动；`NON` 抓后臂一动夹爪就松 | 先给 Pick 加上与 Pour 同款的 `_target_qpos` anti-windup；停止低效 `2e-5` 续训；优先跑通 `catchup` 物理带载验证 |
| **P0 急需止损/改代码** | [Pen 抓笔](tasks/pen.md) | 普通起点 `0/32` 接触；对准组 `0/16` 碰笔；`r3` 中 `584` 持笔帧仅 `1` 帧判干净 | 干净抓取判据过死（**`shift ≤ 1 mm`** + **`floor < 0.01 N`**）；基线 `std_raw=0.025` 导致 `kl_jaw=0.0899` 一步停更；`r3` 仅训 65k 步且越训越不敢闭爪 | 训练奖励与最终验收解耦：先放宽 `shift` 与指桌微接触阈值学会稳抓，再退火收紧；给 `logstd` 设下限并增加训练步数 |
| **P0 急需止损/改代码** | [Drawer 抽屉 (H3C)](tasks/drawer.md) | 11.8M 步 `0/32` 抓稳；**`69/128` 已夹起点第 1 步即丢接触** | `absolute_gripper=True` 从头训，自然/近距起点教策略“张爪靠近（48mm）”，而预夹起点无触觉反馈直接交接，第 1 步发张开/中性指令瞬间放手 | **先别放行 36.9M 二段续训**：核查 `practice_first_control.jsonl` 第 1 步夹爪命令，改回 delta gripper 或修复预夹接管后再续训 |
| **P0 急需止损/改代码** | [Tower 三层叠塔](tasks/tower.md) | 11/27 选定版 `0/256` 完整叠放（绿块进 20mm 为 `0/512`）；zz 分支 14.8M 步 `0/256` 红块抬升 >1cm | **11/27 版**：`GreenCarryReward` 空中悬停每步白拿 `3~5` 分，靠近红块有 `-2.0/步` 碰倒罚分（实测反致 heldout 碰倒翻倍 `10→22`）；**zz 版**：抓稳红块放桌上即可消除 `-pick_distance` 并拿 `+2.5` 势能跳变，抬起反而冒掉块 `-2.5` 风险，陷入**贴桌刷分**（高度 `0.03–0.32mm` 僵持 10M 步） | 两条分支都不建议继续硬跑：zz 必须把 `+2.5` 势能锚定到有效离桌高度；11/27 需去悬停白嫖并为绿块搬运建“下层已放好”子阶段课程 |
| **P0 急需止损/改代码** | [Broom 扫纸团](tasks/broom.md) | 绕行组 2.1M 步 `0/32`（`stage=0`, `contact=0`, 全员 500 步超时） | `push_pay` 被 9 条件极窄 `ready` 门控锁死（`gap∈[3,22]mm`, `lateral≤16mm`, `across≥0.94`, `plastic_z≥top+0.5mm` + AABB 绕行）；但上游纸团 ROI 误差本就有 **6.5–18 px / IoU 0.23–0.35** | 先修大纸团视觉 ROI 精度，同时把 `push_pay` 从二值 `staged` 门槛改为连续质量加权 |
| **P1 策略/资源调整** | [PA 多物体抓取回位](tasks/pa.md) | 7.66M 步固定评估 `0/64` 抓稳/抬升/回位；训练 `23,936` 局仅抓 `48` 局（0.2%） | 放弃了已有 `37/64` 抓、`11/64` 抬的 CP2262，选择**从头训**多物体+20%闭爪+回位；且 `critic_completed=11,601` 远低于 `main_completed=75,864`（约 1:6.5） | 10M 节点若仍 `0/64` 直接止损；核查 critic 更新被跳过的机制，改用阶段式热启动 |
| **P1 策略/资源调整** | [Stack 双块堆叠](tasks/stack.md) | 23.06M 步仅 `40/256` 进 22mm、`14/256` 闭爪、`0/256` 持续抬升 | 23M 步后 `median_min_pad_dist=32.9mm`——悬停在 3.3cm 处每步稳拿 `reach≈0.84`，下探抓块冒 `-2.0 * touching_table`（2 倍满 reach）风险 | 将 `reach` 改为势能差分取消悬停白嫖，并按接触力分级惩罚桌碰（轻擦不重罚） |
| **P1 评估/收敛修复** | [Hanger 挂衣架](tasks/hanger.md) | V114 seed 5 从 `251/256`（45.3M）退化到 `164/256`（50M）；seed 1 在 30M 步 `0` 松爪 | seed 5 为后期 PPO 无退火漂移，但 **`best.pt` 已达 `251/256`，满足 `≥250` 教师准入线**；且 `COMPARISON.json` 显示 seed 5 在 30M 时同样 `release_once=248, open=1, support=0`（与 seed 1 的 30M 平台期完全一致） | seed 5 直接锁定 `best.pt`（251/256）放行下游学生训练；seed 1 优先复核 40M–50M 的 `best.pt`，勿被 30M 快照误导 |
| **P1 诊断补齐** | [DoorClose 关门 (seed 5)](tasks/door-close.md) | 50M 步 `0/64`（100 批评估复用同一种子、缺阶段日志） | 同框架 seed 4 在 **13.2M 步**即达 `63/64 (98.4%)`；seed 5 在 50M 仍有 `61/64` 接触把手却 0 成功，高度怀疑卡在 `unsafe`/`off_zone` 或低力接触 `<0.2N` | 对 seed 5 checkpoint 补跑 1 轮带 `V16` 全字段 `info` 的多随机种子冻结评估，直接定位第一处失败；若陷入坏局部最优则换新种子重训 |
| **P2 早期观察** | [Pour 倒水](tasks/pour.md) / [Remote-Dock 插遥控器](tasks/remote-dock.md) | Pour 230k 步 `0/37` 换边转向；Remote-Dock R6 `0/48` 插入且侧抬从 `11/16` 掉到 `3~6/16` | Pour 步数尚浅，当前呈开环固定动作（全员 `dy≈-0.03m`）；Remote-Dock R6 全负向 `pregrasp_cost` 在早期压制了 R4 原有抓取能力 | Pour 紧盯 1M/3M 节点看换边转向是否破零；Remote-Dock 盯紧 300k–500k 步侧抬是否回升，防负奖训塌抓取 |

---

## 二、逐项深挖：卡住任务的源码级诊断

### 1. Pick 抓取回位（PD 目标 6.19 rad 积分饱和 + 抓后松爪）

- **核心证据**：
  - [STUDY_SUMMARY.json](diagnostics/pick_home_joint_study_20261201/STUDY_SUMMARY.json)（`drive_target_ramp.conditions.parent`）显示，父策略持物末帧时 **`median_end_drive_to_actual = 6.19 rad`**、**`median_end_drive_to_home = 7.65 rad`**。
  - [ours_pick_home_liftshare_7009_20261201_r1.py](source_exports/pick_liftshare_long_20261201/ours_pick_home_liftshare_7009_20261201_r1.py)（L138）强制 `arm.config.use_delta and arm.config.use_target`（即每步 `q_target += 0.05 * action`），但未对 `_target_qpos` 做 anti-windup 限幅。策略在抓取和保持阶段持续输出饱和增量，使内部驱动目标严重偏离实测关节角：
    1. **RL 续训极难拉回**：策略无法观测 `_target_qpos`，抬起后即使持续全力反向输出 `-1.0`（`-0.05 rad/步`），也要消耗 **120+ 控制步**先消化看不见的积分饱和，机械臂才会真正开始回程。
    2. **`CarryHome(original)` 接管 54/54 落桌**：直接把滞后的驱动目标往 `q_home` 拉导致七轴不同步大甩动。新实现的 [controller.py](source_exports/pick_home_guide_20261201/controller.py)（`catchup` 模式，L50–L64）先追齐实测姿态再五次多项式同步回程，方向完全正确，但目前仅过离线动作回放，尚未有物理仿真带载实测。
  - [fixed_closed_contact_audit.json](diagnostics/pick_signed2_attribution_20261202/fixed_closed_contact_audit.json)（`NON` vs `NOF`）显示：`NON`（新抓+旧臂+新夹爪）**59/59 全部在回程中丢抓**（中位 19 步后新夹爪命令从 `1.0` 掉到 `0.1947`），而固定闭爪 `NOF` 可达 `53/59` 回程 >0.2 rad，说明新策略进入“臂回程”OOD 关节态后会自动松爪。
  - [progress.json](diagnostics/pick_signed2_continue10m_20261202/progress.json) 显示 `signed2` 续训采用 `fresh_adam=true` + `lr=2e-5`，多训 102.4 万步后 `end_error` 仅从 `1.696` 降至 `1.658 rad`（中位变化 `0.0394 rad`），照此斜率跑满 10M 步也远达不到 `<0.20 rad`；同时 [stage.py](source_exports/pick_signed2_20261202/stage.py)（L107）中 `signed2` 奖励目标实际是 `fixed rest_qpos` 而非逐局 `_q_home`。
- **可执行建议**：
  1. 移植 [RM75_pour_water_desk.py](experiments/pour_desk_start_20261201/RM75_pour_water_desk.py)（L300–L313）中已验证的 `_target_qpos` anti-windup（夹在 `arm.qpos ± 0.20 rad` 内）。
  2. 立即对 `CarryHome(mode="catchup")` 跑 64 局仿真带载实测；若工程目标是“稳定抓取 + 带物安全回逐局 HOME”，确定性接管路线比低学习率 RL 续训性价比高得多。
  3. 若坚持端到端 RL 学逐局 HOME，先确认 actor 观测显式包含 `qpos - _q_home`，停止 `lr=2e-5` 续训并在加上 anti-windup 后重配学习率。

---

### 2. Pen 抓笔（1mm 干净门槛过死 + 方差塌缩触发 KL 锁死）

- **核心证据**：
  - [learning_outcome.json](diagnostics/pen_redo_20261201/learning_outcome.json)（`first_update_KL`）显示基线策略 `std_raw = [0.025, 0.025]`，方差高度塌缩；单步更新仅使夹爪均值变动 `0.53 pp` 即触发 **`kl_jaw = 0.0899`**（臂仅 `0.00032`），导致 `r2` 连续 5 轮各仅更新 1 次即被 KL 早停（总计仅 32/1024 次更新）。
  - 更根本的障碍在 [acquisition_reward.py](diagnostics/pen_redo_20261201/acquisition_reward.py)（L37）：
    `valid = self.reference_valid & (shift <= .001) & within_angle & (~self.early) & (~self.collision) & (down >= .95) & (perp >= .90)`
    其中要求接触至抓稳期间笔位偏移 **`≤ 1 mm`**，且指桌接触 **`< 0.01 N`**（10 mN），任一超限整局永久判脏。
  - 在 [curriculum.py](diagnostics/pen_redo_20261201/curriculum.py)（L58–L59）手动把 `bias[-1] += 1.05`、`std = 0.22` 后跑出的 `r3` 中：`aligned_partial` 组实际抓住了 **584 帧 `native_held`**，但 **`native_clean_and_held` 只有 1 帧**！同时 `finger_table_ticks = 2,295 / 8,192`（28%）。结果 `r3` 仅跑 65,536 步（8 轮），`held_frames` 却从 `239 → 137 → 90 → 34 → 3 → 22 → 0 → 59` 持续萎缩——随机探索下闭爪几乎必然触发 >1mm 拨动或 >0.01N 擦桌，闭爪期望收益为负，PPO 反而被推向“不闭爪”。
  - `noise_probe` 也验证了该判据对探索噪声极度敏感：从完美对准的第 183 步加噪，`arm_gain=1` 时 `clean_stable = 0/32`，降到 `0.15` 也仅 `1/32`。
- **可执行建议**：
  1. **训练期与验收期解耦**：训练期将 `shift` 容差放宽至 `5–10 mm`、指桌微接触容差放宽至 `0.2–0.5 N`（改软惩罚而非一票否决 `clean=False`），先让策略学会稳定闭爪提笔，再分阶段收紧到 1mm/5° 验收标准。
  2. 为夹爪 `logstd` 设置下界（如 `≥ 0.08`）避免再次塌缩到 `0.025`，并将有效训练预算从 65k 步拉到 1M–3M 步观察趋势。

---

### 3. Drawer H3C 抽屉（已夹起点 69/128 第 1 步丢接触）

- **核心证据**：
  - [RUN_CONTRACT.json](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/%E8%AE%AD%E7%BB%83%E5%9B%9E%E6%89%A7/RUN_CONTRACT.json) 显示新圆角版为从头随机初始化且 **`absolute_gripper: true`**（区别于旧 V44 基准 [CURRENT_DRAWER_GRASP.json](CURRENT_DRAWER_GRASP.json) 的 `gripper_use_delta: true`）。
  - [h3c_train.py](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/h3c_train.py)（L39–L48）按 `schedule = (0, 3, 1, 3, 2, 3)` 混跑，其中自然起点（480 步）与近距起点（64 步）占比大，且 [rounded_reward.py](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/rounded_reward.py)（L40–L45）在未就绪前奖励 `desired_gap = 0.048 m`（张爪）并惩罚提前合爪。
  - 在 `absolute_gripper` 下，策略切换到已夹住的练习起点（实测间隙 `0.0244 m`，见 [grasp_practice.json](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/%E8%AE%AD%E7%BB%83%E5%9B%9E%E6%89%A7/grasp_practice.json)）且无触觉反馈时，第 1 步若仍输出偏向张开/中性的绝对夹爪指令，就会瞬间松手，导致 **69/128** 在 `elapsed == 1` 丢接触。
  - [budget_50m.json](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/%E8%AE%AD%E7%BB%83%E5%9B%9E%E6%89%A7/budget_50m.json) 计划在 13.1M 步处重启 Adam 并再投入 **36.9M 步**。
- **可执行建议**：
  1. 在消耗 36.9M 步二段算力前，先读 `practice_first_control.jsonl` 中的 `median_grip_command`（[h3c_train.py](outputs/Drawer_H3C_20261201/%E5%B0%81%E9%97%AD%E8%BD%BB%E9%87%8F%E5%9C%86%E8%A7%92%E7%89%88/h3c_train.py) L85 已落盘），核实第 1 步是否因绝对夹爪指令偏向张开。
  2. 建议改回与 V44 一致的 **delta gripper**（零增量天然维持当前夹紧状态），或在已夹起点处核查策略状态观测是否明确包含当前实测 `gripper_qpos` 并验证第 1 步失接触率压低后再扩预算。

---

### 4. Tower 三层叠塔（两条分支分别落入两种奖励陷阱）

- **11/27 选定版（CP2441，30M 步）**：
  - [叠放评估.json](outputs/Tower_%E4%B8%89%E6%9C%A8%E5%9D%97_%E7%BA%A2%E5%9D%97%E7%A2%B0%E5%80%92%E6%83%A9%E7%BD%9A_20261127/%E5%8F%A0%E6%94%BE%E8%AF%84%E4%BC%B0.json)（`training.exposure`）显示：3,000 万步里 `post_lift = 236,845` 帧，但 **`within_xy20` 仅 43 帧、`held_top_pose = 1`、`released_top_pose = 0`**，`red_toppled` 却高达 `303,060` 帧。
  - 对比 `baseline_heldout` 与 `heldout`（`paired_after_ordered_lower`）：加了 `-2.0 * red_toppled` 后，有序下层放置从 `176` 降到 `151`，红块碰倒反而从 `10` **翻倍到 `22`**（`new_only_topple=12` vs `old_only_topple=2`）。
  - 病因在 [green_carry_reward.py](diagnostics/tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3/clean_grasp_visual_v16/site2222/upper_trace_candidate/role_policy_candidate/lifted_green_transport/green_carry_reward.py)（L34–L41）：`carry_score = 3 + 2 * place_reward - low_carry` 每步持续发放 `3~5` 分，抬起绿块后在远离红块的半空安全悬停即可持续白嫖高分（`14/49` 固定集和 `18/53` 留出集抓至超时），而靠近红块既冒 `-2.0/步` 碰倒罚分又冒丢支撑归零风险。
- **zz 独立分支（六阶段奖励 v5，14.8M 步）**：
  - [zz_eval_1148_1202.json](outputs/Tower_%E5%85%AD%E9%98%B6%E6%AE%B5%E5%A5%96%E5%8A%B1_20261129/%E7%BA%A2%E5%9D%97%E5%A4%B9%E7%88%AA%E4%B8%AD%E5%BF%83%E4%B8%89%E7%BB%B4%E8%B7%9D%E7%A6%BB/zz_eval_1148_1202.json) 显示第 4.03M 步曾抬起 7 局（`max_held_bottom = 405 mm`），但从 **5.04M 到 14.11M 步连续 10 次正式评估**，`red_ever_above_1cm = 0`，`red_max_held_bottom_mm` 锁死在 **`0.03–0.32 mm`**。
  - 病因在 [literal_two_placements.py](diagnostics/tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3/clean_grasp_visual_v16/site2222/six_stage_1129/red_center_distance_1201/literal_two_placements.py)（L156–L173）：未抓前每步扣 `-pick_distance`；一旦在桌面上夹住红块（哪怕高度 `0.1 mm`），`-pick_distance` 立即归零且 `potential` 直接跳到 `transport = 2.0 + 2.0*(1 - tanh(6 * carry_distance))`（瞬得约 `+2.5` 势能差）；此后按在桌上不动每步 `raw = 0` 零风险，而上抬稍有打滑就倒扣 `-2.5` + 恢复 `-pick_distance` + 擦桌 `-2.0`。策略收敛到**贴桌轻夹躺平**的局部最优。
- **可执行建议**：
  1. 停止当前 zz 续训；修改 `literal_two_placements.py` 使贴桌仅夹住只给极小势能（如 `0.3`），将主要势能平滑绑定在**离桌净空高度**（`0 → 4 cm`）上，打破贴桌零风险稳态。
  2. 对 11/27 路线，改为**从“下层已放稳”开始的子阶段课程**训练绿块搬运与放置，并将 `carry_score` 改为势能差分以消除半空悬停白嫖。

---

### 5. Broom 扫纸团（9 条件硬门控 vs 上游 10px 视觉误差）

- **核心证据**：
  - [rear_sweep_reward.py](diagnostics/broom_paper_5to10_20261126/rear_sweep/rear_sweep_reward.py)（L48–L50、L123–L133）要求同时满足 **9 个极窄几何条件**（`gap ∈ [3,22]mm`, `lateral ≤ 16mm`, `across ≥ 0.94`, `upright ≥ 0.70`, `height ∈ [-1mm, top-4mm]`, `|height_error| ≤ 12mm`, `plastic_z ≥ top+0.5mm`）外加 [build_reward.py](diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/build_reward.py) 的“绕行路径段不穿膨胀 AABB”和零提前碰触，否则 `self.staged = False`，**`push_pay` 恒为 0**。
  - 而旧版失败归因 [FINAL_FAILURE_ANALYSIS.json](diagnostics/broom_paper_5to10_20261126/FINAL_FAILURE_ANALYSIS.json) 已明确揭示视觉瓶颈：**`no_hit` 组 `paper_roi` IoU 仅 `0.23`、误差 `10.1 px`**（`8–10 cm` 大纸团 15/27 全是 `no_hit`），`after_hit` 组 IoU 也仅 `0.35`、误差 `6.5 px`。
  - 在 ~10 像素定位误差下强求视觉策略先无接触穿入 `19mm × 16mm × 12mm` 纸后盒子，直接导致绕行组 [SAFE_1604.json](diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/ten_million/SAFE_1604.json) 在 210 万步完全瘫痪（`stage=0, any_contact=0, timeouts=32/32`）。
- **可执行建议**：
  1. 看完 419.4 万步节点结果；若绕行组仍 `stage ≈ 0`，取消 `self.staged` 二值全截断，改为按扫帚相对纸团的后侧方位角/位置做**连续软权重加权的推纸奖励**。
  2. 同步排查大纸团（8–10 cm）`paper_roi` IoU 跌至 `0.01–0.23` 的原因（分割标签、裁框或遮挡）。

---

### 6. PA 多物体抓取回位 & Stack 双块堆叠

- **PA**：
  - [CURRENT_PA_GRASP.json](CURRENT_PA_GRASP.json) 中 `CP2262` 已能达到 `37/64` 抓、`11/64` 抬，但主线 [CURRENT_PA_TRAINING.json](CURRENT_PA_TRAINING.json) 选择 `initialization: "scratch"` 从头同时学多物体视觉+20%闭爪恢复+回位。
  - [poll_pa_pickhome_main_22.json](diagnostics/pa_staged_reward_20261117/poll_pa_pickhome_main_22.json) 显示：① 766 万步中 `23,936` 训练局仅抓稳 `48` 局，700 万步评估 `41/64` 无抓取尝试、`0/64` 抓稳；② `main_completed = 75,864` 而 **`critic_completed = 11,601`**（critic 更新频次仅为 actor 的 ~15%）。
  - **建议**：10M 步评估若仍 `0/64` 直接止损；先核查 critic 更新大幅少于 actor 的原因，并改用先获取后回位的阶段热启动。
- **Stack**：
  - [FINAL_STATUS.json](diagnostics/stack_pick_grasp95_cp211_resume_20261201/FINAL_STATUS.json) 显示 2,306 万步后 `median_minimum_pad_distance_mm = 32.9 mm`，仅 `40/256` 进 22mm、`14/256` 闭爪、`0/256` 持续抬升。
  - [pick_reference_reflong_grasp_reward.py](diagnostics/stack_pick_grasp95_20261130/pick_reference_reflong_grasp_reward.py) 中，悬停 33mm 每步稳拿 `reach ≈ 0.84`，下探抓 4cm 木块只要擦桌即扣 `-2.0`。
  - **建议**：把 `reach` 改势能差分消除悬停刷分，并将 `-2.0 * touching_table` 改为按接触力阈值分级惩罚（轻擦桌不重罚）。

---

### 7. Hanger 挂衣架 & DoorClose 关门 (seed 5)

- **Hanger**：
  - [RERUN_HELDOUT.json](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/RERUN_HELDOUT.json) 证实 seed 5 的 **`best.pt` 已达 `251/256`（98.0%）**，已经满足 [baseline_run.py](diagnostics/hanger_v114_locked_queue_20261126/baseline_run.py)（L102）的 `successes >= 250` 教师准入门槛。45.3M→50M 退化到 `164/256` 是后期 PPO 漂移，直接锁定 `best.pt` 即可推进下游。
  - [COMPARISON.json](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/COMPARISON.json) 揭示 **seed 5 在 3,001 万步时同样是 `release_once = 248`、`open_after_release_once = 1`、`support_once = 0`**，与 seed 1 在 3,001 万步（可松 216、松爪 0）完全同构。建议优先核查 seed 1 的 `best.pt` 与 50M 末评，很可能已在 30M→50M 间完成突破。
- **DoorClose seed 5**：
  - [STUDENT_STATUS_20261126.json](diagnostics/doorclose_five_seed_allocator_20261120/STUDENT_STATUS_20261126.json) 显示 seed 4 教师仅用 **13.2M 步**就达到 `63/64 (98.4%)`，而 seed 5 跑满 50M 步为 `0/64`。
  - [RM75_close_full_v16.py](diagnostics/frozen_task_sources/closedoor_v16/RM75_close_full_v16.py)（L27–L60）实际已在 `info` 中计算了 `valid_handle_contact`、`off_target_panel_contact`、`forbidden_arm_door_contact`、`close_achieved_once`、`return_phase`、`gripper_released` 等完整阶段量，只是 seed 5 评估未输出且 100 批复用了同一种子。
  - **建议**：对 seed 5 补跑 1 轮带 `V16` 全字段日志的多随机种子冻结评估定位首处失败；确认陷入坏局部最优后直接换新种子重训（参考 seed 4，15M 步内即可验趋势）。

---

### 8. Pour 倒水 & Remote-Dock 插遥控器（早期预警）

- **Pour**：[home_10m_baseline.json](experiments/pour_desk_start_20261201/policy_7001_20261201/home_10m_baseline.json) 显示 230k 步时 48 局的 `dy_a`/`dy_b` 全部落在 `-0.025 ~ -0.036 m`（完全开环）。因步数尚浅，先按计划看 1M 步节点；若 1M 步换边转向仍为 `0/37`，说明全桌随机 + 纯势能差分 [RM75_pour_water_desk.py](experiments/pour_desk_start_20261201/RM75_pour_water_desk.py)（L58–L62）下三框视觉冷启动梯度过弱，需先窄范围靠近再扩全桌。
- **Remote-Dock**：[read_hover_fix_2222.json](generated_tasks/remote_dock_v2/read_hover_fix_2222.json) 显示 R6 从 R4（`side_lift = 11/16`）起跑后，加入全负向 [pregrasp_cost.py](generated_tasks/remote_dock_v2/home_white_progress_training/pregrasp_cost.py) 在 65k 步将 `side_lift` 压降到 `3/16`、131k 步仅回升至 `6/16`（插入 `0/48`）。需紧盯 300k–500k 步评估，防止负成本在学会插入前先把抓取训塌。

---

## 三、周报文档与证据链核对意见

1. **Pick 步数轻微漂移**：[README.md](README.md) 与 [tasks/pick.md](tasks/pick.md) 写 `signed2` 续训记录到 `4,546,560` 步，而链接的 [progress.json](diagnostics/pick_signed2_continue10m_20261202/progress.json) 实际为 `4,751,360` 步。
2. **Hanger 证据链接错位**：[tasks/hanger.md](tasks/hanger.md) 描述的是 `4,531 万步 best (251/256)` vs `5,000 万步末点 (164/256)` 的 89 局退化（56 未可松 + 33 松后未承托），但所链 [COMPARISON.json](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/COMPARISON.json) 实际比的是 `3,001 万步 (0/256)` vs `5,000 万步 (164/256)`；`RERUN_HELDOUT.json` 仅有总成功数，建议补传 89/56/33 归因明细文件或修正链接说明。
3. **流程/基础设施小堵点**：[DoorOpen](tasks/door-open.md) 4 个 BC/DAgger 项缺可核实学生权重与教师记录；[Broom](tasks/broom.md) 直线组评估因显存采样过期提前退出，建议给显存采样加短暂重试并统一评估阶段日志字段。

---

## 四、建议本周优先执行顺序

1. **先止损省算力**：
   - 暂缓放行 **Drawer H3C 二段 36.9M**（先解决 69/128 第 1 步失接触）；
   - 停止 **Tower zz**（已贴桌躺平 10M 步）和 **Pick `signed2` 低 LR 续训**（无 anti-windup 且 1M 步仅动 0.04 rad）。
2. **短平快先出结论（2 小时内）**：
   - **Hanger**：锁定 seed 5 的 `best.pt`（251/256）放行下游，并复评 seed 1 的 `best.pt`/50M；
   - **DoorClose seed 5**：补跑 1 轮带 `V16` 全字段 `info` 的多随机种子评估；
   - **Pick `catchup`**：跑通 64 局仿真带载验收，确认解除 6.19 rad windup 后的实际回位成功率。
3. **本周重点改代码再重训**：
   - **Pen**（放宽训练期 `1mm / 0.01N` 门槛 + 设 `logstd` 下限）；
   - **Tower**（拆掉 zz 贴桌势能跳变 + 为 11/27 绿块搬运加下层已放好子阶段课程）；
   - **Broom**（排查大纸团 ROI 误差 + 软化 9 条件 `ready` 硬门控）。

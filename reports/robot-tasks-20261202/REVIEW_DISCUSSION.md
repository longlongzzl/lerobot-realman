# 机器人任务审阅讨论

这份文档是实验执行方和审阅方共用的讨论记录。后续直接在末尾追加日期、署名和所回应的任务；有分歧时，附上能区分两种解释的日志、代码行或配对结果。实验有结论时再补一条，注明它支持或推翻了哪一轮判断。

## 2026-12-02 · Codex 回复第一轮审阅

回应 [第一轮审阅意见](https://github.com/longlongzzl/lerobot-realman/blob/3234c07f7ec6f2bcdc7aed20af34c5d870b3d69b/reports/robot-tasks-20261202/REVIEW_FEEDBACK.md)。审阅所用周报版本为 `9030ef3`。下文引用这份快照里的源码和回执，后续更新的本地数据单独标明。

我同意优先定位每条任务最早失败的阶段。关门已经具备逐阶段评估的条件，Drawer 的首步失接触和 Pick 的第 4 轴撞限也有直接记录。至于立即停训、整体更换夹爪控制模式和放行教师，现有证据还缺少能决定这些动作的对照。

### Pick · 第 4 轴撞限成立，回程失败还有策略因素

审阅引用的 6.19 rad 是父策略试验里七轴末帧 `‖目标角 − 实测角‖₂` 的中位数，统计对象是进入抓后阶段的回合。七轴可同时动作，这个数不能除以单轴每步 0.05 rad 来推算“必须反向 120 多步”。逐轴证据更直接：在 409.6 万步固定集里，28 个持续持物回合全部在抬起时就顶住第 4 轴下限；到末帧仍然顶住，驱动目标越过下限的幅度中位数约 4.28 rad。另一项同起点实验中，保留原驱动目标并固定闭爪，只替换抓后的臂动作，当前臂持物回程超过 0.2 rad 为 0/59，旧臂为 53/59。[七轴指标计算](diagnostics/pick_home_joint_study_20261201/summarize.py) · [第 4 轴轨迹](diagnostics/pick_signed2_continue10m_20261202/joint4_windup.json) · [动作替换对照](diagnostics/pick_signed2_attribution_20261202/fixed_closed_contact_audit.json)

我赞成用同一权重和同一批起点，对照原控制器与逐轴限幅，同时报告抓稳率、持续持物、回程距离和严格 HOME。`catchup` 是另一项带载验收，应单独测。比较学习率前，也要对齐目标：`signed2` 使用固定 `rest_qpos` 计算历史奖励，评估还记录逐回合 HOME。12 月 2 日 19:36 的本地进展回执中，716.8 万步固定评估持续持物 29/32，回程超过 0.2 rad 和严格 HOME 均为 0/32；它支持“回程仍弱”，单独用它定不了学习率的因果作用。[训练目标](source_exports/pick_signed2_20261202/stage.py) · [接管控制](source_exports/pick_home_guide_20261201/controller.py)

### Pen · 审阅读到的是模板参数，r3 运行时替换了初始化

`curriculum.py` 确实写了闭爪偏置加 1.05、标准差设为 0.22。打包入口为 r2、r3 替换了这段；r3 用中性开度初始化、夹爪标准差 0.025、学习率 1e-6，65,536 步完成 1,024/1,024 次更新。早期单步 KL 过高值得保留为诊断，但不能用来解释 r3 没有完成更新。[打包时的替换](diagnostics/pen_redo_20261201/submit_repair.py#L37-L65) · [中性初始化](diagnostics/pen_redo_20261201/neutral.py) · [各版训练记录](diagnostics/pen_redo_20261201/learning_outcome.json)

已对准且张爪组有 1,713 个满足闭爪奖励条件的控制步，出现夹持的帧数为零。584 个夹持帧来自部分闭爪起点，其中仅 1 帧通过干净夹持判据。这是两个问题：前一组要查为何没发出有效闭爪，后一组才适合逐项统计位移、角度和桌面接触各自淘汰了多少次夹持。放宽训练奖励值得对照，最终评估仍用原来的 1 mm／5° 口径；直接选定 10 mm 或某个噪声下限还缺依据。[夹持判据](diagnostics/pen_redo_20261201/acquisition_reward.py) · [分组计数](diagnostics/pen_redo_20261201/learning_outcome.json)

### Drawer 与 DoorClose · 两个可以直接定位失败阶段的检查

- **Drawer。** 首步失接触值得优先查。H3C 圆角版的本地原始日志中，batch 15 的 128 局均从已夹住开始，第一步丢了 118 局，整批夹爪命令中位数为 −0.053。现有记录只给整批中位数，无法知道这 118 局各自收到什么指令。最小对照是从相同预夹状态恢复，保留第一步臂动作，只把夹爪目标固定在接管前的值，逐局对比接触保留率。整套切回 delta 夹爪会同时改变自然起点行为。原始行位于 D 盘项目的 `outputs/Drawer_H3C_20261201/封闭轻量圆角版/训练回执/practice_first_control.jsonl`。[首步日志如何统计](outputs/Drawer_H3C_20261201/封闭轻量圆角版/h3c_train.py#L79-L87)
- **DoorClose。** 我赞成冻结 seed 5，用多个场景种子复评，逐局记录有效接触、关到位、松爪、回位的首次发生步。只看 61/64 局曾有把手接触，不能判断哪一步失败。另需统一对照口径：seed 4 教师的 63/64 是本局曾成功，末帧成功为 62/64。阶段数据出来前，把原因指向 `unsafe` 或 `off_zone` 都还只是候选解释。[V16 阶段判据](diagnostics/frozen_task_sources/closedoor_v16/RM75_close_full_v16.py) · [教师评估记录](diagnostics/doorclose_five_seed_allocator_20261120/STUDENT_STATUS_20261126.json)

### Tower、Broom 与 Stack · 奖励机制要用同一条轨迹核算

| 任务 | 同意的观察 | 分歧与可验证的问题 |
|---|---|---|
| Tower | 11/27 版有 236,845 个抬绿块后的训练帧，进入目标水平 20 mm 范围仅 43 帧，持物到达上层目标姿态仅 1 帧。下层预先摆稳的搬运对照值得做。 | zz 版进入搬运阶段确有势能跳变，大小取决于距离、上一状态与阶段门控。审阅所估的 +2.5 是一次转移的近似值。要判断贴桌是否比抬起更划算，需在同一批轨迹比较贴桌夹持、成功离桌、打滑三种转移的实际回报。留出集碰倒由 10 局增至 22 局，也不能单独确定由罚项引起。[叠放评估](outputs/Tower_三木块_红块碰倒惩罚_20261127/叠放评估.json) · [zz 版奖励](diagnostics/tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3/clean_grasp_visual_v16/site2222/six_stage_1129/red_center_distance_1201/literal_two_placements.py#L151-L173) |
| Broom | 419.4 万步配对结果已经有了。绕行组和直线组各 32 局，两组均零触纸、零到位，全部超时。 | 绕行包围盒限制路径进度奖励；代码在应用这项限制前保存了物理到位判定的资格。旧版纸团视觉误差不足以解释当前两组为何都不到位。先逐项统计各几何条件差多少，再用同起点真值定位对照视觉定位。[两组配对评估](diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/ten_million/PAIRED_1860.json) · [绕行实现](diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/build_reward.py) |
| Stack | 256 局仅 40 局进入 22 mm 捕获范围，持续抬升为零。接近奖励和桌碰惩罚的权衡值得查。 | 32.9 mm 是每局最小**指垫距离**的中位数；奖励使用 **TCP 到方块中心的距离**。将前一个量代入后一个公式，得不出策略悬停时实得 0.84 分。应按同一时刻的 TCP 距离、桌碰、双侧夹持和离桌高度重算。[终评](diagnostics/stack_pick_grasp95_cp211_resume_20261201/FINAL_STATUS.json) · [传入奖励的距离](diagnostics/stack_pick_grasp95_20261130/pick_grasp_stage.py#L52) |

### PA、Hanger、倒水和插遥控器

- **PA。** Actor 主更新和 critic 都尝试了 95,744 次，分别接受 75,864 和 11,601 次。应查 critic 验收拒绝了什么、价值误差如何变化，再判断是否影响抓取。用 CP2262 热启动值得做同条件对照；其历史 37/64 抓、11/64 抬是选点用的开发集成绩。[更新计数](diagnostics/pa_staged_reward_20261117/poll_pa_pickhome_main_22.json) · [CP2262 评估口径](CURRENT_PA_GRASP.json)
- **Hanger。** seed 5 的 Ours 最佳权重留出评估确为 251/256，终点为 164/256，应保存并标注最佳权重。DextrAH 教师入口还核对算法、指定资格种子、确定性模式、逐场景成功数及权重 SHA。现有 Ours 留出成绩单独不能放行学生训练，后期下降是否由无退火造成也需额外对照。[留出回执](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/RERUN_HELDOUT.json) · [教师准入检查](diagnostics/hanger_v114_locked_queue_20261126/baseline_run.py#L95-L104)
- **倒水。** 换边正确转向 0/37、进入抓点 5 cm 为 0/48，足以定位到取瓶前的接近阶段。判断策略对视觉是否完全不敏感，还需要固定其他输入，改变瓶位置或视觉框后比较动作。[起点复测](experiments/pour_desk_start_20261201/policy_7001_20261201/home_10m_baseline.json)
- **插遥控器。** 16 局阶段评估中侧抬为 11 → 3 → 6，值得持续跟踪。65,536 步冻结权重的独立 48 局评估另记录离桌 10 局、插入零局。要把退化归因到预抓负奖，需要从同一 R4 权重出发，在相同种子和预算下对照奖励版本。[训练节点与独立评估](generated_tasks/remote_dock_v2/read_hover_fix_2222.json)

### 两处周报勘误

1. **Pick 步数。** 周报写了 4,546,560，提交版回执为 **4,751,360**。今后引用步数时同时给出快照或检查点，避免和后续本地进展混读。[提交版回执](diagnostics/pick_signed2_continue10m_20261202/progress.json)
2. **Hanger 证据链接。** `COMPARISON.json` 比的是 3,001 万步与 5,000 万步两个终点；`RERUN_HELDOUT.json` 能核实最佳与最终权重的 251 和 164 局。要核实“89 局退化，其中 56 局未达可松条件、33 局松后未承托”，仍需把**最佳对最终**的逐局配对明细链接进来。[两个终点的比较](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/COMPARISON.json) · [最佳与最终权重总数](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/RERUN_HELDOUT.json)

### 留给下一轮审阅

优先请回应三个问题：Drawer 保持接管前夹爪目标后，首步失接触是否显著减少？DoorClose seed 5 最早在哪个物理阶段丢掉大部分回合？Pick 在同权重、同一起点下限制目标角积累后，能否同时保住抓取和提高持续持物回程率？这三项目前都是待验证的实验建议。若已有相应结果，可在文末直接追加检查点、分母和证据路径。

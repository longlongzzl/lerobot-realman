# 机器人任务周报 · 2026-11-26 至 2026-12-02

审阅交流见[第一轮审阅意见](REVIEW_FEEDBACK.md)和[持续讨论记录](REVIEW_DISCUSSION.md)。

以下数字来自本地回执。训练步数、固定种子开发评估、自然起点留出评估分别记录。文件索引按项目相对路径排列，同目录可回查实现和记录。

| 任务 | 已完成或观察到的进展 | 当前问题和证据入口 |
|---|---|---|
| [Pick 抓取回位](tasks/pick.md) | 新旧奖励各微调 204.8 万步。3 个留出种子共 96 局，新奖励合格抬起 81 局、末帧持物 76 局，旧奖励为 79 局、75 局。两者共同持物的 66 局全部更接近 HOME，配对误差中位减少 0.249 rad。 | 两种奖励严格 HOME 均为 0/96。signed2 续训的本地回执记录到 4,546,560 步，4,096,000 步固定集持续持物 28/32、严格 HOME 0/32。[续训回执](diagnostics/pick_signed2_continue10m_20261202/progress.json) · [抬升与回位源码](source_exports/pick_liftshare_long_20261201/ours_pick_home_liftshare_7009_20261201_r1.py) |
| [PA 多物体抓取回位](tasks/pa.md) | 以 CP2262 的 v8 获取奖励和 20% 闭爪起点从头训练抓取回位，另有获取阶段续训对照。12 月 2 日主线到 7,659,520 步，最近 320 个训练回合抓稳 15 局。 | 约 700 万步固定评估尝试抓取 23/64，抓稳、抬升和持物回位均为 0/64。先在 10,004,480 步评估并暂停确认。历史木块 96.875% 为原纯抓取基线。[训练回执](diagnostics/pa_staged_reward_20261117/pa_home_progress_brief_22.json) · [配置](CURRENT_PA_TRAINING.json) |
| [Stack 双块堆叠](tasks/stack.md) | CP211 续训至 CP563，在 23,060,480 模型步正常结束。自然起点 256 局中，40 局进入 22 mm 捕获范围，14 局在该范围请求闭爪，14 局双指夹持至少 5 步，2 局末帧双侧持物。 | 持续抬升 0/256，离 95% 抓取目标仍有较大差距。空爪对照有 18/256 局重新抓稳至少 5 步。[终点回执](diagnostics/stack_pick_grasp95_cp211_resume_20261201/FINAL_STATUS.json) |
| [Tower 三层叠塔](tasks/tower.md) | 当前选定版本为 11 月 27 日红块碰倒惩罚版、原版 PPO、CP2441（29,995,008 步）。固定 256 局有序下层放置 149 局，有序绿块抬升 49 局，完整叠放 0 局。 | 绿块抬升后进入 20 mm 放置范围为零，31 局首次持物因失抓结束。另一条 zz 训练约 1,479 万步，最近正式评估红块连续夹持至少 3 步 8/256，抬升超过 1 cm 为 0/256。[选定版本](CURRENT_TOWER.json) · [zz 独立训练评估](outputs/Tower_六阶段奖励_20261129/红块夹爪中心三维距离/zz_eval_1148_1202.json) |
| [Pen 抓笔](tasks/pen.md) | 真值框 PPO 在 32 个普通留出起点中，6 局张爪接近至 15 mm，0 局接触或提笔。相同的 16 局由参考控制对齐后，PPO 夹爪仍未碰笔，最大闭合命令中位数约 21.4%。参考臂与参考夹爪组合为 16/16 干净夹持并提起。 | 接触前一帧作为奖励基准后，同轨迹认可的干净抓取从 13/16 到 16/16。短训 PPO 已完成 1,024 次更新，普通起点仍未学会闭爪夹持。[训练与动作对照](diagnostics/pen_redo_20261201/learning_outcome.json) · [奖励核验](diagnostics/pen_redo_20261201/correction_validation.json) |
| [Drawer 抽屉](tasks/drawer.md) | 固定 V44 自然起点抓把手基准，复核 V3/V33 接触、V42 拉开后动作和 V44 两种夹爪。新 H3C 大把手资料已出，封闭轻量圆角版首段训练 13,107,200 步。 | 11,796,480 步自然起点 32 局，最近距离中位数由 9.3 降至 4.3 cm，抓稳、拉开均为 0/32。最近 128 个已夹住练习起点有 69 个在接管第一步失去接触。5,000 万步方案第二段已启动，尚无新评估。[V44 基准](CURRENT_DRAWER_GRASP.json) |
| [Hanger 挂衣架](tasks/hanger.md) | V114 seed 5 的同起点配对中，约 4,531 万步最佳权重挂入 251/256，约 5,000 万步终点 164/256。89 局由成功转为失败，2 局反转为成功。 | 在 89 局退化中，56 局未达到可松条件，33 局实际松爪后未形成承托。原版 seed 1 在约 3,001 万步的证据仍指向松爪瓶颈，5,000 万步末评待核验。[seed 5 比较](diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/COMPARISON.json) |
| [DoorOpen 开门](tasks/door-open.md) | PPO、Squint、Ours 和 CFA/APC 消融的 seed 4/5 共 12 项通过 CPU 核验并登记，每项计划 256 局。 | BC、DAgger 的 seed 4/5 共 4 项均在低优先级准备队列，执行准入仍缺可核实的学生权重及对应教师记录。[原登记回执](diagnostics/dooropen_seed45_allocator_20261125/CANONICAL_REGISTRATION_20261126.json) |
| [DoorClose 关门](tasks/door-close.md) | DAgger seed 4 完成，独立评估末帧成功 44/64（68.75%），曾成功 46/64（71.875%）。seed 5 教师完成 49,995,776 步，末批 61/64 接触过把手。 | seed 5 的 100 批评估曾成功和末帧成功均为零，批次复用相同评估种子。日志缺阶段计数，无法定位第一处失败。BC 与 DAgger seed 5 仍缺合格教师。 |
| [Broom 扫纸团](tasks/broom.md) | CP1974 已做失败归因。新绕行组和直线组截至 12 月 2 日 15:05 分别训练约 537.4 万和 452.2 万步。 | 绕行组 209.7 万步节点评估 0/32，全部 500 步超时且无碰纸或到达纸后目标。直线组同节点评估重排，419.4 万步节点的两组评估待结果。[绕行 32 局评估](diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/ten_million/SAFE_1604.json) |
| [倒水 Pour](tasks/pour.md) | 用原三框视觉网络、HOME 起姿和全桌随机摆位续训。230,400 步恢复模型与 Adam，已确认走到 244,800 步，计划终点 10,000,800 步。另验证对齐时倾转 10° 的奖励进度由 0 变为 0.0667。 | 起点复测换边正确转向 0/37、到抓点 5 cm 内 0/48。按 100 万、300 万、500 万、1,000 万步复查取瓶与倒水。[起点评估](experiments/pour_desk_start_20261201/policy_7001_20261201/home_10m_baseline.json) · [奖励核验](experiments/pour_tilt_20261201/tilt_entry_result.json) |
| [套杯](tasks/cup-nesting.md) | 建立大小杯资产生成脚本、中空碰撞几何和冒烟检查，保留 STL 和 GLB。 | 已验证场景可运行，策略完整套入仍待评估。[任务与资产](generated_tasks/cup_nesting_20261130/README.md) |
| [插遥控器](tasks/remote-dock.md) | 修复 R5 空爪悬停持续加分。3,970 帧无接触近距离动作的奖励中位数由 +0.121 到 −0.075。R6 在 65,536 步冻结评估中双指侧夹 11/48、离桌 10/48，后续训练推进至 196,608 步。 | 插入 0/48。[奖励与评估回执](generated_tasks/remote_dock_v2/read_hover_fix_2222.json) |
| [Target 目标抓放](tasks/target.md) | 单种子演示验证手选物体、抓起、手选位置、放稳脱离接触。第 67 步成功后按原生终止条件停止。 | 尚未进入放置后回 HOME 阶段。替身反例是在构造 RGB 序列中连续 5 帧被误接受，分母为帧。全自动实例识别需要真实独立试验。[实例身份夹具](diagnostics/full_task_closure_20261109/parallel_review_20261110/target_grasp/identity2146/run_cpu_cases.py) |
| [Ball 归档](tasks/ball.md) | 归档双槽手柄生成脚本与名义网格检查，槽口宽 28 mm、每侧深 3 mm。 | Ball 保持永久 hold `user_abandoned_ball_no_retry`。双槽打印件的实物配合待核验。[手柄生成源码](outputs/Ball_双槽手柄_20261125/make_dual_slot_handle.py) |
| [巡检、D 盘与泰山派](tasks/operations.md) | 12 月 2 日 18:33 快照显示调度建议为 0，zz 在该快照处于 hold。 | 调度快照只反映采样时刻。D 盘维护另清理同小时重复的历史快照，主要一批释放约 10.02 GB。 |
| [泰山派 RK3566](tasks/operations.md) | 已定位官方 Buildroot HDMI 镜像 `hdmi_20230915_update.img` 及 TF 启动文档。 | 仍待实物启动和读回结果确认闪存焊接情况。 |
| [MicroDuck](tasks/microduck.md) | 已定位原始系统镜像，完成关节目标离线对照。 | 实机差异仍需复测，还原后需迁移设备配置。 |

## 文件索引

[FILES.txt](FILES.txt) 列出快照所含源码、配置、评估回执和少量可直接使用的几何资产。常规收录范围为 D 盘项目中 11 月 26 日起修改的任务文件。各任务页面列出可以直接复查的源码和实验记录。补录了仍位于临时目录的 Pick 入口、Target 复核源码与 Ball 打印交付。运行训练和评估需要原仿真环境、对应依赖及检查点。checkpoint、视频、大型压缩包、原始巡检和调度通信缓存存于既有项目路径。

## 覆盖核对

2026-12-02 复核了当期活跃和已归档的 Codex 聊天，以及 D 盘项目下的任务目录。总览包含用户列出的全部 11 条主线，另有 Hanger、Target、套杯、Ball 历史归档、MicroDuck、巡检和设备维护。跨任务停滞审阅中的 Pick 回位实验和固定 HOME 复现，见 [Pick 分项](tasks/pick.md)。

源码和评估依据以文件索引为准。需要历史 checkpoint、原始视频、完整远端验证日志或者设备镜像的复现，仍需访问各分项引用的原有存储。关门 seed 4/5 的最终原始验证日志位于训练机，分项记录了已核对的指标和本地判据源码。

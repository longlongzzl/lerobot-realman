RM75 Pick 持物回 HOME · 工程包
2026-12-01 | PyTorch 2.6 + NumPy | 已在项目 D 盘 CPU 环境复核

如果 HOME 是固定的机械臂休息姿态，先用 Gold。
----------------------------------------------------------------
已有本地权重
D:\codex_project\机器人\diagnostics\latency_review_20261030\roi_cause_audit\reflong_std_20261025\latest_ckpt.pt
SHA256 0536c20757dc0cc8fa38b0d3b97a0bbe224de9999c8ba26ae4102448dfc24b30

这个权重已把抓取和回位学进同一策略，按原 RM75ERefHome-v1 运行。
固定 HOME 七轴弧度为 (π/2, 0, 0, −π/2, 0, −π/2, π/3)。
gold_eval.sh 的头部列有冻结环境及调用参数。该脚本用于原 22 仿真运行时。
两套原评估末帧严格通过 203/256、204/256。7 个有逐帧数据的历史种子里，
177/224 局从首次合格抬起至末帧连续满足原持物判据且严格结束。
原持物判据用物体中心高度减标称半边长、双侧夹持和手桌检查，不含物体桌面支撑力。

如果 HOME 是每局仿真重置后的实测姿态，使用以下接口。
----------------------------------------------------------------
在已有的 20 Hz Pick 推理循环里，把本包目录加到 Python 模块搜索路径。
稳定夹持父策略保留原来的观测预处理、视觉模型和 actor；只在切换后替代输出。
使用原先评估的 control_mode = pd_joint_target_delta_pos、arm_action_scale = 1、
gripper_action_delay_max_steps = 0。七轴增量 ±1 对应驱动目标每步 ±0.05 rad。
第 8 维是绝对夹爪角映射，+1 对应 0.91 rad。输入角度单位为 rad，高度单位为 m。

本地父权重
D:\codex_project\机器人\diagnostics\pick_home_joint_study_20261201\parent_full_hold.pt
SHA256 8471e2804ad818e425804d505bf25fb42409a2cd6943ce19ce6fe7bd6f6d7215
自带适配器 home_adapter.pt
SHA256 5a7964d10f478a769dab43b246fd34481036f2984db746428af31d693f0a7fc7

    from adapter_base import verify_file, PARENT_SHA
    from controller import CarryHome
    verify_file(parent_path, PARENT_SHA)
    agent.load_state_dict(torch.load(parent_path, map_location="cpu", weights_only=True), strict=True)
    agent.eval()
    # agent、env、观测变换与原 Pick 运行时相同，torch 已导入。
    obs, info = env.reset(seed=seed)
    u = env.base_env
    arm = u.agent.controller.controllers["arm"]
    hand = u.agent.controller.controllers["gripper"]
    ctrl = CarryHome(mode="original", device=u.device)
    ctrl.reset(arm.qpos.clone())  # [N,7]；重置完成后逐环境实测保存
    with torch.no_grad():
        for tick in range(320):
            a_parent = agent.get_action(obs, private_state=None, deterministic=True, alpha=1.)
            g = hand.qpos[:, hand.control_joint_indices].reshape(env.num_envs, -1)[:, 0]
            a = ctrl.step(a_parent, arm.qpos, arm._target_qpos, g, u.agent.tcp.pose.p[:, 2])
            obs, reward, term, trunc, info = env.step(a)

例子用于固定长度评估且自动重置已关闭，采集物理状态应在 step 后、reset 前。
有异步重置的循环须在每次实际 reset 后、下次动作前调用
ctrl.reset(arm.qpos.clone(), lanes=done_mask)，done_mask 为 [N] 布尔张量。
ctrl.on 为各环境是否已切回位；catchup 的 ctrl.moving 表示已开始共享轨迹。

两种回位模式
----------------------------------------------------------------
original 重用冻结门控和拟合的关节动作表。三个留出种子 7、13、5 局严格通过，
合计25/96。当时记录仅支持末帧判定，全程持物未追踪。
catchup 维持同一门控与夹爪。先锁住接管瞬间实测姿态，以普通动作将旧 drive 追回来；
全部七轴每轴差≤0.025 rad 连续3步，再沿同一五次曲线回 HOME。最低55个控制步，
路径上最大参考增量≤0.025 rad/步。没有对物体、机器人关节或底层驱动直接赋值。
若驱动一直追不上，控制器停在接管姿态的参考；应检查每轴目标、限位与动作尺度。
动作回放与参考轨迹的代数校验已通过。对 catchup 的带载成功率还没有物理仿真结果。

本地检查、归档与验收
----------------------------------------------------------------
在解压目录运行 python verify.py。此操作做1,280组原控制器动作/相位对照、同步轨迹
指令自检和验收边界检查；默认 D 盘权重存在时同时校验。权重在其他位置可指定
python verify.py --parent <稳定抓取权重> --gold <固定HOME权重>。
reference_frames.npz 为 4 条归档状态序列及冻结旧实现的开环期望动作，不含新策略反馈。
audit_replay.py、evidence.json 来自同一批 64 局自然起点，含逐局指纹、触桌时间、FK 比对。
按脚本 --help 指定数据，可重新计算这份 JSON。original_results.json 保留 96 局原始统计。
score.py 的 score_episode() 接收一局重置前的帧序列，力单位 N，速度 rad/s，
cube_bottom_height(center_z, quat_wxyz, half_size) 可求旋转后最低顶点。bilateral 传同帧原始双侧接触；
关键字 stable_grasp 另传 info["home_stable_grasp"]（双侧接触、grasp_hold_steps≥3、手不碰桌）。
它从首次连续10帧抬起开始追踪：重新受到桌面支撑、双侧接触丢失或手碰桌都分别记录。
strict_end 要求末帧持物和回位稳定。uninterrupted_home 排除中途落桌、脱夹。
stayed_clear_home 还要求从合格抬起至末帧始终维持全部净空与接触条件。
高标准带载成功以 stayed_clear_home 为准，三个数并列报告。


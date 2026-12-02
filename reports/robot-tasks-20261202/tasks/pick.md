# Pick 抓取回位

[返回任务总览](../README.md)

## 目标

抓稳木块并抬离桌面，在持续持物和保持净空的条件下回到本回合 HOME。

## 这几天做了什么

把抬升持续奖励的一部分转给持物回程。12 月 2 日另做 signed2 两个父策略的同奖励、同步数对照，以及保持累计关节目标和固定闭爪的臂动作替换。

新旧奖励各微调 204.8 万步。3 个留出种子共 96 局，新奖励合格抬起 81 局、末帧持物 76 局，旧奖励为 79 局、75 局。两者共同持物的 66 局全部更接近 HOME，配对误差中位减少 0.249 rad。

## 当前问题

307.2 万步的配对留出集上，当前起点持续持稳 49/64，超过 0.2 rad 回程 0/64，旧起点为 27/64。两个起点严格 HOME 均为 0/64。固定闭爪、从同一抓后状态替换后续臂动作时，当前臂 0/59 局超过 0.2 rad，旧臂为 53/59。已有对照把差异缩小到抓后动作。两起点实际 PPO 更新为 7,737 和 9,535 次，续训是否缩小差距仍需观察。

两种奖励严格 HOME 均为 0/96。signed2 续训的本地回执记录到 4,546,560 步，4,096,000 步固定集持续持物 28/32、严格 HOME 0/32。[续训回执](../diagnostics/pick_signed2_continue10m_20261202/progress.json) · [抬升与回位源码](../source_exports/pick_liftshare_long_20261201/ours_pick_home_liftshare_7009_20261201_r1.py)

## 代码与证据

- [回位奖励与训练配置](../source_exports/pick_liftshare_long_20261201/ours_pick_home_liftshare_7009_20261201_r1.py)
- [signed2 续训入口](../source_exports/pick_signed2_continue10m_20261202/register.py)
- [同起点配对结果](../diagnostics/pick_signed2_attribution_20261202/parent_crossover.json)
- [固定闭爪动作替换](../diagnostics/pick_signed2_attribution_20261202/fixed_closed_contact_audit.json)
- [HOME 机制研究](../diagnostics/pick_home_joint_study_20261201/STUDY_SUMMARY.json)


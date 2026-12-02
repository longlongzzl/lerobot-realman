# Hanger 挂衣架

[返回任务总览](../README.md)

## 目标

对齐衣架到钩口、满足松爪条件、释放并保持末帧承托。

## 这几天做了什么

固定种子及环境编号匹配最佳与终点权重。逐局核对衣架初始位姿和相机 FOV，统计未触发可松、松后未承托及末帧成功。

V114 seed 5 的同起点配对中，约 4,531 万步最佳权重挂入 251/256，约 5,000 万步终点 164/256。89 局由成功转为失败，2 局反转为成功。

## 当前问题

seed 5 在约 5,000 万步到达可松的 198 局都实际松爪。约 3,001 万步的 seed 1 可松 216/256，实际松爪为零。用不同预算的两个观察来区分阶段瓶颈。

在 89 局退化中，56 局未达到可松条件，33 局实际松爪后未形成承托。原版 seed 1 在约 3,001 万步的证据仍指向松爪瓶颈，5,000 万步末评待核验。[seed 5 比较](../diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/COMPARISON.json)

## 代码与证据

- [基线入口](../diagnostics/hanger_v114_locked_queue_20261126/baseline_run.py)
- [评估入口](../diagnostics/hanger_v114_locked_queue_20261126/eval_run.py)
- [权重哈希与留出复评](../diagnostics/hanger_v114_reward_trends_20261130/seed5_50m/RERUN_HELDOUT.json)


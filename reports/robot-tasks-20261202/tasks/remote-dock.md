# 插遥控器

[返回任务总览](../README.md)

## 目标

从 HOME 接近桌上的遥控器，侧夹、抬起并插入白色底座。

## 这几天做了什么

R6 从 R4 权重续训，回放 R5 的近距离悬停轨迹，修正无接触加分并核验有效侧夹和桌面压物的奖励符号。

修复 R5 空爪悬停持续加分。3,970 帧无接触近距离动作的奖励中位数由 +0.121 到 −0.075。R6 在 65,536 步冻结评估中双指侧夹 11/48、离桌 10/48，后续训练推进至 196,608 步。

## 当前问题

冻结评估已经出现离桌，完整插入仍为零。物理预演另保存在回位项目。

插入 0/48。[奖励与评估回执](../generated_tasks/remote_dock_v2/read_hover_fix_2222.json)

## 代码与证据

- [悬停修正](../generated_tasks/remote_dock_v2/home_white_progress_training/pregrasp_cost.py)
- [奖励回放](../generated_tasks/remote_dock_v2/home_white_progress_training/replay_pregrasp_fix.py)
- [训练入口](../generated_tasks/remote_dock_v2/home_white_progress_training/run_training_paper.py)
- [65,536 步冻结评估](../generated_tasks/remote_dock_v2/home_white_progress_eval_65536_2222.json)
- [回位物理预演](../generated_tasks/remote_return_20261201/physics_preview.json)


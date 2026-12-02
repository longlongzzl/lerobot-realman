# Stack 双块堆叠

[返回任务总览](../README.md)

## 目标

当前分支先验证自然起点的稳定抓取和抬升，为双块堆叠建立可用的获取策略。

## 这几天做了什么

暂停整任务探索，做纯抓取和闭爪时机对照，再从 CP211 续训至 CP563。按自然起点和空夹起点分别验收。

CP211 续训至 CP563，在 23,060,480 模型步正常结束。自然起点 256 局中，40 局进入 22 mm 捕获范围，14 局在该范围请求闭爪，14 局双指夹持至少 5 步，2 局末帧双侧持物。

## 当前问题

自然起点只有 1/256 局持块抬到 2 cm，3 cm 为 0/256。固定 128 局评估中稳抓从 1/128 一度到 8/128，最后为 6/128。主要漏斗是进入捕获范围，夹住后的抬升也很少。

持续抬升 0/256，离 95% 抓取目标仍有较大差距。空爪对照有 18/256 局重新抓稳至少 5 步。[终点回执](../diagnostics/stack_pick_grasp95_cp211_resume_20261201/FINAL_STATUS.json)

## 代码与证据

- [纯抓取阶段](../diagnostics/stack_pick_grasp95_20261130/pick_grasp_stage.py)
- [抓取奖励](../diagnostics/stack_pick_grasp95_20261130/pick_reference_reflong_grasp_reward.py)
- [续训恢复](../diagnostics/stack_pick_grasp95_cp211_resume_20261201/resume_state.py)


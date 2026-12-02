# Tower 三层叠塔

[返回任务总览](../README.md)

## 目标

先完成下层，再抓绿块、抬升、搬到目标并稳定放置。

## 这几天做了什么

保留 11 月 27 日红块碰倒惩罚版本为当前工作起点，另归档六阶段奖励和 zz 分支的进度。

当前选定版本为 11 月 27 日红块碰倒惩罚版、原版 PPO、CP2441（29,995,008 步）。固定 256 局有序下层放置 149 局，有序绿块抬升 49 局，完整叠放 0 局。

## 当前问题

选定检查点主要卡在绿块抬升后的搬运与放置。zz 分支的更早缺口是夹住红块后稳定离桌。

绿块抬升后进入 20 mm 放置范围为零，31 局首次持物因失抓结束。另一条 zz 训练约 1,479 万步，最近正式评估红块连续夹持至少 3 步 8/256，抬升超过 1 cm 为 0/256。[选定版本](../CURRENT_TOWER.json) · [zz 独立训练评估](../outputs/Tower_%E5%85%AD%E9%98%B6%E6%AE%B5%E5%A5%96%E5%8A%B1_20261129/%E7%BA%A2%E5%9D%97%E5%A4%B9%E7%88%AA%E4%B8%AD%E5%BF%83%E4%B8%89%E7%BB%B4%E8%B7%9D%E7%A6%BB/zz_eval_1148_1202.json)

## 代码与证据

- [选定版本任务与奖励](../diagnostics/tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3/clean_grasp_visual_v16/site2222/red_topple_1127/literal_two_placements.py)
- [选定版本训练入口](../diagnostics/tower_stackcube_literal_restore_20261116/recovery_r2/recovery_r3/clean_grasp_visual_v16/site2222/red_topple_1127/green_carry_training.py)
- [红块惩罚版评估](../outputs/Tower_%E4%B8%89%E6%9C%A8%E5%9D%97_%E7%BA%A2%E5%9D%97%E7%A2%B0%E5%80%92%E6%83%A9%E7%BD%9A_20261127/%E5%8F%A0%E6%94%BE%E8%AF%84%E4%BC%B0.json)


# Broom 扫纸团

[返回任务总览](../README.md)

## 目标

持扫帚从随机纸团和簸箕的起点出发，绕到纸后，接触并有效推纸。

## 这几天做了什么

完成旧终点按阶段归因，实验用绕行和直线两组相同预算，记录纸后到位、触纸和推纸。

CP1974 已做失败归因。新绕行组和直线组截至 12 月 2 日 15:05 分别训练约 537.4 万和 452.2 万步。

## 当前问题

直线组低步数评估因显存采样过期在启动前退出，实际运行零局，最近记录已重排。绕行组零成功来自实际跑完的 32 局。

绕行组 209.7 万步节点评估 0/32，全部 500 步超时且无碰纸或到达纸后目标。直线组同节点评估重排，419.4 万步节点的两组评估待结果。[绕行 32 局评估](../diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/ten_million/SAFE_1604.json)

## 代码与证据

- [绕行目标](../diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/safe_path.py)
- [奖励改动](../diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/build_reward.py)
- [路线对照](../diagnostics/broom_paper_5to10_20261126/rear_sweep/safe_route/compare.py)
- [旧终点失败分析](../diagnostics/broom_paper_5to10_20261126/FINAL_FAILURE_ANALYSIS.json)


# 套杯

[返回任务总览](../README.md)

## 目标

把自然摆在桌上的小杯夹起、搬运至固定大杯上方、套入后松爪撤离。

## 这几天做了什么

资产同一几何输出毫米 STL 和米制 GLB，仿真碰撞用杯底和凸壁片保留内腔。

建立大小杯资产生成脚本、中空碰撞几何和冒烟检查，保留 STL 和 GLB。

## 当前问题

冒烟检查只覆盖场景加载和基础控制，完整策略暂无独立成功率。

已验证场景可运行，策略完整套入仍待评估。[任务与资产](../generated_tasks/cup_nesting_20261130/README.md)

## 代码与证据

- [环境实现](../generated_tasks/cup_nesting_20261130/cup_nesting.py)
- [资产生成](../generated_tasks/cup_nesting_20261130/build_assets.py)
- [网格核对](../generated_tasks/cup_nesting_20261130/assets/mesh_check.json)


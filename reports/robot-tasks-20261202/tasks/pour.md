# 倒水 Pour

[返回任务总览](../README.md)

## 目标

从 HOME 出发，根据全桌随机摆放的瓶和杯取瓶、移到杯口并倾倒。

## 这几天做了什么

沿用三框视觉网络，恢复模型和 Adam。另对倾转入口用对齐、横向偏移及低于杯沿的样本复算奖励。

用原三框视觉网络、HOME 起姿和全桌随机摆位续训。230,400 步恢复模型与 Adam，已确认走到 244,800 步，计划终点 10,000,800 步。另验证对齐时倾转 10° 的奖励进度由 0 变为 0.0667。

## 当前问题

起点证据显示取瓶前的定位和转向已经是瓶颈。倾倒奖励的局部核验和长训为两份独立记录。

起点复测换边正确转向 0/37、到抓点 5 cm 内 0/48。按 100 万、300 万、500 万、1,000 万步复查取瓶与倒水。[起点评估](../experiments/pour_desk_start_20261201/policy_7001_20261201/home_10m_baseline.json) · [奖励核验](../experiments/pour_tilt_20261201/tilt_entry_result.json)

## 代码与证据

- [桌面起点环境](../experiments/pour_desk_start_20261201/RM75_pour_water_desk.py)
- [一千万步入口](../experiments/pour_desk_start_20261201/pour_home_10m.py)
- [里程碑复测](../experiments/pour_desk_start_20261201/pour_milestones.py)
- [倾倒环境与奖励](../experiments/pour_tilt_20261201/RM75_pour_water_rgb_v1.py)


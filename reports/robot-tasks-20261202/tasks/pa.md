# PA 多物体抓取回位

[返回任务总览](../README.md)

## 目标

针对多物体、尺寸和视觉变化学习获取、持续抬升及带物回位。

## 这几天做了什么

集成 CP2262 v8 获取奖励与 Pick 回位方案，在 20% 闭爪混合起点设置下从头训练，同时留有以获取为主的续训对照。

以 CP2262 的 v8 获取奖励和 20% 闭爪起点从头训练抓取回位，另有获取阶段续训对照。12 月 2 日主线到 7,659,520 步，最近 320 个训练回合抓稳 15 局。

## 当前问题

近期训练中有少量抓稳，但固定评估还欠从抓住转到持续抬升的证据。历史 96.875% 仍对应木块纯抓取基线。

约 700 万步固定评估尝试抓取 23/64，抓稳、抬升和持物回位均为 0/64。先在 10,004,480 步评估并暂停确认。历史木块 96.875% 为原纯抓取基线。[训练回执](../diagnostics/pa_staged_reward_20261117/pa_home_progress_brief_22.json) · [配置](../CURRENT_PA_TRAINING.json)

## 代码与证据

- [选定获取基线](../CURRENT_PA_GRASP.json)
- [主线登记](../diagnostics/pa_staged_reward_20261117/register_pa_pickhome_current.py)
- [闭爪混合起点构建](../diagnostics/pa_staged_reward_20261117/build_pa_closed20.py)
- [进度读取](../diagnostics/pa_staged_reward_20261117/pa_home_progress_brief.py)


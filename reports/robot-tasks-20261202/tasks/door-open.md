# DoorOpen 开门

[返回任务总览](../README.md)

## 目标

按统一判据评估按压解锁及推门，保留历史旧判据的结果口径。

## 这几天做了什么

采用已确认的判据补丁，检查模型权重、CPU 严格加载、资产以及确定性动作。普通评估预算每项 256 局且零优化器更新。

PPO、Squint、Ours 和 CFA/APC 消融的 seed 4/5 共 12 项通过 CPU 核验并登记，每项计划 256 局。

## 当前问题

队列登记和完成状态分别看回执。四个 BC、DAgger 准备项仍依赖学生权重和实际教师来源。

BC、DAgger 的 seed 4/5 共 4 项均在低优先级准备队列，执行准入仍缺可核实的学生权重及对应教师记录。[原登记回执](../diagnostics/dooropen_seed45_allocator_20261125/CANONICAL_REGISTRATION_20261126.json)

## 代码与证据

- [统一评估配置](../CURRENT_DOOROPEN_SUCCESS_PROTOCOL.json)
- [判据源码](../generated_tasks/dooropen_contact_free_20261113/contact_free_success.py)
- [CPU 核验](../diagnostics/dooropen_seed45_allocator_20261125/CPU_READBACK_20261126.json)
- [队列状态](../diagnostics/dooropen_seed45_allocator_20261125/QUEUE_STATUS_20261126.json)


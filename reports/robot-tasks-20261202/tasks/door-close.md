# DoorClose 关门

[返回任务总览](../README.md)

## 目标

完成有效把手接触、关门、松爪和回位，分别记录本局曾成功与末帧成功。

## 这几天做了什么

冻结归档 V16 阶段判据和 seed 4 学生重排回执。按同一口径复核 seed 5 教师和 seed 4 DAgger。

DAgger seed 4 完成，独立评估末帧成功 44/64（68.75%），曾成功 46/64（71.875%）。seed 5 教师完成 49,995,776 步，末批 61/64 接触过把手。

## 当前问题

seed 5 的接触统计采用较低力阈值，无法从 61/64 接触直接推算有效接触或完成关门的数量。seed 4 的末帧统计比曾成功少 2 局。

seed 5 的 100 批评估曾成功和末帧成功均为零，批次复用相同评估种子。日志缺阶段计数，无法定位第一处失败。BC 与 DAgger seed 5 仍缺合格教师。

## 代码与证据

- [V16 全任务判据](../diagnostics/frozen_task_sources/closedoor_v16/RM75_close_full_v16.py)
- [V16 关门环境](../diagnostics/frozen_task_sources/closedoor_v16/RM75_close_door_rewrite.py)
- [学生状态](../diagnostics/doorclose_five_seed_allocator_20261120/STUDENT_STATUS_20261126.json)
- [seed 4 重排](../diagnostics/doorclose_five_seed_allocator_20261120/DAGGER_SEED4_REQUEUE_20261126.json)


# Target 目标抓放

[返回任务总览](../README.md)

## 目标

识别选中的目标，抓起并放到指定位置。抓放后回位是额外待验收阶段。

## 这几天做了什么

复查单种子演示的原生终止规则，审查基于像素的身份替换对照。

单种子演示验证手选物体、抓起、手选位置、放稳脱离接触。第 67 步成功后按原生终止条件停止。

## 当前问题

原 trace 由 49 步 pick 和 18 步 place 构成。后续回位阶段需绑定本回合原始 q_home。替身反例支持构造场景下身份误判，真实自然场景的替换失败率待测。

尚未进入放置后回 HOME 阶段。替身反例是在构造 RGB 序列中连续 5 帧被误接受，分母为帧。全自动实例识别需要真实独立试验。[实例身份夹具](../diagnostics/full_task_closure_20261109/parallel_review_20261110/target_grasp/identity2146/run_cpu_cases.py)

## 代码与证据

- [抓放入口](../diagnostics/full_task_closure_20261109/target_manual_chain104_sol2916_r2/native/target_dynamic560_native.py)
- [逐帧夹具数据](../diagnostics/full_task_closure_20261109/parallel_review_20261110/target_grasp/identity2146/CPU_FIXTURE_ROWS.json)


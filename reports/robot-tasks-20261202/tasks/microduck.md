# MicroDuck 系统镜像与策略对照

[返回任务总览](../README.md)

## 目标

核对原始系统镜像和后续策略迁移，复盘官方实现与新鸭驱动的关节目标。

## 这几天做了什么

确认已解压原始镜像约 3.16 GB。用实际 ONNX 权重做离线回放。官方主线和 v0.10.0 同用 VelStand v5 时，该 7.4 V 用例输出一致。

## 当前问题

新鸭 Python 驱动在动态反馈用例与官方关节目标最大差为 30.44°。离线去掉额外每帧关节目标变化上限后，该动态前进用例的差归零。实机原因待验证。原始镜像恢复后需迁移零位、IMU 和行走配置。

## 代码与证据

- [离线对照源码](../microduck-runtime-comparison-20261109/compare-four-versions.py)
- [逐帧结果](../microduck-runtime-comparison-20261109/four-version-comparison.json)


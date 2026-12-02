# RM75 套杯任务

场景是把洗好的小号无柄塑料杯套进大号杯中。大杯固定，小杯开口朝上、自然摆在桌面上。以双指接触夹起小杯，搬运到大杯上方，向下套入，张开并撤走夹爪。

## 资产

- `assets/*_mm.stl` 可按毫米导入切片软件。小杯最大外径 40 mm、高 48 mm。大杯最大外径 85 mm、杯口内径约 80 mm、内深 30 mm。
- `assets/*_m.glb` 为同一几何的米制可视网格。`mesh_check.json` 记录 STL 回读尺寸和封闭性。
- `build_assets.py` 生成这两套网格。脚本附带杯体剖面尺寸。仿真使用杯底加凸壁片保留中空杯腔，两只杯子的底部和杯壁均可碰撞。

## 物理试跑

`cup_nesting.py` 使用 SAPIEN 3.0.3 CPU PhysX，模型为项目已有的 RM75-B。双指的绝对关节目标范围为 0–0.91 rad。试跑以已知杯位规划动作，机械臂从小杯上方开始，随后全部由关节驱动推进物理场景。小杯质量和惯量来自打印网格，使用刚体仿真。本地已有的 ASCII 碰撞网格路径逐文件核对 SHA256，供 Windows PhysX 读取。

夹起由双侧接触和离桌高度验证。最终小杯底中心须低于大杯口至少 20 mm，由大杯承托，脱离机械臂及桌面，并连续稳定半秒。整段同时检查机械臂对大杯和桌面的接触。大杯内允许小杯偏心落座，不要求对中。

```powershell
$project = 'D:\codex_project\机器人'
$task = Join-Path $project 'generated_tasks\cup_nesting_20261130'
$urdf = Join-Path $project 'tmp\pusht_pair_migrate22\ms_assets\data\robots\RM75_gripper\RM75-B\urdf\RM75-B.urdf'
$mesh = 'D:\codex_project\home_physx_mesh_alias_20261124'
$probe = Join-Path $project 'tmp\cup_nesting_recheck'
& 'D:\venv_rm_probe\Scripts\python.exe' -B (Join-Path $task 'cup_nesting.py') --urdf $urdf --mesh-alias $mesh --out (Join-Path $probe 'smoke_x.json')
& 'D:\venv_rm_probe\Scripts\python.exe' -B (Join-Path $task 'cup_nesting.py') --urdf $urdf --mesh-alias $mesh --out (Join-Path $probe 'smoke_y.json') --offset-axis y --offsets-mm 15 -15
```

`smoke_x.json` 与 `smoke_y.json` 保存试跑结果，包括每阶段接触、轨迹和最终落座。试跑采用脚本定位与刚体接触，实际夹爪力度与打印件变形需在真机上单独验证。

本轮 7/7 局完成抓取、搬运、套入和松爪撤离。插入目标覆盖居中、X 方向 ±10 mm 和 ±15 mm、Y 方向 ±15 mm，部分回合叠加 ±8 mm 范围的确定性取料点扰动。七次终态深度均为 30.0 mm，最终偏心最大 15.5 mm。七次全程机械臂与桌面及固定大杯的接触力记录均为零。杯体单独落座对照验证了居中、偏心 17 mm 和 12° 初始倾斜，杯外落桌未通过成功判定。

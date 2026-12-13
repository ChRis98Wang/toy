# QYRO T1-V2 仿真资产

Git 不跟踪本地模型、网格和权重。已有离线资产包时，在项目根目录执行以下命令。解压时保留已有文件，若校验失败请检查本地版本差异。

```bash
unzip -n ~/Downloads/QYRO-T1-Toy-Assets-Offline.zip
sha256sum -c assets/SHA256SUMS
bash install.sh cpu
.venv/bin/python -m tools.check_assets
```

仿真训练只需 `assets/t1.xml`。完整检查会额外加载 `robot_source/` 中的 URDF、4 个原厂 XML 及全部 17 个 STL。独立的模型包不含 Python 依赖或权重。

模型来自发行包 `robot_source/` 所附的 T1-V2 资产，对应 [T1-V2 仓库](https://github.com/PrimebotTech/primebot-t1-urdf/tree/3a3a8b1bb31233f9add4362ccb9389821e85d86c) 中的 `xml/T1-V2.xml` 和 `urdf/T1-V2.urdf`。本项目的 `t1.xml` 提取了连杆惯量、关节及碰撞体，机身使用简化碰撞几何，移除了渲染用的网格依赖。仿真与真机的碰撞和执行器响应可能不同。

- `FL FR RL RR` 依次为左前、右前、左后、右后。前足为半径 22 mm 的球，后轮半径为 70 mm，轮宽 30 mm。
- 除浮动基座外有 14 个关节。按关节顺序从 0 开始计数，第 9、13 号为后轮。每条腿仅有髋外展、髋屈伸和膝关节三个位置执行器，仿真增益为 kp=80、kv=4。后轮无执行器，被动力矩为 −kd × 角速度，默认 kd=0.5 N·m·s/rad。
- `t1/robot.py` 同步维护可微运动学。修改尺寸或关节顺序后，运行 `./tools/local.sh test` 检查坐标、关节轴、足端位置和轮子受力。
- 本地有原始 STL 时查看器会读取 `meshes`。可用环境变量 `T1_MESHDIR` 覆盖目录，缺失时回退到基本几何体。渲染几何不参与训练。

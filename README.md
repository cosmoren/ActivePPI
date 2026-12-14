# ActivePPI

基于主动感知与物理交互的仿真资产校准。系统通过腕部 RGB、编码器和腕力补充观测，更新项目侧的光照和桌面几何。需要模型决策时使用 GB10 上的本地 Qwen，机械臂运动由本地程序校验并执行。

## 运行

在项目根目录按需选择一个入口。

- `./scan-hdri` 环视、拼接 HDRI 和提取候选光源。加 `--review-sources` 可让 Qwen 核对候选类型。
- `./calibrate-table` 接触测量桌面高度和可达边，主动补拍其余边，输出校准 USD 和复验报告。
- `./calibrate-workcell` 串联光场采集、照明拟合与桌面校准。

三个命令默认使用 `$HOME/micromamba/envs/simulation/bin/python`，可用 `ACTIVEPPI_SIM_PYTHON` 指定解释器。UR5e 工位由同级的 `sim_check` 提供，厨房实验另外使用同级的 `eai_background`。GB10 连接从 [config/gb10.toml](config/gb10.toml) 读取。部署、命令参数、续跑和独立实验见[运行手册](docs/usage.md)。

真机开发先从腕部 RGB 和编码器接入光场扫描，桌面测量随后接入力控和实拍复验。[UR5e 真机接入顺序](docs/usage.md#ur5e-真机接入顺序)

## 开发目录

- [activeppi/lighting/](activeppi/lighting/) 放环视规划、拼接、光源复核和照明拟合。
- [activeppi/table/](activeppi/table/) 放桌面触测、腕部视觉测边和独立复验。
- [activeppi/workcell/](activeppi/workcell/) 放工位级流程和阶段检查点。
- [activeppi/robot/](activeppi/robot/) 放仿真工位适配、机械臂控制、遮挡和运动约束。
- [activeppi/models/](activeppi/models/) 放 GB10 模型客户端和图像定位接口。
- [activeppi/experiments/](activeppi/experiments/) 按杯子、厨房、早期桌面和工位采集实验组织代码。
- [config/](config/) 放启动先验和本机服务配置，[checks/](checks/) 放回归检查和小型图像样本，[scripts/](scripts/) 放 GB10 安装脚本。

用 simulation Python 运行离线检查。

```bash
"${ACTIVEPPI_SIM_PYTHON:-$HOME/micromamba/envs/simulation/bin/python}" -m unittest discover -s checks
```

使用 UR5e 运动学和碰撞几何的两项检查需要同级的 `sim_check`。

实验产物保存在本地 `runs/`，基线压缩包保存在 `baselines/`。Git 忽略运行记录和压缩包，保留基线校验和、测试样本及代码。新增独立实验可以在 `activeppi/experiments/` 下建模块，用 `python -m` 启动。

# ActivePPI 运行手册

下列命令均在项目根目录执行。

## GB10 部署

部署和推理都从 [`config/gb10.toml`](../config/gb10.toml) 读取 `[gb10].host`，默认是 `gb10-66`。该值使用本机 OpenSSH 的主机别名。换机器时改 `host`，如果目标机器尚未安装项目服务，再运行一次部署命令。

在项目目录运行以下命令。本机需要 Python 3.11+ 和 OpenSSH。目标 GB10 使用 ARM64 Ubuntu，需支持免交互 SSH 登录，并配有 NVIDIA 驱动、Python 3.12、systemd 用户会话、curl 和 C/C++ 编译器。首次部署需要访问 Hugging Face、PyPI、PyTorch 和 vLLM 的软件包仓库。缺少 Python 头文件时，部署会从已配置的 APT 包版本查找对应的 Ubuntu 包并解包到项目用户目录。

```bash
python3 -m activeppi.models.gb10 deploy
python3 -m activeppi.models.gb10 status
```

`deploy` 在目标机启动 `activeppi-qwen4-deploy.service`，下载配置指定的 Qwen4 FP8 权重修订和 vLLM 运行时，并启动 `activeppi-vllm.service`。约 60 GB 的模型权重和独立 Python 环境位于远端用户目录 `~/.local/share/activeppi`。设置 `weight_source = "modelscope"` 时，分片哈希与 Hugging Face 指定修订一致才从 ModelScope 下载。其余文件从指定的 Hugging Face 修订取得。所有文件完成校验后，vLLM 从本地目录加载权重。

推理 API 只监听远端的 `127.0.0.1:11435`，本机客户端通过 SSH 调用。首次启动会编译 GPU 内核。用户服务随远端用户会话启动，可在 GB10 上用 `journalctl --user -u activeppi-qwen4-deploy.service -u activeppi-vllm.service -f` 查看进度。`status` 会在模型加载和启动预热完成后列出可用模型。

vLLM 的 GB10 视觉参考配置要求 R595 或以上。R580 环境可先验证用户目录内的 CUDA 13.2 兼容库，安装脚本会在确认 `cuInit` 成功后为服务启用该库。如果该库不可用，脚本使用 PyTorch SDPA 作为视觉注意力后端，实际可用性以图片推理结果为准。

## 图片推理

准备一张 PNG 或 JPEG 杯子图片和场景 JSON。`scene` 记录已有证据，`actions` 列出本轮候选动作及各自适用条件。例如 `scenario.json` 可以包含以下内容。

```json
{
  "scene": {"object": "rigid mug", "mass_g": 310, "goal": "verify that the handle outline is visible"},
  "actions": {
    "capture_side_view": "Take another view if the handle outline is missing or occluded.",
    "finish": "Finish if the handle outline is fully visible."
  }
}
```

```bash
python3 -m activeppi.models.gb10 infer cup.jpg scenario.json
```

命令输出 JSON，包含选中的动作、需要补足的证据、模型修订、token 用量，以及包含 SSH 和传输的端到端延迟 `client_wall`。`GB10.choose_action()` 校验动作是否在本轮候选列表中，机器人控制模块负责校验实际执行条件。

## 本地 UR5e 假真机

在本机的 `simulation` 环境运行，在 GB10 上调用 Qwen4。默认入口将目标描述和 RGB 送给模型。每路图像都要区分目标完整可见、部分可见、存在歧义和未出现。只有完整目标框可用于提取前景轮廓。

```bash
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.cup.local_scan --gpu 1 --target 'the drinking cup'
```

项目和工位共享 `config/local_scene.json` 的初始资产与摆放。固定相机的定位结果和桌面标定用于计算取景位置，项目也可以用初始摆放引导搜索。Qwen 根据本轮图像、各相机定位结果、已尝试的动作和现有证据选择下一个视角或结束。本地控制器负责运动与到位确认。拍摄完成需要两次不同的腕部观测、有效的目标轮廓和至少 10 cm 的位置间距。当前机械臂动作针对单个孤立的桌面物体，多物体识别可以用离线图像检查。

回合目录 `runs/` 保存初始场景、RGB、前景掩膜、标定、编码器、腕部六维力/力矩、模型判断与动作。尺寸估计用各视角的掩膜和标定求视觉外壳，适用于可见轮廓充分、直立于桌面的目标。2 mm 网格间距表示采样分辨率。原来的蓝杯颜色规则仅可通过 `--mode blue-smoke` 显式选用，适合在模型离线时自检本机采集链路。

### 按目标描述定位的检查

运行 `python3 checks/check_grounding.py` 可直接用 GB10 检查六条描述。人工标注来自相机图像，覆盖同一任务的蓝杯和灰杯、两个杯子中的左杯、白板笔、同类目标歧义和目标缺失。唯一目标要求状态正确且预测框与标注框的交并比至少为 0.5。前三张输入图来自本机 UR5e 的外观验证场景和多资产工位自检。该检查衡量图像定位，机械臂闭环需单独运行。

### 用自然语言安排采集

在单杯工位运行下列命令。每次模型决策都会收到当前 RGB、任务原文和已有证据。`--chat` 可在同一场景继续输入下一条指令。尺寸更新在项目侧的 USD 副本上执行，用未参加拟合的固定相机轮廓检验候选尺寸。

```bash
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.cup.inspect_scene --gpu 1 --chat '看看环境里有什么交互资产，自己选新视角拍照，更新资产。'
```

黄杯和沥水架的场景 01 有单独的拍摄入口。下列命令使用内置的中文补拍、抓取和转杯指令，也可用 `--request` 指定任务文本。`--output` 须为新目录。

```bash
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.cup.case01_capture --gpu 1 --output runs/case01-new
```

Qwen 根据三路相机画面选择腕部相机位置、是否调用示教抓取技能、固定相机和转杯角度。本地控制器执行动作，回传照片供下一步判断。回合目录中的 `photos/` 保存相机原图，`photos.json` 关联拍摄帧、编码器和请求角度，`decisions.json` 记录模型决定和视觉判断，`capture.mp4` 按仿真时间同步呈现三路相机。

### Qwen 自主校准项目杯子

用四张已拍照片和项目侧的初始杯子参数启动一次。运行期间由 GB10 上的 Qwen 选择是否测杯口、试探颜色响应、修改参数、回看旧版或结束并选版。当前工具支持场景 01 的四个拍摄视角和参数化杯子。

```bash
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.cup.autonomous_cup \
  --capture runs/qwen-case01-photo-002 \
  --prior-params runs/case01-blind-001/before/params.json \
  --output runs/my-autonomous-cup
```

使用新的输出目录。每个 `call-*` 保存模型当时看见的图、提示词和原始回复。成功选版时，`result.json` 记录 `qwen_finished`、停止理由、USD 相对路径和参数差异，`comparison.jpg` 给出四个视角的前后对照。`--max-calls` 仅限制资源消耗，到达上限会记录 `call_limit`，本轮没有最终选版。

### 早期实验入口：工位级光照、操作面和材质初测

从空工位启动，使用单刚性平面假设，不放灰卡。GB10 上的 Qwen 选择环视方向、按压位置、表面观察角度和结束时机。触点来自腕力变化、编码器与夹指几何；项目侧输出可见方向 RGB 图、经接触确认的局部支撑面 USD 和毫米尺度的表面纹理。光照与材质参数为后续联合优化的初值。

```bash
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.survey.survey_workcell --output runs/survey-new
/home/hw1/micromamba/envs/simulation/bin/python -m activeppi.experiments.survey.survey_review runs/survey-new --real-videos /home/hw1/datasets/manipulation_realworld/cosmoren/lerobot_dataset/videos/chunk-000
```

各次调用保留输入图、模型原始回复和传感器日志。独立触点、留出视图与跨边验证结果记入复核报告 `review.json`。有几何证据但需重新采集材质时，`--resume-plane-run <已有回合>` 会在新目录启动独立材质回合，并记录所用平面来源。

### 有杂物的桌边盲测

在同一光照、固定相机标定和初始停放姿态下，先拍空台 RGB，再启动带可移动杯子和沥水架的独立仿真回合。[`clutter_fixture.py`](../activeppi/robot/clutter_fixture.py) 只负责开局摆放。Qwen 接收 RGB、项目桌面先验与观测反馈，选择补拍、按点、跨边和结束时机。几何冻结后才执行独立复验。每个回合使用新的目录。

```bash
sim=/home/hw1/micromamba/envs/simulation/bin/python
run=runs/my-clutter-table
"$sim" -m activeppi.table.clutter_session "$run" --plates
"$sim" -m activeppi.table.clutter_session "$run"
"$sim" -m activeppi.experiments.table.clutter_review "$run"
"$sim" -m activeppi.experiments.table.clutter_video "$run"
```

执行器用固定 RGB 与空台图之间的变化、多视角投影和编码器正解检查整臂路径和每个二分子点。假真机的两路固定相机渲染通道在物理暂停时采集六个标定视角。当前实现针对放在桌上的静止杂物；每次新按压或补拍重新观测。可在 `call-*/probes/results.json` 查看拦截，在 `clutter-probing.mp4` 查看同步实录，在 `review.json` 查看逐杯图像位移和独立触点误差。青色轮廓跟踪只用于本场景的事后验收。

### 一键运行第 1–2 步

在本机的项目目录执行以下命令。

```bash
./calibrate-workcell
```

默认使用本机 simulation Python、`config/gb10.toml` 指定的 Qwen 服务，以及 `config/workcell_prior.json` 中的粗光照、桌面变换和四角。可用 `ACTIVEPPI_SIM_PYTHON` 指定解释器，用 `--prior 文件` 指定同一 sim_check 工位的另一组项目先验。输出写入新建的 `runs/workcell-日期-时间-随机后缀/`。命令在前台运行，阶段切换时打印目录。

1. 空台时，程序绕同一观测中心按固定仰角环扫描顶半球，用编码器正解、相机标定和机器人自身几何剔除连杆与夹爪遮挡，将有效腕部 RGB 投到经纬图。程序检查每个方向网格、地平线和天顶，自动补拍缺口。随后 Qwen 用已有腕部原图区分灯具、窗口、天空、反光和未辨明亮区，并选择强度拟合试验和停止时机；有唯一角度匹配时调对应项目灯，否则使用项目先验并记录来源。
2. 程序采集同机位空台 RGB 作为避障背景，再启动带杂物的桌面回合。Qwen 指挥接触测高和跨边测量，冻结几何后做独立触点复验。触测没有确认的边进入腕部视觉环节，由 Qwen 在可执行视角中选择补拍并确认候选线。腕部回合以相同摆放重新启动，继承本轮的平面、边界和 RGB 背景。
3. 程序生成同光照的整桌几何改前、改后和假真机三联图。五个局部机位和一个整桌机位用于独立复验。程序在不同视角间匹配同一条边；若有多个同等支持的候选，Qwen 判读留出图。传感器像素投到触测平面，项目像素投到对应版本的桌面，逐边报告毫米误差。后侧以桌面与挡板的可见接缝为准。

运行目录的 `status.json` 包含各阶段状态及最终 USD、三联图、复验报告路径。复验目录还保存按压点示意和腕部原图拼图。退出码 0 表示证据与复验项目齐全，2 表示证据不足，其他非零值表示运行故障。误差是否满足任务要求可从报告中的毫米数判断。中断后执行 `./calibrate-workcell --resume 运行目录`，复用已完成阶段，从中断阶段的新尝试开始。阶段单独保留日志和 Qwen 决策记录。


### 独立桌面触测与尺寸校准

```bash
./calibrate-table
```

从 `config/workcell_prior.json` 生成本回合的初始项目 USD，然后启动本机 UR5e 仿真。GB10 上的 Qwen 根据传感器观测选取多处按压点、跨边探测位置和独立复验点。本地程序用空载扣除后的腕力和编码器拟合桌面平面。程序逐边检查先验和可见线索是否落在跨边探测包络内，由 Qwen 选择安全截面触测，以支撑到悬空的过渡锁定边界。按当前线索够不到，或因避障、触测未夹住边界而没有确认的边，由 Qwen 选择腕部新视角补拍，把边缘投影到触测平面得到米制位置。工位光照沿用固定配置，运行无需准备 HDRI 或已有光照校准回合。

输出的 `status.json` 指向初始 USD、校准 USD、校准前后对照图与复验报告。报告给出前后宽度、进深、桌面中心在机器人基座坐标系中的高度、逐边测量来源和触测失败的原因，以及独立触点和视角的误差。不可观测的边保留先验并记录证据不足。用 `--output 新目录` 指定保存位置，或用 `--resume 运行目录` 复用已完成阶段。

### 独立环视、HDRI 拼接和光源候选

```bash
./scan-hdri
```

命令会扫描工位四周与上方，按同一观测中心的实测覆盖补拍，拼接 HDRI，并从拼接图提取候选亮区、关联腕部原图。默认使用本机 UR5e 仿真，采集与候选提取无需 GB10。输出目录自动在 `runs/` 下创建，也可用 `--output 新目录` 指定。达到采集预算后仍有缺口时，命令保留覆盖最好的单中心结果并返回退出码 2。

需要区分灯具、明窗、天空、反光和受照表面时，用 `./scan-hdri --review-sources`。覆盖验收通过后，同一命令调用 GB10 上的本地 Qwen 检查候选原图，生成 `source-gallery.html` 和 `source-review.json`。用 `--sphere` 采集上下两个半球。

`./calibrate-workcell --scan-only` 仍可启动同样的扫描。已完成的默认工位顶半球扫描可以交给 `./calibrate-workcell --from-scan 采集目录` 继续做光照拟合及桌面测量。扫描交付文件在本轮的 `wrist-survey/`。

- `upper-hemisphere.png` 为顶半球经纬图，横轴是基座方位 −180° 到 +180°，顶端为天顶，底端为地平线。
- `environment.hdr` 保存单曝光相机 RGB 转成的相对线性值。配套 `environment-mask.png` 标记实测方向。默认顶半球任务的下半球留空。
- `source-directions.png` 和 `source-directions.json` 标记亮区中心方向、角面积、相对颜色、饱和情况和对应腕部原图。高亮反射也可能形成候选。`source-regions.png` 的整数标签与 JSON 的 `mask_label` 对应，供后续对各亮区独立调强度。扫描中心及实际偏移量保存在同一 JSON。
- `survey.json` 保存每次有效观测、失败和覆盖率。使用完整流程时，`project-associations.json` 另存候选方向和项目灯的角度匹配；多个可能的对应关系会保留为待确认。

### 2026-12-12 顶半球 HDRI 基线与真机交接

基线冻结时使用 `./calibrate-workcell --scan-only`，现在也可用 `./scan-hdri` 复现。厨房仿真需指定 `--adapter activeppi.robot.ur5e_sky_adapter:KitchenUR5e`。默认采集顶半球，按腕部视场规划，停稳拍照后从当前关节姿态去下一视角。采集与补拍由确定性程序完成，Qwen 的亮区复核可在采集结束后运行。基线冻结到环境图和观测证据交付。

基准回合为 `runs/hemisphere-vyr8iigf/wrist-survey/survey.json`。初扫拦截 5 个净空不足的视角，补拍后在同一中心保留 78 张有效图像，实测顶半球覆盖 100%。地平线 1024 个采样方向全部覆盖，天顶已观测，光心相对中位位置的最大偏差为 4.3 mm。扫描中按编码器检查自碰撞和关节角限位，见同目录下的 `scan-safety-audit.json`。本轮橱柜上方亮区的方向为基座方位约 90°、仰角约 34°，类型待确认。场景到光源的距离和绝对辐亮度待测。

归档保存扫描源代码、仿真标定、原始腕部图像、编码器、遮挡掩膜、失败记录、环境图和回放。解包后可离线重算顶半球并逐文件对照基准输出。本地压缩包路径为 `baselines/hdri-2026-12-12.tar.gz`。[SHA-256](../baselines/hdri-2026-12-12.tar.gz.sha256)

12 月 13 日真机首测可从静止取样开始。用当天的腕部相机内参和手眼标定，从照片曝光时对应的关节编码器经正解得到 `base_from_camera`。相机内参对应去畸变后的实际图像。扫描期间保持曝光、增益和白平衡一致，并随图保存设置、时间戳、标定版本及自遮挡掩膜。项目输出是单曝光 RGB 推得的相对线性环境图，饱和方向的辐亮度待测。

现有预设均连接仿真。真机自动走位需要接入下节的采集适配器，使用现场标定、工作空间和该机安全配置，并先确认整臂路径、限位和故障停止。仿真采集记录用于对照和复算。现场只采样时，将每个机位的腕部原图和同次编码器读数成对保存，便于回传后拼接。

真机回合以自身观测验收。原图、关节读数、标定、遮挡掩膜及运动失败记录随回合保存。单一观测中心达到方向网格、地平线和天顶覆盖后，交付 `environment.hdr`、`environment-mask.png`、`upper-hemisphere.png` 和 `survey.json`。存在未覆盖方向时，保留缺口掩膜和失败记录。

### 为其他机械臂接入天球扫描

`./scan-hdri` 使用 sim_check 的 UR5e 适配器。`--sphere` 将验收目标扩大到完整球面，包含天底。在模块所在目录加入 Python 搜索路径后，可运行 `./scan-hdri --sphere --adapter my_robot:WristCamera`。Python 也可直接调用 `activeppi.lighting.robot_sky.survey(run_directory, adapter, full=True)`。桌面校准入口仍使用 sim_check 的工位和标定。

适配器只负责本机的控制和传感器。[扫描接口](../activeppi/robot/sky_adapter.py) · [仿真实现](../activeppi/robot/ur5e_sky_adapter.py)

- 工厂返回具有 `name`、`camera`、`K`、`roi`、`center_bounds`、`origin_tolerance_m` 的对象。`name` 标识设备与标定版本。相机需输出已去畸变的 RGB，`K` 对应该图像像素坐标，`roi` 是可用区域的含端点整数边界 (left, top, right, bottom)。`center_bounds` 是水平参考系中光心可尝试的 XYZ 最小值和最大值，单位为米。适配器指定实测光心容差。
- `capture(run, batch, commands)` 接收按观测编号排列的动作。每项含光心位置、方位角、仰角和需指向目标方向的相机射线。适配器完成本机 IK、路径和碰撞检查、运动以及同步采样。无法安全到达时在 `observations/<编号>/motion-error.json` 写原因，其他驱动故障向上抛出。
- 每次成功采样写 `observations/<编号>/<camera>.png` 和 `sensors.json`。后者的 `base_from_camera[<camera>]` 为编码器与手眼标定得到的 4×4 变换，相机轴为右、下、前，参考系 +Z 向上。实际位姿超出中心容差的帧会被排除。保留原始编码器读数，以便复算。
- `occlusion(folder, sensors, transform)` 返回与照片同尺寸的单通道遮挡掩膜，非零像素排除。适配器可根据本机 CAD 和编码器投影，或使用图像观测。确认整个 ROI 都可用时可以返回 `None`。

每个中心先按标定视场扫描，然后用实测覆盖选择补拍方向。若补拍仍没有覆盖进展，程序从工作空间中选下一中心独立重扫。达到搜索上限时返回退出码 2，输出覆盖最好的单中心图及缺口掩膜。`scan-plan.json` 记录候选中心和标定，`survey.json` 记录各次尝试。完整球面的预览是 `full-sphere.png`。这一过程无需推理服务。后续工位拟合只接入 GB10 上的 Qwen。

### UR5e 真机接入顺序

现有 LeRobot 数据的设备声明是 UR5e + Robotiq 2F-140，包含三路 RGB、关节和夹爪反馈、六维力/力矩。当前工作区同级的 `ur5e_vla` 提供 RTDE 读取、RealSense 采集和手眼标定代码。接入前核对现场实际腕部相机、当前 TCP、手眼标定版本及力数据的坐标系。历史录像可以离线检查通道及时间字段。

1. **静止取样。** 在 `activeppi/robot/` 下实现真机适配器，先只读关节和腕部相机，保存曝光时刻、与其对齐的编码器读数、内参、手眼标定版本和由正解得到的相机位姿。先用实际安装的标定检查重投影和坐标方向。
2. **接入光场扫描。** 经现场控制接口验证工作空间、碰撞检查和停止条件后，先用少量无接触视角核对到位、时间对齐和实测光心，再用 `./scan-hdri --adapter MODULE:FACTORY` 验证顶半球覆盖。仿真和真机输出采用相同证据格式，按 `survey.json` 的适配器标识分别记录。
3. **接入桌面校准。** 先验证空载腕力、接触检测及安全回撤，再做高度和可达边触测。当前仿真通过修改相机外参生成避障与留出复验图。真机应用实际标定的固定相机或可达的腕部视角提供这些证据，并保留视角不足时的缺口。`./calibrate-table` 的真机入口要等这个采集接口完成。`./calibrate-workcell --from-scan` 当前接收的是默认仿真工位的扫描。

### Mobile ALOHA 厨房光场盲扫

运行 `./scan-hdri --adapter activeppi.robot.ur5e_sky_adapter:KitchenUR5e`。传感器渲染进程把原工位的机械臂、桌面和底座放入厨房走道，使用厨房的可见几何、材质和照明。厨房按初始状态固定，扫描器按覆盖规则选视角和中心。加 `--review-sources` 可在同一命令中由 Qwen 辨认亮区类型。已有回合可在 simulation 环境运行 `python -m activeppi.lighting.review_sky_sources 运行目录` 单独复核。`wrist-survey/source-gallery.html` 将区域编号、方向与可打开的原图对应。

厨房传感器副本的顶灯开启 `visibleInPrimaryRay`。完成新扫描后，在 simulation 环境执行 `python -m activeppi.lighting.review_wrist_lamps 运行目录` 可将每一张未标注腕部原图送给本地 Qwen。逐帧判断、多边形和原图对照保存在 `wrist-survey/qwen-originals/`。跨视角轮廓要求至少两个视角同意，且同意数达到该方向有效观测数的一半。

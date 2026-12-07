# 网球击球动作识别 (Tennis Stroke Action Recognition)

对网球视频逐帧识别球员的击球动作：**ready（准备）/ forehand（正手）/ backhand（反手）**，
输出带大字动作标签 + 3D 骨架叠加的标注视频。可选启用球场关键点检测，
在画面右侧扩展俯视热力图与跑动统计（总距离 / 平均 / 最大速度 / 场地覆盖范围）。

本目录是仓库 `Tennis-Action-Recognition` 的动作识别子模块，俯视图部分复用仓库根目录的
`src/court`（球场关键点检测）与 `src/score`（单应几何），请放置在**仓库根目录下**使用。

## 方法（当前最优管线）

```
输入视频
  │  ① extract_pose.py  (--chain rtm, 默认)
  │     A. RF-DETR 逐帧行人检测 (GPU, person 类 conf≥0.3)
  │     B. RTMPose-x 2D 姿态 (onnxruntime CPU; 每帧最大面积框, crop 外扩 20%,
  │        288×384; conf<0.3 置缺 → 逐关节线性插值 → 中值滤波)
  │     C. VP3D-TCN 3D 提升 (5 层膨胀因果 TCN, 窗 81; x/y 取 2D 像素,
  │        z 由 TCN 回归为米制)
  ▼
逐帧 COCO17 3D 骨架 (json)
  │  ② extract_features.py  (冻结 Qwen2.5-VL-3B Vision Tower, GPU)
  │     30 帧滑窗 → 每窗按 3D 包围盒归一化 → 渲染双视角骨架图
  │     (左半正面 x,-y / 右半侧面 z,-y, 448×448, 左蓝右红中灰)
  │     → ViT 逐帧编码 mean-pool → 1280 维特征
  ▼
窗口特征 [N,30,1280]
  │  ③ infer.py  (时序 Transformer × 5 折集成, 3 类)
  │     Frame Projection(1280→128) + 时间位置编码
  │     → TransformerEncoder × 2 (4 头, ff 512, pre-norm)
  │     → global mean pooling → MLP 头 → softmax
  │     → 5 折 softmax 取均值 → 滑窗概率按帧聚合 → 帧级标签
  ▼
标注视频 (骨架 + 人物框上方大字动作标签 [+ 右侧俯视热力图/跑动统计])
```

**为什么用骨架而不是端到端 RGB**：受控实验（同一识别器、只换骨架来源）表明检测链质量
决定精度上限——把 MediaPipe 换成 RTM 链后反手召回 +15pp、高视角帧精度 +10pp；
而端到端 RGB 视频基线（R3D-18/Kinetics）在新场景下会把准备姿态大量误判
（ready 召回跌至 0~28%），骨架链无此问题。

## 模型权重（weights/）

| 权重 | 训练数据 | 高视角 12 段 macro | 单段高视角 Test | 适用 |
|---|---|---|---|---|
| `action_transformer_rtm_ssl_fold{0..4}.pt`（**默认**） | 16 段近景 rear 视频 + THETIS 自监督预训练 | **87.9%** | **88.0%**（BH 召回 90.5%） | 近景/高视角 rear-facing  footage，精度最高 |
| `action_transformer_rtm_v2_fold{0..4}.pt` | 19 段（含左/右/正面视角） | 82.9% | 88.9% | 需要覆盖侧面/正面视角时（用 `--ckpts` 切换） |
| `vp3d_tcn_lifter.pt` | YOLO2D→MediaPipe3D 蒸馏 | — | — | ① 的 3D 提升器（必需） |

每个动作识别 checkpoint 内含 state_dict / 训练折标准化统计 mu/sd / 标签表，
加载方式见 `model.py: load_ensemble`（5 折 softmax 集成）。

> 旧版 MediaPipe 链权重（`action_transformer_3cls_fold*`）已移除：同一测试段上
> 帧精度 76.2% vs RTM 链 88.2%，且高视角漏检率高（单段最高 45%）。如需复现旧结果，
> 骨架提取仍保留 `--chain mediapipe` legacy 模式。

## 运行环境

| 项目 | 要求 |
| --- | --- |
| GPU | 必须（RF-DETR 检测 + ViT 编码），显存 ≥ 16GB 推荐；`--chunk 48` 时 ViT 约 14GB |
| 系统 | Linux（Windows 未测试） |
| Python | 3.10+ |

```bash
conda create -n tennis python=3.10 -y
conda activate tennis
pip install torch --index-url https://download.pytorch.org/whl/cu130   # 按实际 CUDA 版本
pip install rfdetr rtmlib onnxruntime scipy transformers==4.49.0 \
            opencv-python numpy Pillow
# 仅当需要使用 legacy MediaPipe 链时:
# pip install mediapipe==0.10.9
```

> `transformers` 版本请保持 **4.49.0**：ViT 前向直接调用 Qwen2.5-VL 内部结构
> （`visual_tokens_1280`），升级版本可能不兼容。

**需要手动下载的模型**（体积大，不进 git）：

1. **RTMPose-x onnx**（约 200MB，① 阶段 B 必需）：
   ```bash
   wget https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip
   unzip rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip
   cp rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629/end2end.onnx \
      action_recognition/weights/rtmpose-x_end2end.onnx
   ```
2. **RF-DETR 权重**（约 370MB）：首次运行自动下载到 `~/.roboflow/models/`，无需手动处理。
3. **Qwen2.5-VL-3B-Instruct**（约 6GB）：默认从 HuggingFace 自动下载；
   或下载到本地后所有命令加 `--qwen /本地路径/Qwen2.5-VL-3B-Instruct`。

## 快速开始

在**仓库根目录**下运行（`action_recognition/` 与 `src/`、`weights/` 同级）。

### ① 提取 3D 骨架（RTM 链：GPU 检测 + CPU 姿态 + GPU 提升，约 2 分钟 / 660 帧）

```bash
conda activate tennis
python action_recognition/extract_pose.py --video in.mp4 --out in_pose.json
```

可选参数：`--det-cache det.npz` 复用已有 RF-DETR 检测（跳过阶段 A）；
`--save-det det.npz` 保存检测供复用；`--workers 8` 调整 CPU 进程数。
legacy MediaPipe 链：`--chain mediapipe --mode full|crop|tiles`（参数同旧版）。

### ② 提取 ViT 特征（GPU，约 1 分钟 / 660 帧）

```bash
python action_recognition/extract_features.py --skeleton in_pose.json --out in_feats.npz \
    --qwen /本地路径/Qwen2.5-VL-3B-Instruct
```

### ③ 推理并渲染标注视频（GPU，1–2 分钟）

```bash
# 基础版: 骨架 + 动作标签
python action_recognition/infer.py --video in.mp4 --skeleton in_pose.json --out pred.mp4 \
    --qwen /本地路径/Qwen2.5-VL-3B-Instruct

# 完整版: 动作识别 + 球场关键点连线 + 右侧俯视热力图/跑动统计
python action_recognition/infer.py --video in.mp4 --skeleton in_pose.json --out pred.mp4 \
    --qwen /本地路径/Qwen2.5-VL-3B-Instruct --court-weights weights/court_heatmap.pth

# 多视角权重 (侧面/正面 footage)
python action_recognition/infer.py ... \
    --ckpts action_recognition/weights/action_transformer_rtm_v2_fold{0,1,2,3,4}.pt

# 附带精度评估 (标注 txt 每行: "xxx 起始秒 结束秒 xxx 标签")
python action_recognition/infer.py ... --gt in.txt
```

第②步产物 `in_feats.npz` 会被第③步自动复用（`--feats-cache` 指定路径，默认
`<out去后缀>_feats.npz`）；重复运行 / 调渲染参数时无需重新编码特征。

## 输出说明

- **标注视频**（`--out` 指定）：
  - 原画面上叠加 COCO17 骨架（漏检帧自动插值，不闪烁）、人物包围框、
    框上方大字动作标签（ready 黄 / forehand 蓝 / backhand 绿）；
  - `--court-weights` 时画面右侧扩展 640px 栏：1.5 倍放大球场俯视图 + JET 热力
    （球员位置累积）+ 90 帧轨迹尾迹 + 底部大字号跑动统计（总距离 / 平均 / 最大速度 /
    场地覆盖 X-Y 范围），原画面上同时绘制球场关键点连线与球网线。
- **控制台**：帧级精度、逐类召回（给 `--gt` 时）、跑动统计汇总。

## 实测表现（raw 滑窗口径，无后处理）

| 测试集 | 帧精度 | 说明 |
| --- | --- | --- |
| 近景 rear 17 段 5-fold CV | 99.0% | 训练分布内 |
| 单段高视角测试片段（660 帧） | **88.0%**（ready 86.4 / 正手 95.0 / 反手 90.5 召回） | 默认 ssl 权重 |
| 高视角 12 段（含上者，macro） | **87.9%** | 默认 ssl 权重；rtm_v2 权重 82.9% |
| 侧面视角（训练未覆盖的哨兵段） | 83.7% | rtm_v2 权重 |

高视角下人物占比小、识别难度本身更高；RTM 链在高视角 12 段上漏检率 0%
（legacy MediaPipe 链同集合漏检率最高 45%，是其精度崩塌的主因）。

## 注意事项

- 机位假设为**固定机位**；切镜/剧烈运镜的视频骨架提取不保证稳定。
- 视频帧率建议 30fps（特征与滑窗均按 30fps 设计）；其他帧率可先转码：
  `ffmpeg -i in.mp4 -vf fps=30 in30.mp4`。
- 主球员选择规则为**每帧最大面积行人框**（近端球员）；若画面中有更近的
  观众/球童遮挡，请先裁剪画面。
- 球场俯视图精度依赖 `src/court` 关键点检测质量，detection 失败会 assert 报错。
- 本模型无需能量门控（旧模型遗留的 ready 召回问题已通过重训练解决）。

## 目录结构

```
action_recognition/
├── README.md
├── requirements.txt
├── weights/
│   ├── action_transformer_rtm_ssl_fold{0..4}.pt  # 默认 5 折权重 (最优, rear+elevated)
│   ├── action_transformer_rtm_v2_fold{0..4}.pt   # 多视角 5 折权重 (含侧/正面)
│   ├── vp3d_tcn_lifter.pt                        # ① 阶段 C 的 3D 提升器
│   └── rtmpose-x_end2end.onnx                    # ① 阶段 B 的 2D 姿态 (需手动下载, 不入 git)
├── extract_pose.py        # ① 骨架提取: RF-DETR → RTMPose-x → VP3D-TCN (默认)
│                          #    或 legacy MediaPipe (--chain mediapipe)
├── extract_features.py    # ② 冻结 Qwen2.5-VL ViT 特征提取 (GPU)
├── model.py               # 时序 Transformer 定义 + 5 折集成加载
└── infer.py               # ③ 推理 + 标注渲染 (+ 可选球场俯视图)
```

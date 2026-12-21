# 轻量化人行道语义分割与算法展示应用

基于 Cityscapes 的人行道二分类研究：对精简 ENet 做通道缩减，比较注意力机制的实际收益，并把已验证的 A / L0 模型集成进 Windows 桌面软件。

- 研究代码：`code/`
- 实验记录：`experiments/attention_gate/`
- 结果图表：`results/`
- 桌面软件：[applications/sidewalk_desktop](applications/sidewalk_desktop/README.md)

## 任务与数据

- 数据集：Cityscapes，二分类，`labelId=8`（人行道）作为前景
- 划分：2,975 张训练 / 500 张验证
- 指标：人行道 IoU、边界 IoU、mIoU；精度为 100 轮训练、种子 42/43/44 的均值 ± 样本标准差

## 模型与结果

| 模型 | 说明 | 参数量 | GFLOPs | 人行道 IoU | 边界 IoU | mIoU |
|---|---|---|---|---|---|---|
| A | 精简 ENet 基线 | 263,640 | 9.9401 | 64.197 ± 0.024 | 52.922 ± 0.168 | 81.022 |
| B | 原宽通道注意力 | 266,992 | 9.9410 | 65.301 ± 0.166 | — | — |
| L0 | 通道缩减 16→48→96→48→16，无注意力 | 161,688 | 7.1561 | 63.651 ± 0.920 | 51.963 ± 0.675 | 80.727 |

L0 相对 A 的取舍：

- 参数量 −38.67%
- FLOPs −28.01%
- 人行道 IoU −0.545 / −0.959pp
- mIoU −0.295pp（数值见 `results/` 中的 JSON）

推理开销（RTX 4060 Laptop 8 GB）：

| 场景 | A | L0 | 变化 |
|---|---|---|---|
| 纯推理 | 9.172 / 9.534 ms，108.09 fps | 8.382 / 8.499 ms，118.18 fps | −8.62% 耗时 |
| 完整 PNG 流程 | 333.230 ms，2.986 fps | 345.098 ms，2.884 fps | +3.56% 耗时 |
| 显存占用 | 448.8 MiB | 318.8 MiB | −28.97% |

完整 PNG 流程包含读写与预处理，L0 在该链路下没有端到端加速；该结论仅适用于上述单机测试。

## 实验结论（含负结果）

- B 相对 A 的人行道 IoU 提升 +1.104pp，说明同一架构上注意力有正收益。
- C（将 CA 换成 h-swish）低于 B，未采用。
- D / E 混合门控方案未通过双指标筛选。
- L1 仅完成单种子实验，不足以支撑结论。
- FP16 预检失败，最终以 FP32 ONNX 交付；A 与 L0 各通过 500 张图的 ONNX 推理验收（保留 BN、关闭融合与 TF32）。
- 以上均为离线验证，未做桌面端长时运行测试。

## 桌面软件

`applications/sidewalk_desktop/` 提供 Windows + NVIDIA GPU 的图片/视频推理界面，集成 A 与 L0。

- 运行源码版：`python applications/sidewalk_desktop/app.py`
- 启动器按 `SIDEWALK_PYTHON` → `.venv` → Conda → PATH 顺序寻找解释器
- 打包：PyInstaller 6.16.0，执行 `\applications\sidewalk_desktop\build_gpu.ps1 -Python <python> -OutputDirectory <dir> -PackagingTools <dir>`，产物在 `dist/SidewalkGPU/`
- 结果目录：EXE 写入 `%LOCALAPPDATA%\SidewalkSegmentation\results`；源码运行写入 `experiments/attention_gate/desktop_outputs/日期_任务号`
- `SidewalkGPU_Windows_x64_20261111.zip` 尚未发布到 Release

逐文件说明见 [桌面软件 README](applications/sidewalk_desktop/README.md)。

## 环境

- Windows 11（26200）、Python 3.9.25
- torch 2.5.1+cu121、torchvision 0.20.1+cu121
- onnxruntime-gpu 1.19.2（CUDA 12 / cuDNN 9）
- NumPy 1.26.4、Pillow 9.3.0、OpenCV 4.12.0（`requirements.txt` 写 4.10.0.84）、Tkinter

## 目录结构

```text
sidewalk-segmentation-thesis/
├── code/                 # 51 项：model_enet、model_deeplabv3plus、model_segformer、
│                         # model_fastscnn、train_*/eval_*、components/、pipeline/
├── experiments/
│   └── attention_gate/   # protocol_v1_2.json、候选模型脚本、benchmark_*、desktop_outputs/
├── results/              # 46 项结果与 figures/compact_tradeoff_20261107.png/pdf
├── applications/
│   └── sidewalk_desktop/ # 桌面软件、A/L0 ONNX 与权重、models.json、截图
├── tools/                # verify_archived_snapshot.py 等
├── archive/              # 归档快照（README + figures_legacy + generated_configs_legacy）
├── code_sam/             # 9 个历史标注脚本（SAM、labelme→mask、海口切片）
└── run.ps1               # 批量运行入口
```

模型文件：`A_seed42.onnx`（1,158,950 B）、`L0_seed42.onnx`（746,323 B）及各 `.pth`，种子 42，分别在第 92 / 88 轮，合计约 3.7 MiB，位于 `applications/sidewalk_desktop/models/`。

## 许可

仓库未声明 License。

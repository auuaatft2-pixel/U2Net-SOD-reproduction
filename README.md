# U²-Net 显著性检测复现（小学期）

复现论文：**U²-Net: Going Deeper with Nested U-Structure for Salient Object Detection** (Qin et al., Pattern Recognition 2020)
官方代码：https://github.com/xuebinqin/U-2-Net

## 目录结构（项目根：D:\U2Net_SOD）
```
U2Net_SOD/
├── code/               官方代码 + 本项目改造脚本
│   ├── train.py            适配 4060 的训练脚本（日志/AMP/checkpoint/TensorBoard）
│   ├── plot_loss.py        从 CSV 画 loss 曲线
│   ├── u2net_train.py      官方原始训练脚本（保留对照）
│   ├── u2net_test.py       官方推理脚本
│   ├── model/ data_loader.py
├── data/
│   ├── DUTS-TR/         训练集：DUTS-TR-Image/  DUTS-TR-Mask/
│   └── test/            测试集：ECSSD/ DUT-OMRON/ HKU-IS/ PASCAL-S/ DUTS-TE
├── checkpoints/        训练存档（.pth 权重 + last.ckpt 续训档）
├── logs/               train_*.log、loss_*.csv、tb/（TensorBoard）
├── results/            推理输出的显著图
├── records/            复现记录（提交材料）
│   ├── bug_log.md          Bug 与解决
│   ├── 训练记录.md          训练流水与超参
│   ├── loss_curves/        loss 曲线图
│   └── screenshots/        训练/结果截图
└── requirements.txt
```

## 数据与权重（未随仓库上传）
为控制体积，`data/`（数据集 465MB）与 `checkpoints/`（训练权重 7GB）**未纳入 Git**，需自行准备：

- **数据集 DUTS**：官方下载 http://saliencydetection.net/duts/ ，解压后按上面目录结构放入 `data/DUTS-TR/` 与 `data/test/`。
- **训练权重**：运行下方“训练”命令自行训练生成于 `checkpoints/`；或用官方预训练权重 `u2net.pth`（见官方仓库 https://github.com/xuebinqin/U-2-Net ），放入 `code/saved_models/u2net/`。
- 复现的定量结果见 `records/metrics_DUTS-TE.txt` 与 `records/对照表_DUTS-TE.md`。

## 环境
conda 环境 `unet1`：Python 3.13 / PyTorch 2.12.0+cu126 / CUDA 12.6。
Python 路径：`C:\Users\auuaatft\anaconda3\envs\unet1\python.exe`

## 训练
```bash
# 在 code 目录下
python train.py                       # 默认 U2NET, batch 6, AMP 开, 60 epoch
python train.py --batch_size 4        # 显存不够时调小
python train.py --model u2netp        # 训轻量版做对比
python train.py --resume ../checkpoints/u2net/last.ckpt   # 断点续训
```
训练时另开终端看曲线：`tensorboard --logdir ../logs/tb`

## 画 loss 曲线
```bash
python plot_loss.py        # 自动取最新 CSV，输出到 records/loss_curves/
```

## 推理（用官方脚本）
把待测图放进 `code/test_data/test_images/`，模型放进 `code/saved_models/u2net/`，运行 `python u2net_test.py`。

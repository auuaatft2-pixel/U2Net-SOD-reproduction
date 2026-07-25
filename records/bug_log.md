# Bug 与解决记录

> 复现过程中遇到的问题、原因分析与解决方法。按时间顺序记录，写报告"系统实现/测试"部分时直接引用。
> 记录格式：**现象**（报错/异常）→ **原因** → **解决** → （可选）**截图**。

---

## Bug #1：ModuleNotFoundError: No module named 'skimage'

- **现象**：首次运行 `train.py`，导入 `data_loader` 时报错
  ```
  File "data_loader.py", line 5, in <module>
      from skimage import io, transform, color
  ModuleNotFoundError: No module named 'skimage'
  ```
- **原因**：官方 `data_loader.py` 用 scikit-image 读图与做几何变换，但 `unet1` 环境未安装该包。
- **解决**：`pip install scikit-image`（装上 0.26.0，附带 imageio / tifffile）。
- **日期**：2026-07-24

## Bug #2：训练日志被 `F.upsample` 弃用告警刷屏

- **现象**：每次前向都打印
  ```
  UserWarning: nn.functional.upsample is deprecated. Use nn.functional.interpolate instead.
  ```
  日志中充满告警，影响可读性。
- **原因**：官方 `model/u2net.py` 的 `_upsample_like` 用了 PyTorch 已弃用的 `F.upsample`（torch 2.x 下仍可运行但每次告警）。
- **解决**：改为等价的 `F.interpolate(src, size=..., mode='bilinear', align_corners=False)`，功能不变、告警消失。
- **日期**：2026-07-24

---

## Bug #4：训练到 epoch 9 崩溃 —— CUDA device-side assert（BCELoss 输入越界）

- **现象**：训练进行到 epoch 9 / ite 11140 时突然崩溃，刷屏报错后进程退出：
  ```
  Loss.cu:102: Assertion `input_val >= zero && input_val <= one` failed.
  torch.AcceleratorError: CUDA error: device-side assert triggered
  （调用栈停在 scaler.scale(loss).backward()）
  ```
- **原因**：BCELoss 要求预测值落在 [0,1]。模型输出经 sigmoid 本应满足，但**混合精度用的 float16 动态范围过小**，训练数个 epoch 后深层网络的中间激活溢出为 `NaN`，`sigmoid(NaN)=NaN`，既不满足 `>=0` 也不满足 `<=1`，于是触发断言。属于 float16 AMP 在深网络上的典型数值不稳定。
- **解决**：把 AMP 的计算精度从 `torch.float16` 换成 **`torch.bfloat16`**。bf16 指数范围与 fp32 相同、不会溢出成 NaN，数值稳定；RTX 4060（Ada 架构）原生支持。bf16 无需 loss scaling，故同时关闭 `GradScaler`。改动见 `code/train.py`（amp_dtype = torch.bfloat16）。
- **恢复**：得益于每 2000 iter 的自动存档，从 `checkpoints/u2net/last.ckpt`（ite 10000）续训，仅损失约 1 个 epoch，无需从头再来。
- **日期**：2026-07-24

## 预留：训练中常见问题（遇到再填）

## Bug #3：CUDA out of memory（如遇到）
- **现象**：`torch.cuda.OutOfMemoryError: CUDA out of memory ...`
- **原因**：4060 Laptop 仅 8GB，batch_size 过大 / 未开 AMP。
- **解决**：调小 `--batch_size`（如 4）、确认 AMP 开启（默认开）、必要时关掉其他占显存程序。

## Bug #N：（待补充）
- **现象**：
- **原因**：
- **解决**：

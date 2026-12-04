# 在 Jetson Orin 上加速这套视觉

## 结论先说

| 方案 | 整体速度 | 纯推理 | 角点精度 | 建议 |
|---|---|---|---|---|
| 原版 PyTorch (FP32) | 1.0x | 1.0x | 基准 | 调试用 |
| **TensorRT FP16** | **2.9x** | **4.9x** | 中位 **0.88 px**（imgsz 768） | ✅ **用这个** |
| TensorRT INT8 | 1.7x | 3.1x | 中位 **2.89 px**，还漏检 2/16 | ❌ 不要用于关键点 |

INT8 的纯推理只比 FP16 快 0.6 ms（6.0 → 5.4 ms，imgsz 1280 实测），
但角点误差从 0.40 px 涨到 2.89 px。
角点误差直接进 PnP：3 m 处数字宽约 73 px，2.89 px 的偏差就是 **4% 的距离误差**，
p90 到 6.6 px 时接近 **9%** —— 打靶会明显偏。

**剪枝不用考虑**：这个模型已经只有 2.65 M 参数 / 6.6 GFLOPs，
结构化剪枝必须重训才能提速，收益还不如换个精度。

## 实测数据（RTX 3050 Ti Laptop，20 张实拍图）

### imgsz 768（= 当前 DETECTION_IMAGE_SIZE）

| | 前处理 | 推理 | 后处理 | 合计 | 角点误差 |
|---|---|---|---|---|---|
| FP32 (.pt) | 6.2 ms | 18.0 ms | 2.8 ms | 27.0 ms | 基准 |
| **FP16 (.engine)** | 4.5 ms | **3.7 ms** | 1.0 ms | **9.3 ms** | 中位 **0.88 px**（3 m 处 ≈1.2% 距离误差） |

整体 **2.91x**，纯推理 **4.86x**，零漏检。

### imgsz 1280（换更大输入时的参考）

| | 前处理 | 推理 | 后处理 | 合计 | 角点误差(中位) |
|---|---|---|---|---|---|
| FP32 (.pt) | 9.6 ms | 16.6 ms | 2.0 ms | 28.2 ms | 基准 |
| FP16 (.engine) | 9.7 ms | 6.0 ms | 1.3 ms | 17.0 ms | **0.40 px** |
| INT8 (.engine) | 9.7 ms | 5.4 ms | 1.2 ms | 16.3 ms | **2.89 px**，漏检 2/16 |

### 整条管线（真实相机，含细化 + PnP + EKF）

```
best.pt           35.3 fps
best_fp16.engine  49.0 fps     ← 已经顶到相机上限(20 ms 曝光 = 50 fps)
```

也就是说：换引擎之后**模型不再是瓶颈**，瓶颈回到相机曝光。
想再快就得压短曝光或降 imgsz，不是继续压模型。

注意 **前处理占了 4.5~9.7 ms**，是 CPU 上的 letterbox + 归一化，
Orin 的 ARM CPU 只会更慢。所以到 Jetson 上第一刀应该砍 `DETECTION_IMAGE_SIZE`：

| imgsz | 前处理 | 推理 |
|---|---|---|
| 640 | 1.9 ms | 15.2 ms |
| 768 | 4.0 ms | 20.2 ms |
| 1024 | 7.3 ms | 21.1 ms |
| 1280 | 13.2 ms | 15.6 ms |

（推理那列不单调是因为笔记本 GPU 有热降频，看前处理那列更稳。）

## 步骤

### 1. 把整个 ArmorVision 文件夹拷到 Jetson

`best.pt`、`deploy/`、`main.py` 都要带上。

### 2. 在 Jetson 上编译引擎

```bash
cd ~/ArmorVision
python3 deploy/export_engine.py --imgsz 1024 --precision fp16
```

- `--imgsz` 必须和 `main.py` 里 `DETECTION_IMAGE_SIZE` 一样，否则引擎会变成动态形状，提速打折。
- 编译一般 3~10 分钟（Orin NX）。产物是 `best.engine`。
- 想要 INT8 就加 `--precision int8`，但**先看 bench 的角点误差再决定**。

### 3. 让程序用引擎

改 `main.py` 顶部 ② 检测段一行：

```python
DETECTION_MODEL = "best_fp16.engine"      # 原来是 "best.pt"
```

其它代码不用动。`armorDetect.py` 已经显式传了 `task="pose"`，
不会把引擎当成普通检测模型解码（这一步漏了会表现成"跑得动但一个都检不出来"）。

### 4. 验证

```bash
python3 deploy/bench.py --imgsz 1024 --engine best_fp16.engine
```

会打印前处理/推理/后处理耗时、整体加速比、以及**相对 FP32 的角点误差**。
角点中位误差应在 0.5 px 以内；如果超过 2 px，说明引擎建错了（多半是 imgsz 不匹配）。

## 三个容易踩的坑

1. **引擎不能跨机器复制**。`.engine` 绑定 GPU 架构和 TensorRT 版本，
   在台式机编好的拷到 Orin 上必然加载失败，必须现场编。
2. **task 必须显式给**。`YOLO("xx.engine")` 猜不出 pose，会按 detect 解码，
   结果是一个框都没有。本项目已经在 `armorDetect.py` 里固定 `task="pose"`。
3. **INT8 校准图要是真实画面**。`deploy/samples/` 里已经放了 40 张实拍图，
   直接用就行；换镜头/换曝光后要重拍，否则校准尺度不对。
   校准 yaml 需要 `kpt_shape: [4, 2]`，少了会直接报错。

## 如果还想更快

按收益排序：

1. **降 imgsz**（640/768）：前处理 + 推理同时下降，是最直接的一刀。
   代价是远处小板子变小，先测检出率再定。
2. **FP16 引擎**：本次已做，约 2.8x。
3. **把 letterbox 挪到 GPU**：省掉那 10 ms 的 CPU 预处理，但要自己写前后处理，
   工作量不小，收益受 CPU 限制时很值。
4. INT8 + QAT（量化感知训练）：要用训练集重新训一轮，才可能既快又不掉角点精度。
   没有训练集/时间就不要碰。

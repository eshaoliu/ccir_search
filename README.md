# LRAT 训练启动说明

本项目使用 `accelerate` + `PyTorch` 对 `Qwen3-Embedding-0.6B` 进行微调，训练数据为 `LRAT-Train` 中的 query-doc 对比学习样本。

## 文件说明

| 文件 | 说明 |
|------|------|
| `train.py` | 训练脚本，包含模型加载、数据读取、损失计算、训练循环与断点续训逻辑 |
| `accelerate_config.yaml` | `accelerate` 分布式启动配置，定义机器数、进程数、混合精度等 |

## 训练超参数

`train.py` 中硬编码的关键参数如下：

- **模型路径**：`/root/autodl-tmp/models/Qwen3-Embedding-0.6B`
- **训练数据**：`/root/autodl-tmp/datasets/LRAT-Train/LRAT-training-pairs.jsonl`
- **输出目录**：`/root/autodl-tmp/output/LRAT-Qwen3-Embedding-0.6B`
- **最大序列长度**：256
- **每样本负例数**：3
- **单卡 batch size**：4
- **梯度累积步数**：8
- **训练轮数**：3
- **学习率**：2e-5
- **温度系数**：0.02
- **权重衰减**：0.01
- **warmup 比例**：5%
- **日志间隔**：10 步
- **保存间隔**：500 步
- **随机种子**：42

`accelerate_config.yaml` 中的分布式与精度配置：

- **计算环境**：单机 4 进程
- **分布式类型**：MULTI_GPU
- **GPU 选择**：全部可用 GPU
- **混合精度**：bf16
- **是否使用 CPU**：否

## 启动训练

### 1. 多卡分布式训练（推荐）

使用 `accelerate` 启动脚本，自动加载 `accelerate_config.yaml`：

```bash
cd /root/autodl-tmp
accelerate launch --config_file accelerate_config.yaml train.py
```

该命令会启动 4 个 GPU 进程，使用 `bf16` 混合精度进行分布式训练。

### 2. 单卡训练

如果只有单张 GPU 或希望快速验证，可直接运行：

```bash
cd /root/autodl-tmp
python train.py
```

注意：单卡运行时有效 batch size 为 `BATCH_SIZE * GRAD_ACCUM_STEPS = 4 * 8 = 32`，与多卡不同。

## 断点续训

训练脚本支持从之前的 checkpoint 继续训练，可通过 `--resume_from_checkpoint` 参数指定检查点目录。

```bash
# 假设已有 checkpoint-500
cd /root/autodl-tmp
accelerate launch --config_file accelerate_config.yaml train.py \
    --resume_from_checkpoint output/LRAT-Qwen3-Embedding-0.6B/checkpoint-500
```

脚本会从 checkpoint 名称中解析出已训练步数，并自动跳过已训练过的样本，同时恢复 optimizer、scheduler 与 random state（如果存在 `accelerator_state` 目录）。

## 输出结构

训练完成后，输出目录结构如下：

```text
output/LRAT-Qwen3-Embedding-0.6B/
├── checkpoint-500/               # 中间检查点
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── accelerator_state/        # accelerate 内部状态（用于完整断点续训）
├── checkpoint-1000/
│   └── ...
└── final/                        # 最终模型
    ├── config.json
    ├── model.safetensors
    └── tokenizer.json
```

## 注意事项

1. 请确保 `models/Qwen3-Embedding-0.6B` 与 `datasets/LRAT-Train/LRAT-training-pairs.jsonl` 已存在。
2. 多卡训练时，`accelerate` 会自动根据 `accelerate_config.yaml` 分配 GPU，无需手动设置 `CUDA_VISIBLE_DEVICES`。
3. 如需修改超参数，请直接编辑 `train.py` 中的对应常量。

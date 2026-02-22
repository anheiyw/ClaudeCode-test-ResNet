# ResNet 深度学习框架

一个基于 PyTorch 的 ResNet（残差神经网络）实现，支持预训练权重、多种数据集和完整的训练工具。

## 特性

- **完整的 ResNet 架构**：ResNet-18、ResNet-34、ResNet-50、ResNet-101、ResNet-152
- **预训练权重**：下载并使用 PyTorch 官方 ImageNet 预训练权重
- **常用数据集**：内置支持 CIFAR-10、CIFAR-100 和 ImageNet
- **训练工具**：自动混合精度、梯度裁剪、学习率调度
- **检查点管理**：自动保存和恢复训练
- **日志记录**：TensorBoard 集成和进度跟踪
- **支持 PyTorch 2.x**：支持 `torch.compile()` 加速训练

## 安装

### 环境要求

- Python 3.10+
- PyTorch 2.5+
- CUDA（可选，用于 GPU 训练）

### 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 训练模型

从零开始在 CIFAR-10 上训练 ResNet-50：

```bash
python scripts/train.py --model resnet50 --dataset cifar10 --epochs 100
```

使用 ImageNet 预训练权重训练：

```bash
python scripts/train.py --model resnet50 --dataset cifar10 --pretrained true --epochs 100
```

### 评估模型

```bash
python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth --dataset cifar10
```

## 项目结构

```
Resnet/
├── src/
│   ├── models/          # 模型架构
│   │   ├── blocks.py    # BasicBlock 和 Bottleneck 残差块
│   │   ├── resnet.py    # 主 ResNet 类
│   │   └── variants.py  # 工厂函数
│   ├── data/            # 数据加载和变换
│   ├── engine/          # 训练引擎
│   └── utils/           # 工具函数（指标、检查点、日志）
├── scripts/             # 可执行脚本
│   ├── train.py         # 训练脚本
│   └── evaluate.py      # 评估脚本
├── config.yaml          # 配置文件
├── requirements.txt     # 依赖项
└── README.md
```

## 可用模型

| 模型      | 参数量  | 块类型       | ImageNet Top-1 准确率 |
|-----------|---------|--------------|----------------------|
| ResNet-18 | 11.7M   | BasicBlock   | 69.8%                |
| ResNet-34 | 21.8M   | BasicBlock   | 73.3%                |
| ResNet-50 | 25.6M   | Bottleneck   | 76.1%                |
| ResNet-101| 44.5M   | Bottleneck   | 77.4%                |
| ResNet-152| 60.2M   | Bottleneck   | 78.3%                |

## 命令行参数

### 训练

```bash
python scripts/train.py [选项]
```

**模型参数：**
- `--model`：模型架构（resnet18、resnet34、resnet50、resnet101、resnet152）
- `--pretrained`：使用预训练权重（true/false）
- `--num-classes`：输出类别数

**数据集参数：**
- `--dataset`：数据集名称（cifar10、cifar100、imagenet）
- `--data-dir`：数据目录
- `--batch-size`：批次大小
- `--no-augmentation`：禁用数据增强

**训练参数：**
- `--epochs`：训练轮数
- `--lr`：学习率
- `--optimizer`：优化器（sgd、adam、adamw）
- `--scheduler`：学习率调度器（step、multistep、cosine、exponential、onecycle）
- `--weight-decay`：权重衰减

**硬件参数：**
- `--device`：设备（cuda、cpu、mps）
- `--mixed-precision`：启用自动混合精度

### 评估

```bash
python scripts/evaluate.py --checkpoint 检查点路径 [选项]
```

## 使用示例

### Python API

```python
import torch
from src.models import resnet50
from src.data import get_cifar10_loaders
from src.engine import Trainer, configure_optimizer_and_scheduler
from src.utils import TrainLogger, CheckpointManager

# 创建模型
model = resnet50(pretrained=True, num_classes=10)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 加载数据
train_loader, val_loader = get_cifar10_loaders(batch_size=128)

# 设置训练
criterion = torch.nn.CrossEntropyLoss()
optimizer, scheduler = configure_optimizer_and_scheduler(
    model, lr=0.1, epochs=100
)

# 创建训练器
logger = TrainLogger(log_dir="./outputs/logs")
checkpoint_manager = CheckpointManager(checkpoint_dir="./outputs/checkpoints")

trainer = Trainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    optimizer=optimizer,
    criterion=criterion,
    device=device,
    logger=logger,
    scheduler=scheduler,
    checkpoint_manager=checkpoint_manager,
)

# 开始训练
trainer.train(num_epochs=100)
```

### 迁移学习

```python
from src.models import resnet50

# 加载预训练模型（1000 个 ImageNet 类别）
model = resnet50(pretrained=True, num_classes=1000)

# 为你的数据集替换最后一层
import torch.nn as nn
model.fc = nn.Linear(2048, 你的类别数)

# 使用较低的学习率微调
optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
```

## 预训练权重

预训练权重会自动从 PyTorch 官方仓库下载：

- ResNet-18: `resnet18-f37072fd.pth`
- ResNet-34: `resnet34-b627a593.pth`
- ResNet-50: `resnet50-0676ba61.pth`
- ResNet-101: `resnet101-63fe2227.pth`
- ResNet-152: `resnet152-394f9c45.pth`

权重缓存在 `~/.cache/torch/hub/checkpoints/` 目录。

## 默认训练配置

### CIFAR-10

```bash
python scripts/train.py \
    --model resnet50 \
    --dataset cifar10 \
    --epochs 100 \
    --batch-size 128 \
    --lr 0.1 \
    --scheduler cosine
```

预期准确率：~95%

### ImageNet

```bash
python scripts/train.py \
    --model resnet50 \
    --dataset imagenet \
    --epochs 90 \
    --batch-size 256 \
    --lr 0.1 \
    --scheduler step
```

预期准确率：~76% (Top-1)

## TensorBoard

使用 TensorBoard 监控训练：

```bash
tensorboard --logdir outputs/logs
```

然后在浏览器中打开 `http://localhost:6006`

## 配置文件

你也可以使用 `config.yaml` 进行训练配置：

```yaml
model:
  name: "resnet50"
  pretrained: true

dataset:
  name: "cifar10"
  batch_size: 128

training:
  epochs: 100
  lr: 0.1
  optimizer: "sgd"
  scheduler: "cosine"
```

## 自定义 Skills

项目包含自定义 Claude Code Skills，可以简化常用操作：

- `/resnet-train` - 快速启动训练
- `/resnet-eval` - 评估模型
- `/resnet-pretrain` - 管理预训练权重

详见 `.claude/skills/README.md`

## 许可证

MIT License

## 参考文献

- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (He et al., 2015)
- [PyTorch Official Models](https://pytorch.org/vision/stable/models.html)

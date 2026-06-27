# LLaDA 复现快速启动指南

> 8卡4090 环境下的快速启动手册

---

## 快速开始

### 第一步：环境配置 (5分钟)

```bash
# 1. 创建虚拟环境
conda create -n llada python=3.10 -y
conda activate llada

# 2. 安装 PyTorch (CUDA 11.8)
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# 3. 安装依赖
pip install transformers==4.38.2 accelerate datasets gradio peft bitsandbytes

# 4. 验证安装
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

### 第二步：下载模型 (30分钟)

```bash
# 下载 LLaDA-8B-Instruct (用于推理)
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./models/LLaDA-8B-Instruct

# 或者使用镜像 (国内加速)
HF_ENDPOINT=https://hf-mirror.com huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./models/LLaDA-8B-Instruct
```

### 第三步：运行推理 (1分钟)

```bash
# 交互式对话
python chat.py

# 或者运行批量推理示例
python generate.py
```

---

## 每日学习计划

### Day 1-2: 代码理解

**目标：理解核心代码**

```bash
# 阅读代码
cat generate.py
cat get_log_likelihood.py

# 运行示例
python chat.py
```

**学习要点：**
- [ ] 理解 `forward_process` 的作用
- [ ] 理解 `generate` 函数的去噪循环
- [ ] 理解 CFG 的实现
- [ ] 理解损失函数的计算

### Day 3-5: 推理与评估

**目标：掌握推理和评估**

```bash
# 参数调优实验
python -c "
from generate import generate
# 测试不同参数
params = [
    {'steps': 64, 'gen_length': 64, 'block_length': 32},
    {'steps': 128, 'gen_length': 128, 'block_length': 64},
    {'steps': 256, 'gen_length': 256, 'block_length': 128},
]
"
```

**学习要点：**
- [ ] 理解不同参数的影响
- [ ] 掌握评估方法
- [ ] 完成 Reversal Curse 实验

### Day 6-10: SFT 微调

**目标：完成 SFT 微调实验**

```bash
# 运行 LoRA 微调
python sft_lora.py

# 监控训练
tensorboard --logdir ./sft_output
```

**学习要点：**
- [ ] 理解 SFT 数据格式
- [ ] 掌握 LoRA 配置
- [ ] 监控训练过程

### Day 11-17: 小规模预训练

**目标：完成小规模预训练**

```bash
# 运行预训练
python pretrain_small.py

# 监控 GPU
watch -n 1 nvidia-smi
```

**学习要点：**
- [ ] 理解预训练流程
- [ ] 掌握训练稳定性技巧
- [ ] 分析训练曲线

---

## 常用命令

### 模型相关

```bash
# 下载模型
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./models/LLaDA-8B-Instruct

# 检查模型文件
ls -la ./models/LLaDA-8B-Instruct/
```

### 推理相关

```bash
# 交互式对话
python chat.py

# 批量推理
python generate.py

# Gradio Demo
python app.py
```

### 评估相关

```bash
# lm-eval 评估
bash eval_llada_lm_eval.sh

# OpenCompass 评估
bash eval_llada_opencompass.sh

# Reversal Curse 实验
python eval_reverse.py --type ftb --eos_inf
python eval_reverse.py --type btf --eos_inf
```

### 训练相关

```bash
# SFT 微调
python sft_lora.py

# 分布式训练
accelerate launch sft_distributed.py

# 预训练
python pretrain_small.py
```

### 监控相关

```bash
# GPU 监控
watch -n 1 nvidia-smi

# 训练监控
tensorboard --logdir ./output

# 日志查看
tail -f ./output/training.log
```

---

## 关键文件说明

| 文件 | 用途 | 运行命令 |
|------|------|----------|
| `chat.py` | 交互式对话 | `python chat.py` |
| `generate.py` | 批量推理 | `python generate.py` |
| `get_log_likelihood.py` | 似然估计 | `python get_log_likelihood.py` |
| `eval_llada.py` | lm-eval 集成 | `bash eval_llada_lm_eval.sh` |
| `eval_reverse.py` | Reversal 实验 | `python eval_reverse.py --type ftb` |
| `app.py` | Gradio Demo | `python app.py` |

---

## 常见问题

### Q1: 显存不足怎么办？

```bash
# 方案1: 使用 bf16
model = AutoModel.from_pretrained(..., torch_dtype=torch.bfloat16)

# 方案2: 使用量化
from transformers import BitsAndBytesConfig
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModel.from_pretrained(..., quantization_config=quantization_config)

# 方案3: 减小 batch_size
per_device_train_batch_size = 1
gradient_accumulation_steps = 16
```

### Q2: 模型加载失败？

```bash
# 确保使用 trust_remote_code=True
model = AutoModel.from_pretrained(..., trust_remote_code=True)

# 确保使用 AutoModel，不是 AutoModelForCausalLM
from transformers import AutoModel
model = AutoModel.from_pretrained(...)
```

### Q3: 评估结果不一致？

```bash
# 检查 tokenizer 版本
tokenizer = AutoTokenizer.from_pretrained(..., trust_remote_code=True)

# 检查 padding_side
tokenizer.padding_side = 'left'

# 检查 special tokens
print(tokenizer.special_tokens_map)
```

### Q4: 训练 NaN？

```bash
# 降低学习率
learning_rate = 1e-4  # 从 4e-4 降到 1e-4

# 增加梯度裁剪
max_grad_norm = 1.0

# 从 checkpoint 恢复
resume_from_checkpoint = True
```

---

## 学习检查点

### 阶段1 检查点
- [ ] 环境配置成功
- [ ] 能运行推理代码
- [ ] 理解核心代码逻辑

### 阶段2 检查点
- [ ] 完成推理实验
- [ ] 完成评估实验
- [ ] 理解评估指标

### 阶段3 检查点
- [ ] 完成 SFT 微调
- [ ] 微调效果有提升
- [ ] 理解 SFT 流程

### 阶段4 检查点
- [ ] 完成小规模预训练
- [ ] 训练曲线正常
- [ ] 理解预训练流程

---

## 进度跟踪

| 日期 | 任务 | 状态 | 笔记 |
|------|------|------|------|
| Day 1 | 环境配置 | ⬜ | |
| Day 2 | 代码学习 | ⬜ | |
| Day 3 | 推理实验 | ⬜ | |
| Day 4 | 评估实验 | ⬜ | |
| Day 5 | 参数调优 | ⬜ | |
| Day 6-8 | SFT 微调 | ⬜ | |
| Day 9-10 | SFT 评估 | ⬜ | |
| Day 11-14 | 预训练 | ⬜ | |
| Day 15-17 | 深入分析 | ⬜ | |

---

## 参考资源

1. **项目文档**：
   - `README.md` - 项目概述
   - `GUIDELINES.md` - 训练指南
   - `EVAL.md` - 评估指南

2. **学习笔记**：
   - `LLaDA_Learning_Notes.md` - 学习记录
   - `LLaDA_Interview_Preparation.md` - 面试准备
   - `LLaDA_Tech_Interview_5_Categories.md` - 五类问题

3. **复现计划**：
   - `LLaDA_Reproduction_Plan.md` - 详细计划

---

*最后更新：2026-06-28*

# LLaDA 项目复现计划 (8卡4090)

> 基于实际硬件资源（8卡4090，单卡24GB显存）制定的完整复现计划

---

## 一、资源评估与可行性分析

### 1.1 硬件资源

| 资源 | 规格 | 说明 |
|------|------|------|
| GPU | 8 × RTX 4090 | 单卡24GB显存 |
| 总显存 | 192GB | 分布式可用 |
| 互联 | NVLink/PCIe | 需确认带宽 |

### 1.2 LLaDA 资源需求

| 阶段 | 资源需求 | 8卡4090可行性 |
|------|----------|---------------|
| **推理** | 16GB (bf16) | ✅ 单卡即可 |
| **评估** | 16GB + 批量 | ✅ 单卡/多卡 |
| **SFT 微调** | ~60GB (8B, bf16, Adam) | ⚠️ 需要 ZeRO-2/3 |
| **预训练 (8B)** | ~200GB+ (bf16, Adam) | ❌ 需要更多资源 |
| **小规模预训练** | ~20GB (1B模型) | ✅ 可行 |

### 1.3 结论

**完整复现 8B 模型预训练不可行**，但可以：
1. ✅ 完整学习和理解代码
2. ✅ 进行推理和评估实验
3. ✅ 进行 SFT 微调实验（使用 LoRA 或 ZeRO）
4. ✅ 小规模预训练实验（1B 模型）
5. ✅ 学习训练流程和实现细节

---

## 二、复现计划总览

### 阶段划分

```
阶段1: 环境搭建与代码学习 (1-2天)
    ↓
阶段2: 推理与评估实验 (2-3天)
    ↓
阶段3: SFT 微调实验 (3-5天)
    ↓
阶段4: 小规模预训练实验 (5-7天)
    ↓
阶段5: 深入分析与优化 (持续)
```

### 时间线

| 阶段 | 时间 | 主要任务 | 产出 |
|------|------|----------|------|
| 阶段1 | Day 1-2 | 环境搭建、代码学习 | 环境配置、代码笔记 |
| 阶段2 | Day 3-5 | 推理、评估 | 评估结果、分析报告 |
| 阶段3 | Day 6-10 | SFT 微调 | 微调模型、实验结果 |
| 阶段4 | Day 11-17 | 小规模预训练 | 训练曲线、模型权重 |
| 阶段5 | Day 18+ | 深入分析 | 优化方案、总结报告 |

---

## 三、阶段1: 环境搭建与代码学习

### 3.1 环境配置

```bash
# 创建虚拟环境
conda create -n llada python=3.10
conda activate llada

# 安装依赖
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.38.2
pip install accelerate
pip install datasets
pip install gradio

# 克隆项目
cd /data/home/yizhou
git clone https://github.com/ML-GSAI/LLaDA.git
cd LLaDA
```

### 3.2 代码学习任务

| 任务 | 文件 | 学习目标 |
|------|------|----------|
| 核心生成逻辑 | `generate.py` | 理解去噪采样流程 |
| 似然估计 | `get_log_likelihood.py` | 理解蒙特卡洛估计 |
| 评估框架 | `eval_llada.py` | 理解评估流程 |
| 训练指南 | `GUIDELINES.md` | 理解训练细节 |
| 论文 | `paper/` | 理解理论基础 |

### 3.3 学习检查点

- [ ] 能解释 `forward_process` 的作用
- [ ] 能解释 `generate` 函数的去噪循环
- [ ] 能解释 CFG 的实现
- [ ] 能解释损失函数的计算

---

## 四、阶段2: 推理与评估实验

### 4.1 模型下载

```bash
# 使用 huggingface-cli 下载
pip install huggingface_hub

# 下载 LLaDA-8B-Instruct (用于推理)
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./models/LLaDA-8B-Instruct

# 下载 LLaDA-8B-Base (用于评估)
huggingface-cli download GSAI-ML/LLaDA-8B-Base --local-dir ./models/LLaDA-8B-Base
```

### 4.2 推理实验

**实验1: 基础推理**
```python
# 运行 chat.py 进行交互式对话
python chat.py

# 观察：
# 1. 生成质量
# 2. 生成速度
# 3. 多轮对话能力
```

**实验2: 批量推理**
```python
# 修改 generate.py 支持批量推理
# 测试不同 batch_size 下的性能
```

**实验3: 参数调优**
```python
# 测试不同参数组合
params = {
    'steps': [64, 128, 256],
    'gen_length': [64, 128, 256],
    'block_length': [32, 64, 128],
    'temperature': [0.0, 0.5, 1.0],
    'cfg_scale': [0.0, 1.0, 2.0],
    'remasking': ['low_confidence', 'random']
}
```

### 4.3 评估实验

**实验4: Base 模型评估**
```bash
# 使用 lm-eval 评估
bash eval_llada_lm_eval.sh

# 评估指标：
# - MMLU, ARC-C, Hellaswag (ppl tasks)
# - BBH, GSM8K, Math (gen tasks)
```

**实验5: Instruct 模型评估**
```bash
# 使用 OpenCompass 评估
bash eval_llada_opencompass.sh
```

**实验6: Reversal Curse 实验**
```bash
# 正向预测
python eval_reverse.py --type ftb --eos_inf

# 反向预测
python eval_reverse.py --type btf --eos_inf

# 对比结果，理解双向注意力的优势
```

### 4.4 实验记录

| 实验 | 参数设置 | 结果 | 分析 |
|------|----------|------|------|
| 基础推理 | 默认 | - | - |
| steps 调优 | 64/128/256 | - | - |
| block_length 调优 | 32/64/128 | - | - |
| Reversal Curse | ftb/btf | - | - |

---

## 五、阶段3: SFT 微调实验

### 5.1 方案选择

**方案A: LoRA 微调 (推荐)**
- 优点：显存占用小，单卡可训练
- 缺点：效果可能不如全参数微调

**方案B: ZeRO-2 分布式训练**
- 优点：全参数微调
- 缺点：需要配置分布式训练

### 5.2 方案A: LoRA 微调

**准备代码：**
```python
# 基于 GUIDELINES.md 的 SFT 代码，添加 LoRA
from peft import LoraConfig, get_peft_model

# 配置 LoRA
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"  # 虽然是扩散模型，但用这个配置
)

# 应用 LoRA
model = get_peft_model(model, lora_config)
```

**数据准备：**
```python
# 使用开源 SFT 数据集
from datasets import load_dataset

# 选项1: Alpaca 数据集
dataset = load_dataset("tatsu-lab/alpaca")

# 选项2: ShareGPT 数据集
dataset = load_dataset("anon8231489123/ShareGPT_Vicuna_unfiltered")

# 数据预处理
def preprocess_function(examples):
    # 按照 GUIDELINES.md 格式处理
    # <BOS><start_id>user<end_id>\n问题<eot_id><start_id>assistant<end_id>\n回答<EOS>
    pass
```

**训练脚本：**
```python
# sft_lora.py
import torch
from transformers import AutoModel, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

# 加载模型
model = AutoModel.from_pretrained('./models/LLaDA-8B-Base', 
                                   trust_remote_code=True, 
                                   torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained('./models/LLaDA-8B-Base', 
                                           trust_remote_code=True)

# 配置 LoRA
lora_config = LoraConfig(...)
model = get_peft_model(model, lora_config)

# 训练参数
training_args = TrainingArguments(
    output_dir="./sft_output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    bf16=True,
    logging_steps=10,
    save_steps=100,
)

# 开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)
trainer.train()
```

### 5.3 方案B: ZeRO-2 分布式训练

```bash
# 使用 accelerate 配置分布式
accelerate config

# 运行分布式训练
accelerate launch sft_distributed.py
```

### 5.4 SFT 实验计划

| 实验 | 数据集 | 方法 | 目标 |
|------|--------|------|------|
| SFT-1 | Alpaca (52K) | LoRA | 验证流程 |
| SFT-2 | ShareGPT (90K) | LoRA | 提升对话能力 |
| SFT-3 | 自定义数据 | LoRA | 特定任务微调 |
| SFT-4 | Alpaca | ZeRO-2 | 全参数微调对比 |

### 5.5 评估微调效果

```python
# 微调前后对比评估
# 1. 生成质量对比
# 2. 任务特定指标对比
# 3. 人工评估
```

---

## 六、阶段4: 小规模预训练实验

### 6.1 方案设计

由于 8B 模型预训练需要 >200GB 显存，我们采用以下策略：

**策略1: 训练小模型 (1B)**
- 使用 1B 参数的 Transformer
- 验证训练流程和代码正确性
- 观察训练曲线和损失下降

**策略2: 使用 SMDM 框架**
- SMDM 已经开源训练框架
- 架构与 LLaDA 相似
- 可以直接使用

### 6.2 模型配置 (1B)

```python
# 模型配置
config = {
    'hidden_size': 2048,
    'num_hidden_layers': 24,
    'num_attention_heads': 16,
    'intermediate_size': 5504,
    'vocab_size': 126464,
    'max_position_embeddings': 4096,
}
```

### 6.3 数据准备

```python
# 使用开源预训练数据集
from datasets import load_dataset

# 选项1: RedPajama (小规模采样)
dataset = load_dataset("togethercomputer/RedPajama-Data-1T", split="train[:1%]")

# 选项2: C4 数据集
dataset = load_dataset("c4", "en", split="train[:1%]")

# 数据预处理
def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, max_length=4096)
```

### 6.4 训练代码

```python
# pretrain_small.py
import torch
from transformers import AutoConfig, AutoModel, TrainingArguments, Trainer

# 创建小模型
config = AutoConfig.from_pretrained('./models/LLaDA-8B-Base')
config.hidden_size = 2048
config.num_hidden_layers = 24
config.num_attention_heads = 16
config.intermediate_size = 5504

model = AutoModel.from_config(config)

# 训练参数
training_args = TrainingArguments(
    output_dir="./pretrain_output",
    num_train_epochs=1,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    learning_rate=4e-4,
    bf16=True,
    logging_steps=10,
    save_steps=1000,
    max_steps=10000,
)

# 自定义损失函数（掩码扩散）
class MaskedDiffusionTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        input_ids = inputs['input_ids']
        
        # 前向过程（加噪）
        noisy_batch, masked_indices, p_mask = forward_process(input_ids)
        
        # 模型预测
        logits = model(input_ids=noisy_batch).logits
        
        # 计算损失
        token_loss = F.cross_entropy(
            logits[masked_indices], 
            input_ids[masked_indices], 
            reduction='none'
        ) / p_mask[masked_indices]
        loss = token_loss.sum() / (input_ids.shape[0] * input_ids.shape[1])
        
        return loss

# 开始训练
trainer = MaskedDiffusionTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
)
trainer.train()
```

### 6.5 预训练实验计划

| 实验 | 模型大小 | 数据量 | 目标 |
|------|----------|--------|------|
| PT-1 | 1B | 1B tokens | 验证流程 |
| PT-2 | 1B | 10B tokens | 观察 scaling |
| PT-3 | 1B | 100B tokens | 长期训练 |

### 6.6 监控指标

```python
# 训练监控
metrics = {
    'loss': '训练损失',
    'learning_rate': '学习率',
    'grad_norm': '梯度范数',
    'gpu_memory': 'GPU 显存使用',
    'throughput': '训练吞吐量 (tokens/s)',
}
```

---

## 七、阶段5: 深入分析与优化

### 7.1 代码分析任务

| 任务 | 目标 | 产出 |
|------|------|------|
| 损失函数分析 | 理解重要性采样 | 分析报告 |
| 采样策略分析 | 理解低置信度重掩码 | 对比实验 |
| CFG 分析 | 理解无分类器引导 | 消融实验 |
| 架构分析 | 理解双向注意力 | 架构图 |

### 7.2 优化实验

**实验1: 采样效率优化**
```python
# 测试不同采样策略
strategies = ['low_confidence', 'random', 'top_k', 'nucleus']

# 对比生成质量和速度
```

**实验2: 模型量化**
```python
# 测试 int8 量化
from transformers import BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModel.from_pretrained(
    './models/LLaDA-8B-Instruct',
    quantization_config=quantization_config
)
```

**实验3: 推理优化**
```python
# 测试不同优化技术
optimizations = [
    'torch.compile',
    'flash_attention',
    'batch_inference',
    'kv_cache_adaptation',
]
```

### 7.3 对比实验

| 对比项 | 方法A | 方法B | 指标 |
|--------|-------|-------|------|
| 掩码策略 | 低置信度 | 随机 | 生成质量 |
| CFG | 有 | 无 | 条件一致性 |
| 分块大小 | 32 | 128 | 生成速度 |
| 采样步数 | 64 | 256 | 生成质量 |

---

## 八、学习产出

### 8.1 代码笔记

每学习一个模块，记录：
1. 功能说明
2. 关键代码
3. 设计思想
4. 与论文对应关系

### 8.2 实验报告

每个实验记录：
1. 实验目的
2. 实验设置
3. 实验结果
4. 分析结论

### 8.3 优化建议

基于实验结果，提出：
1. 推理优化建议
2. 训练优化建议
3. 架构改进建议

---

## 九、风险与应对

| 风险 | 影响 | 应对措施 |
|------|------|----------|
| 显存不足 | 无法训练 8B | 使用 LoRA/ZeRO，或训练小模型 |
| 数据下载慢 | 延误进度 | 使用小规模数据采样 |
| 训练不稳定 | NaN 崩溃 | 降低学习率，增加梯度裁剪 |
| 评估耗时 | 延误进度 | 使用小规模评估集 |

---

## 十、检查点与验收标准

### 阶段1 验收
- [ ] 环境配置成功
- [ ] 能运行推理代码
- [ ] 理解核心代码逻辑

### 阶段2 验收
- [ ] 完成推理实验
- [ ] 完成评估实验
- [ ] 理解评估指标

### 阶段3 验收
- [ ] 完成 SFT 微调
- [ ] 微调效果有提升
- [ ] 理解 SFT 流程

### 阶段4 验收
- [ ] 完成小规模预训练
- [ ] 训练曲线正常
- [ ] 理解预训练流程

### 阶段5 验收
- [ ] 完成深入分析
- [ ] 提出优化建议
- [ ] 形成完整总结

---

## 附录：关键命令

```bash
# 环境激活
conda activate llada

# 下载模型
huggingface-cli download GSAI-ML/LLaDA-8B-Instruct --local-dir ./models/LLaDA-8B-Instruct

# 运行推理
python chat.py

# 运行评估
bash eval_llada_lm_eval.sh

# 运行 SFT
accelerate launch sft_lora.py

# 运行预训练
accelerate launch pretrain_small.py

# 监控 GPU
watch -n 1 nvidia-smi
```

---

*最后更新：2026-06-28*

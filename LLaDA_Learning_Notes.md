# LLaDA 项目学习笔记

> 基于 8卡4090 复现 LLaDA 项目过程中的学习记录，持续更新

---

## 目录

- [第一阶段：代码理解](#第一阶段代码理解)
- [第二阶段：推理与评估](#第二阶段推理与评估)
- [第三阶段：SFT 微调](#第三阶段sft-微调)
- [第四阶段：预训练实验](#第四阶段预训练实验)
- [第五阶段：深入分析](#第五阶段深入分析)
- [踩坑记录](#踩坑记录)
- [关键知识点](#关键知识点)

---

## 第一阶段：代码理解

### 1.1 核心代码结构

**文件功能映射：**

```
LLaDA/
├── generate.py          # 核心生成逻辑
├── get_log_likelihood.py # 似然估计
├── eval_llada.py        # lm-eval 集成
├── chat.py              # 多轮对话
├── app.py               # Gradio Demo
├── GUIDELINES.md        # 训练指南
└── EVAL.md              # 评估指南
```

### 1.2 generate.py 代码解析

**关键函数理解：**

```python
def add_gumbel_noise(logits, temperature):
    """
    Gumbel Max 采样方法
    
    学到的点：
    1. 为什么要用 float64？→ 低精度会降低生成质量
    2. Gumbel 分布的作用？→ 从离散分布中采样
    3. temperature 的影响？→ 控制采样的随机性
    """
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)  # 关键：使用 float64
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (- torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise
```

**学到的点：**
- Gumbel Max 是一种从离散分布中采样的方法
- 使用 float64 是为了数值稳定性
- temperature=0 时退化为 argmax（贪心采样）

```python
def get_num_transfer_tokens(mask_index, steps):
    """
    计算每步需要转移的 token 数量
    
    学到的点：
    1. 为什么要均匀分配？→ 线性噪声调度下最优
    2. remainder 处理？→ 前 remainder 步多转移 1 个
    3. 为什么用整数除法？→ 保证每步转移数量一致
    """
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    
    num_transfer_tokens = torch.zeros(...) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    
    return num_transfer_tokens
```

**学到的点：**
- 线性噪声调度下，每步转移的 token 数量应该一致
- remainder 处理确保所有 mask 都被处理

### 1.3 generate 函数核心逻辑

```python
@torch.no_grad()
def generate(model, prompt, steps=128, gen_length=128, block_length=128, ...):
    """
    核心生成流程
    
    学到的点：
    1. 分块生成的作用？→ 半自回归，缓解固定长度限制
    2. 低置信度重掩码？→ 先生成模型"有把握"的 token
    3. CFG 的实现？→ 两次前向传播，放大条件差异
    4. 为什么用 prompt_index？→ 标记哪些是 prompt，不被掩码
    """
    # 初始化：prompt + 全掩码
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id)
    x[:, :prompt.shape[1]] = prompt
    
    # 分块处理
    for num_block in range(num_blocks):
        for i in range(steps_per_block):
            # 1. 模型预测
            if cfg_scale > 0.:
                # CFG: 两次前向传播
                un_x = x.clone()
                un_x[prompt_index] = mask_id
                x_ = torch.cat([x, un_x], dim=0)
                logits = model(x_).logits
                logits, un_logits = torch.chunk(logits, 2, dim=0)
                logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
            else:
                logits = model(x).logits
            
            # 2. 添加噪声
            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            
            # 3. 计算置信度
            if remasking == 'low_confidence':
                p = F.softmax(logits, dim=-1)
                x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1))
            
            # 4. 选择最高置信度的 token
            _, select_index = torch.topk(confidence, k=num_transfer_tokens)
            x[select_index] = x0[select_index]
```

**关键理解：**

1. **分块生成 (Block Diffusion)**：
   - 将生成区域分为多个块
   - 块内并行，块间半自回归
   - 缓解固定上下文长度问题

2. **低置信度重掩码**：
   - 每步只转移置信度最高的 K 个 token
   - 保留低置信度位置继续优化
   - 来自 MaskGIT 的经典策略

3. **无分类器引导 (CFG)**：
   - 两次前向传播：有条件 + 无条件
   - 放大条件生成与无条件生成的差异
   - cfg_scale 控制引导强度

### 1.4 get_log_likelihood.py 解析

```python
def forward_process(batch, prompt_index, mask_id):
    """
    前向加噪过程
    
    学到的点：
    1. 为什么用 linspace？→ 均匀采样不同掩码比例
    2. 为什么要 shuffle？→ 随机化掩码位置
    3. prompt 不加噪？→ 保持条件信息
    """
    b, l = batch.shape
    target_len = (l - prompt_index.sum()).item()
    
    # 均匀采样掩码数量
    k = torch.randint(1, target_len + 1, ())
    x = torch.round(torch.linspace(float(k), k + (b - 1) * (target_len / b), steps=b))
    x = ((x - 1) % target_len) + 1
    
    # 创建掩码（前 x 个位置）
    indices = torch.arange(target_len).repeat(b, 1)
    is_mask = indices < x.unsqueeze(1)
    
    # 随机打乱掩码位置
    for i in range(b):
        is_mask[i] = is_mask[i][torch.randperm(target_len)]
    
    # prompt 不加噪
    is_mask = torch.cat((torch.zeros(b, prompt_index.sum()), is_mask), dim=1)
    
    return noisy_batch, (x / target_len)
```

**关键理解：**

1. **蒙特卡洛估计**：
   - 通过多次采样估计负对数似然
   - 每次采样不同的掩码比例和位置
   - 取平均作为最终估计

2. **重要性采样**：
   - 损失除以 p_mask 补偿采样偏差
   - 确保损失是负对数似然的无偏估计

---

## 第二阶段：推理与评估

### 2.1 模型加载

**学到的点：**

```python
# 正确的加载方式
tokenizer = AutoTokenizer.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', 
                                           trust_remote_code=True)
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', 
                                   trust_remote_code=True, 
                                   torch_dtype=torch.bfloat16)
```

**注意事项：**
1. 必须使用 `trust_remote_code=True`（模型有自定义代码）
2. 使用 `torch_dtype=torch.bfloat16` 节省显存
3. LLaDA 使用 `AutoModel` 而不是 `AutoModelForCausalLM`

### 2.2 推理参数调优

**实验记录：**

| 参数 | 默认值 | 调优范围 | 影响 |
|------|--------|----------|------|
| steps | 128 | 64-256 | 越大质量越好，速度越慢 |
| gen_length | 128 | 64-512 | 生成长度 |
| block_length | 128 | 32-128 | 分块大小，影响生成模式 |
| temperature | 0.0 | 0.0-1.0 | 越大越随机 |
| cfg_scale | 0.0 | 0.0-2.0 | 越大越符合 prompt |
| remasking | low_confidence | low_confidence/random | 重掩码策略 |

**关键发现：**

1. **steps 和 gen_length 的关系**：
   - 最佳性能：steps ≈ gen_length
   - 减少 steps 会降低质量
   - 可以用 block_length 分块处理

2. **temperature 的影响**：
   - temperature=0：贪心采样，确定性输出
   - temperature>0：随机采样，多样性更高
   - 推荐：0.0 用于评估，0.7 用于生成

3. **cfg_scale 的影响**：
   - cfg_scale=0：无引导
   - cfg_scale>0：增强条件一致性
   - 推荐：1.0-2.0 用于指令遵循

### 2.3 评估流程

**学到的点：**

1. **两种评估范式**：
   - PPL Tasks：条件似然估计（MMLU, ARC-C 等）
   - Gen Tasks：条件生成（BBH, GSM8K 等）

2. **评估参数设置**：
   - 不同任务需要不同的 gen_length 和 block_length
   - 有些任务需要 logits_eos_inf 或 confidence_eos_eot_inf

3. **Reversal Curse 实验**：
   - 正向预测（ftb）：给上句，预测下句
   - 反向预测（btf）：给下句，预测上句
   - LLaDA 双向注意力天然支持反向推理

---

## 第三阶段：SFT 微调

### 3.1 数据格式

**学到的点：**

```
正确格式：
<BOS><start_id>user<end_id>\n问题<eot_id><start_id>assistant<end_id>\n回答<EOS><EOS>...

关键点：
1. prompt 和 answer 用 special tokens 分隔
2. answer 后面用 EOS 填充到统一长度
3. prompt 部分在训练时不加噪
```

### 3.2 LoRA 微调

**配置要点：**

```python
lora_config = LoraConfig(
    r=16,                    # LoRA 秩，越大表达能力越强
    lora_alpha=32,           # 缩放因子
    target_modules=[         # 应用 LoRA 的模块
        "q_proj", "v_proj", "k_proj", "o_proj"
    ],
    lora_dropout=0.05,       # Dropout
    bias="none",             # 不训练 bias
)
```

**学到的点：**

1. **target_modules 选择**：
   - 通常对 attention 层应用 LoRA
   - 也可以对 FFN 层应用
   - 需要根据模型架构调整

2. **r 和 alpha 的关系**：
   - alpha/r 是缩放比例
   - 通常 alpha = 2 * r
   - r 越大，参数越多，效果可能越好

3. **学习率设置**：
   - LoRA 通常用更小的学习率
   - 推荐：1e-4 到 5e-5

### 3.3 训练监控

**关键指标：**

```python
# 训练过程中监控
metrics = {
    'loss': '训练损失，应该持续下降',
    'grad_norm': '梯度范数，应该稳定',
    'learning_rate': '学习率，按 schedule 变化',
    'gpu_memory': 'GPU 显存使用，应该稳定',
}
```

---

## 第四阶段：预训练实验

### 4.1 小模型训练

**模型配置 (1B)：**

```python
config = {
    'hidden_size': 2048,
    'num_hidden_layers': 24,
    'num_attention_heads': 16,
    'intermediate_size': 5504,
    'vocab_size': 126464,
    'max_position_embeddings': 4096,
}
```

**学到的点：**

1. **显存估算**：
   - 模型参数：1B * 2 bytes (bf16) = 2GB
   - 优化器状态：约 8GB (Adam)
   - 梯度：约 2GB
   - 激活值：取决于 batch_size 和序列长度
   - 总计：约 15-20GB

2. **batch_size 选择**：
   - 受限于显存
   - 使用 gradient accumulation 等效增大 batch_size
   - 推荐：per_device_batch_size=4, gradient_accumulation_steps=8

3. **学习率调度**：
   - 预热 (warmup)：线性增加到最大学习率
   - 衰减 (decay)：余弦衰减或线性衰减
   - 推荐：warmup_ratio=0.01, lr_scheduler_type="cosine"

### 4.2 训练稳定性

**学到的点：**

1. **NaN 崩溃**：
   - 原因：梯度爆炸、学习率过大、数据异常
   - 解决：降低学习率、增加梯度裁剪、从 checkpoint 恢复

2. **梯度裁剪**：
   - max_grad_norm=1.0 是常用设置
   - 可以防止梯度爆炸

3. **混合精度训练**：
   - bf16 比 fp16 更稳定
   - 动态损失缩放 (dynamic loss scaling)

---

## 第五阶段：深入分析

### 5.1 损失函数分析

**学到的点：**

```python
# LLaDA 的损失函数
token_loss = F.cross_entropy(logits[masked_indices], 
                             input_ids[masked_indices], 
                             reduction='none') / p_mask[masked_indices]
loss = token_loss.sum() / (input_ids.shape[0] * input_ids.shape[1])
```

**关键理解：**

1. **为什么除以 p_mask？**
   - 补偿重要性采样的偏差
   - 确保损失是负对数似然的无偏估计
   - 数学上：E[loss/p_mask] = -log p(x)

2. **为什么用 sum 而不是 mean？**
   - 因为 masked_indices 的数量不同
   - 除以 batch_size * seq_len 归一化

### 5.2 采样策略分析

**低置信度重掩码 vs 随机重掩码：**

| 策略 | 优点 | 缺点 |
|------|------|------|
| 低置信度 | 先生成"有把握"的 token | 计算开销稍大 |
| 随机 | 简单 | 可能生成低质量 token |

**实验对比：**
- 低置信度通常质量更高
- 随机策略速度更快
- 推荐：评估用低置信度，快速测试用随机

### 5.3 CFG 分析

**学到的点：**

```python
# CFG 公式
logits = un_logits + (cfg_scale + 1) * (logits - un_logits)

# 等价于
logits = (cfg_scale + 1) * logits - cfg_scale * un_logits
```

**关键理解：**

1. **为什么是 (cfg_scale + 1)？**
   - 标准 CFG 公式
   - cfg_scale=0 时退化为原始 logits
   - cfg_scale 越大，条件生成的权重越高

2. **CFG 的效果**：
   - 增强条件一致性
   - 提高生成质量
   - 可能降低多样性

---

## 踩坑记录

### 坑1: 模型加载失败

**问题**：
```python
model = AutoModelForCausalLM.from_pretrained('GSAI-ML/LLaDA-8B-Instruct')
# 报错：不支持的模型类型
```

**解决**：
```python
# LLaDA 使用 AutoModel，不是 AutoModelForCausalLM
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', 
                                   trust_remote_code=True)
```

**教训**：
- LLaDA 是扩散模型，不是因果语言模型
- 必须使用 `trust_remote_code=True`

### 坑2: 显存不足

**问题**：
```python
# 8B 模型加载后显存不足
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct')
# OOM
```

**解决**：
```python
# 使用 bf16 节省显存
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', 
                                   torch_dtype=torch.bfloat16)

# 或者使用量化
from transformers import BitsAndBytesConfig
quantization_config = BitsAndBytesConfig(load_in_8bit=True)
model = AutoModel.from_pretrained('GSAI-ML/LLaDA-8B-Instruct', 
                                   quantization_config=quantization_config)
```

**教训**：
- 8B 模型需要约 16GB 显存 (bf16)
- 4090 单卡 24GB 可以加载，但 batch_size 有限
- 使用量化可以进一步减少显存

### 坑3: 评估结果不一致

**问题**：
```python
# 评估结果比论文低很多
```

**排查**：
1. 检查模型权重是否正确
2. 检查 tokenizer 版本
3. 检查评估参数设置
4. 检查数据预处理

**解决**：
- 使用论文推荐的参数设置
- 确保 tokenizer 版本一致
- 检查 special tokens

**教训**：
- 评估细节很重要
- 需要严格按照论文设置

### 坑4: 训练 NaN

**问题**：
```python
# 训练过程中 loss 变成 NaN
```

**排查**：
1. 检查学习率是否过大
2. 检查梯度是否爆炸
3. 检查数据是否有异常

**解决**：
```python
# 降低学习率
learning_rate = 1e-4  # 从 4e-4 降到 1e-4

# 增加梯度裁剪
max_grad_norm = 1.0

# 从最近的 checkpoint 恢复
```

**教训**：
- 训练稳定性很重要
- 需要监控 loss 和梯度
- 保存 checkpoint 便于恢复

### 坑5: padding_side 错误

**问题**：
```python
# 默认 padding_side='right'
# 但 LLaDA 推荐 left-padding
```

**解决**：
```python
tokenizer.padding_side = 'left'
```

**教训**：
- padding_side 影响生成结果
- LLaDA 推荐 left-padding

---

## 关键知识点

### 知识点1: 掩码扩散 vs 自回归

| 特性 | 掩码扩散 | 自回归 |
|------|----------|--------|
| 注意力 | 双向 | 因果（单向） |
| 生成方式 | 并行去噪 | 逐 token |
| KV-Cache | 不支持 | 支持 |
| 采样效率 | 低（多步） | 高（单步） |
| 反转推理 | 支持 | 不支持 |
| 数据效率 | 高 | 低 |

### 知识点2: 损失函数设计

**LLaDA 的损失函数：**
$$\mathcal{L}(\theta) = -\mathbb{E}_{t, x_0, x_t} \left[ \frac{1}{t} \sum_{i=1}^{L} \mathbf{1}[x_t^i = \text{M}] \log p_\theta(x_0^i | x_t) \right]$$

**关键点：**
1. 是负对数似然的上界
2. 使用重要性采样（除以 p_mask）
3. 随机掩码比例（0,1）均匀采样
4. 与 BERT 的固定掩码比例不同

### 知识点3: 采样策略

**低置信度重掩码：**
1. 每步预测所有掩码位置
2. 计算每个位置的置信度
3. 只转移置信度最高的 K 个 token
4. 保留低置信度位置继续优化

**分块生成：**
1. 将生成区域分为多个块
2. 块内并行处理
3. 块间半自回归
4. 缓解固定上下文长度限制

### 知识点4: 无分类器引导 (CFG)

**实现方式：**
1. 两次前向传播：有条件 + 无条件
2. 无条件：掩码 prompt
3. 放大差异：logits = un_logits + (s+1) * (logits - un_logits)

**效果：**
- 增强条件一致性
- 提高生成质量
- cfg_scale 越大，引导越强

### 知识点5: 评估方法

**PPL Tasks：**
- 蒙特卡洛估计负对数似然
- 128 次采样取平均
- 用于选择题任务

**Gen Tasks：**
- 直接生成答案
- 使用 generate 函数
- 用于开放式生成任务

---

## 待学习内容

- [ ] SMDM 框架的使用
- [ ] vLLM 推理引擎集成
- [ ] VRPO 偏好对齐方法
- [ ] MoE 架构的实现
- [ ] 扩展到更大规模训练

---

## 参考资源

1. **论文**：
   - LLaDA: https://arxiv.org/abs/2502.09992
   - iLLaDA: https://arxiv.org/abs/2606.25331
   - RADD: https://arxiv.org/abs/2406.03736
   - SMDM: https://arxiv.org/abs/2410.18514

2. **代码**：
   - LLaDA: https://github.com/ML-GSAI/LLaDA
   - SMDM: https://github.com/ML-GSAI/SMDM

3. **模型**：
   - LLaDA-8B-Base: https://huggingface.co/GSAI-ML/LLaDA-8B-Base
   - LLaDA-8B-Instruct: https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct

---

*最后更新：2026-06-28*

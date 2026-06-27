# LLaDA 面试准备指南：大型语言扩散模型深度解析

> 本文档基于 LLaDA 项目代码、论文及文档整理，面向 LLM 算法实习面试，聚焦扩散语言模型的核心原理、实现细节与面试考察点。

---

## 一、项目概述与核心创新

### 1.1 LLaDA 是什么？

LLaDA（Large Language Diffusion with mAsking）是一个 **8B 参数的掩码扩散语言模型**，完全从零训练，性能媲美 LLaMA3 8B。

**核心创新点：**
- 使用 **双向注意力** 的 Transformer Encoder 替代传统因果注意力的 Transformer Decoder
- 采用 **掩码扩散模型** 进行概率建模，而非自回归 next-token prediction
- 训练目标是 **负对数似然的上界**，使其成为真正的生成模型
- 支持上下文学习、指令遵循等核心 LLM 能力

### 1.2 与传统自回归模型的本质区别

| 特性 | 自回归模型 (GPT) | LLaDA (扩散模型) |
|------|------------------|------------------|
| 注意力机制 | 因果注意力 (单向) | 双向注意力 |
| 生成方式 | 逐 token 生成 | 并行去噪生成 |
| 概率分解 | $p(x) = \prod p(x_t|x_{<t})$ | 掩码扩散过程 |
| KV-Cache | 支持 | 不支持（当前） |
| 采样效率 | 高 | 较低（需多步去噪） |

---

## 二、核心原理深度解析

### 2.1 掩码扩散模型原理

**前向过程（加噪）：**
```python
def forward_process(input_ids, eps=1e-3):
    b, l = input_ids.shape
    t = torch.rand(b, device=input_ids.device)  # 随机采样掩码比例
    p_mask = (1 - eps) * t + eps  # 线性噪声调度
    p_mask = p_mask[:, None].repeat(1, l)
    
    masked_indices = torch.rand((b, l), device=input_ids.device) < p_mask
    noisy_batch = torch.where(masked_indices, 126336, input_ids)  # 126336 是 [MASK] token
    return noisy_batch, masked_indices, p_mask
```

**训练目标（损失函数）：**
```python
logits = model(input_ids=noisy_batch).logits
token_loss = F.cross_entropy(logits[masked_indices], input_ids[masked_indices], reduction='none') / p_mask[masked_indices]
loss = token_loss.sum() / (input_ids.shape[0] * input_ids.shape[1])
```

**关键数学原理：**
- 损失函数 $\mathcal{L}(\theta) = -\mathbb{E}_{t, x_0, x_t} \left[ \frac{1}{t} \sum_{i=1}^{L} \mathbf{1}[x_t^i = \text{M}] \log p_\theta(x_0^i | x_t) \right]$
- 这是负对数似然的上界，使 LLaDA 成为真正的生成模型
- 与 BERT 的区别：BERT 使用固定掩码比例，LLaDA 使用随机比例 (0,1)

### 2.2 为什么不需要时间步输入？

根据 RADD 论文的理论证明：**掩码扩散模型不需要时间 t 作为 Transformer 的输入**。这为 LLaDA 直接使用标准 Transformer 架构提供了理论依据。

### 2.3 与 BERT 的本质区别

| 特性 | BERT | LLaDA |
|------|------|-------|
| 掩码比例 | 固定 (通常 15%) | 随机 (0,1) 均匀采样 |
| 训练目标 | 填空任务 | 负对数似然上界 |
| 生成能力 | 无 | 有（真正的生成模型） |
| 上下文学习 | 不支持 | 支持 |
| 可扩展性 | 受限 | Fisher 一致性保证 |

---

## 三、模型架构详解

### 3.1 LLaDA 8B 架构

```
Transformer Encoder (与 Decoder 参数相同，但无因果掩码)
├── 层数: 32
├── 模型维度: 4096
├── 注意力头数: 32
├── FFN 维度: 12,288
├── 词汇表大小: 126,464
├── 最大序列长度: 4096
└── 特殊 Token: [MASK] = 126336
```

### 3.2 iLLaDA 8B 改进架构

```
Transformer Encoder (改进版)
├── 层数: 32
├── 模型维度: 4096
├── 注意力头数: 32
├── Key/Value 头数: 8 (GQA)  ← 新增
├── FFN 维度: 14,336  ← 增大
├── 词汇表大小: 155,136  ← 增大
├── 最大序列长度: 8192  ← 增大
├── Embedding 与 LM-head: 绑定  ← 新增
└── 总参数: 7.62B (非嵌入参数: 6.98B)
```

**关键改进：**
1. **GQA (Grouped-Query Attention)**: 减少 KV-Cache 内存占用
2. **绑定嵌入**: 输入嵌入与 LM-head 共享参数
3. **更长上下文**: 支持 8192 tokens
4. **更大词汇表**: 155,136 tokens

---

## 四、训练流程详解

### 4.1 预训练

**数据处理：**
- 序列长度: 4096 (LLaDA) / 8192 (iLLaDA)
- 1% 数据随机采样长度 (1, 4096)，增强泛化
- 使用 FlashAttention 变长注意力核处理不同长度序列

**学习率调度：**
- 线性预热到 4e-4
- 当损失停止下降时切换到余弦衰减
- 最小学习率: 5e-6

**训练稳定性：**
- 在 2.3T tokens 训练中仅遇到一次 NaN 崩溃 (1.2T tokens)
- 解决方案：恢复检查点，降低学习率到 1e-4

### 4.2 监督微调 (SFT)

**数据格式：**
```
<BOS><start_id>user<end_id>\n问题<eot_id><start_id>assistant<end_id>\n回答<EOS><EOS>...
```

**关键区别：**
- SFT 不对 prompt 部分加噪
- 只对 response 部分计算损失
- 使用 EOS token 填充到统一长度

**iLLaDA 的 SFT 改进：**
- 使用与预训练相同的随机掩码策略
- 对整个序列（包括 prompt）都可能被掩码
- 训练 12 个 epoch，持续提升
- 学习率: 预热到 5e-6，最后 10% 线性衰减到 5e-7

---

## 五、推理与采样策略

### 5.1 核心采样算法

```python
def generate(model, prompt, steps=128, gen_length=128, block_length=128, 
             temperature=0., cfg_scale=0., remasking='low_confidence'):
    # 初始化：prompt + 全掩码的生成区域
    x = torch.full((1, prompt.shape[1] + gen_length), mask_id)
    x[:, :prompt.shape[1]] = prompt
    
    # 分块处理（半自回归）
    for num_block in range(num_blocks):
        for i in range(steps_per_block):
            # 1. 模型预测
            logits = model(x).logits
            
            # 2. 添加 Gumbel 噪声（温度采样）
            logits_with_noise = add_gumbel_noise(logits, temperature)
            x0 = torch.argmax(logits_with_noise, dim=-1)
            
            # 3. 计算置信度
            p = F.softmax(logits, dim=-1)
            x0_p = torch.gather(p, dim=-1, index=x0.unsqueeze(-1))
            
            # 4. 选择最高置信度的 token 进行转移
            _, select_index = torch.topk(confidence, k=num_transfer_tokens)
            x[select_index] = x0[select_index]
    
    return x
```

### 5.2 关键推理技术

**1. 低置信度重掩码 (Low-Confidence Remasking)**
- 每步只转移置信度最高的 K 个 token
- 保留低置信度位置继续掩码
- 来自 MaskGIT 的经典策略

**2. 分块生成 (Block Diffusion)**
- 将生成区域分为多个块
- 块内并行，块间半自回归
- 缓解固定上下文长度问题

**3. 无分类器引导 (CFG)**
```python
if cfg_scale > 0.:
    un_x = x.clone()
    un_x[prompt_index] = mask_id  # 掩码 prompt
    x_ = torch.cat([x, un_x], dim=0)
    logits = model(x_).logits
    logits, un_logits = torch.chunk(logits, 2, dim=0)
    logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
```

**4. 置信度评分（多选题评估）**
```python
# 确定性置信度评分（用于多选题）
i_k = argmax_{i in M_{k-1}} p_theta(y^i | p, y_{k-1})
S_conf(y|p) = sum_{k=1}^L log p_theta(y^{i_k} | p, y_{k-1})
```

### 5.3 采样效率问题

**当前瓶颈：**
1. 固定上下文长度
2. 无法使用 KV-Cache
3. 最佳性能需要 steps = response_length

**优化方向：**
- Block Diffusion 缓解固定长度
- 一致性蒸馏减少采样步数
- Fast-dLLM、dllm-cache 等缓存方法

---

## 六、评估方法详解

### 6.1 两种评估范式

**1. 条件似然估计 (PPL Tasks)**
- 用于：MMLU, ARC-C, Hellaswag, TruthfulQA, WinoGrande, PIQA, CMMLU, C-Eval
- 方法：蒙特卡洛估计负对数似然
- 公式：$\text{LL} = -\frac{1}{N} \sum_{i=1}^{N} \frac{\text{CE}(x_t^i)}{p_{\text{mask}}^i}$

**2. 条件生成 (Gen Tasks)**
- 用于：BBH, GSM8K, Math, HumanEval, MBPP
- 方法：直接生成答案

### 6.2 多选题评估细节

**iLLaDA 的置信度评分改进：**
- 从全掩码开始，逐步揭示 ground-truth token
- 每步选择模型最高置信度的 token
- 累加对数置信度作为评分
- 比传统似然估计提升 1-2 个百分点

### 6.3 评估参数设置

| 任务 | gen_length | block_length | 特殊设置 |
|------|------------|--------------|----------|
| BBH (Base) | 1024 | 1024 | - |
| GSM8K (Base) | 1024 | 1024 | - |
| HumanEval (Base) | 512 | 512 | - |
| MMLU (Instruct) | 3 | 3 | - |
| GSM8K (Instruct) | 256 | 8 | block_diffusion |
| Math (Instruct) | 512 | 64 | block_diffusion |

---

## 七、面试考察点与深度问题

### 7.1 基础概念类

**Q1: LLaDA 与 BERT 的本质区别是什么？**
- 考察点：理解掩码比例随机性的重要性
- 深挖点：为什么固定比例 vs 随机比例会导致生成能力差异
- 答案要点：随机比例使训练目标成为负对数似然上界，BERT 只是填空任务

**Q2: 为什么 LLaDA 不需要时间步输入？**
- 考察点：理解 RADD 的理论贡献
- 深挖点：掩码扩散与连续扩散的区别
- 答案要点：掩码扩散的噪声是离散的，不需要显式时间编码

**Q3: LLaDA 如何实现上下文学习？**
- 考察点：理解双向注意力的优势
- 深挖点：与自回归模型的 ICL 机制对比
- 答案要点：双向注意力可以看到完整 context，自然支持 few-shot

### 7.2 实现细节类

**Q4: 解释 forward_process 中的损失计算**
```python
token_loss = F.cross_entropy(logits[masked_indices], input_ids[masked_indices], reduction='none') / p_mask[masked_indices]
```
- 考察点：理解重要性采样和无偏估计
- 深挖点：为什么除以 p_mask？
- 答案要点：补偿采样偏差，确保损失是负对数似然的无偏估计

**Q5: 低置信度重掩码策略的直觉是什么？**
- 考察点：理解 MaskGIT 的核心思想
- 深挖点：与随机重掩码的对比
- 答案要点：先生成模型"有把握"的 token，保留不确定位置继续优化

**Q6: 分块生成 (Block Diffusion) 解决什么问题？**
- 考察点：理解固定上下文长度的限制
- 深挖点：与纯自回归的权衡
- 答案要点：缓解固定长度限制，引入局部自回归结构

### 7.3 训练优化类

**Q7: SFT 为什么不对 prompt 加噪？**
- 考察点：理解指令微调的本质
- 深挖点：如果对 prompt 加噪会怎样？
- 答案要点：prompt 是条件，需要保持"干净"以学习条件生成

**Q8: iLLaDA 为什么 SFT 训练 12 个 epoch 还能提升？**
- 考察点：理解扩散模型的数据效率
- 深挖点：与自回归模型的对比
- 答案要点：扩散模型在数据受限场景下更能充分利用数据

**Q9: 如何处理训练中的 NaN 崩溃？**
- 考察点：训练稳定性经验
- 深挖点：学习率、梯度裁剪、检查点恢复
- 答案要点：降低学习率，从最近检查点恢复

### 7.4 推理优化类

**Q10: LLaDA 的采样效率瓶颈在哪里？**
- 考察点：理解非自回归生成的挑战
- 深挖点：与自回归模型的效率对比
- 答案要点：固定上下文、无 KV-Cache、steps ≈ length

**Q11: 如何优化 LLaDA 的推理速度？**
- 考察点：了解当前研究方向
- 深挖点：Block Diffusion、一致性蒸馏、缓存方法
- 答案要点：多管齐下，参考图像扩散模型的发展路径

**Q12: 解释 Gumbel Noise 的作用**
```python
gumbel_noise = (- torch.log(noise)) ** temperature
return logits.exp() / gumbel_noise
```
- 考察点：理解离散分布采样
- 深挖点：为什么用 float64？
- 答案要点：Gumbel-Max 方法，低精度会降低生成质量

### 7.5 对比分析类

**Q13: LLaDA vs 自回归模型的优劣势？**
- 优势：
  - 双向注意力，更好的上下文理解
  - 天然支持反转推理、双向推理
  - 数据效率更高（数据受限场景）
  - 可控生成（约束解码）
- 劣势：
  - 采样效率低
  - 无法使用 KV-Cache
  - 需要多步去噪

**Q14: 扩散语言模型的 Scaling Law 有什么特点？**
- 考察点：了解 SMDM 的贡献
- 深挖点：与自回归模型的 scaling 对比
- 答案要点：相同模型规模和数据下，可达到相当性能

### 7.6 代码实现类

**Q15: 解释 get_num_transfer_tokens 的逻辑**
```python
def get_num_transfer_tokens(mask_index, steps):
    mask_num = mask_index.sum(dim=1, keepdim=True)
    base = mask_num // steps
    remainder = mask_num % steps
    num_transfer_tokens = torch.zeros(...) + base
    for i in range(mask_num.size(0)):
        num_transfer_tokens[i, :remainder[i]] += 1
    return num_transfer_tokens
```
- 考察点：理解均匀离散化
- 深挖点：为什么每步转移数量要一致？
- 答案要点：线性噪声调度下，均匀转移是最优策略

**Q16: CFG 的实现细节**
```python
logits = un_logits + (cfg_scale + 1) * (logits - un_logits)
```
- 考察点：理解 classifier-free guidance
- 深挖点：为什么是 (cfg_scale + 1) 而不是 cfg_scale？
- 答案要点：标准 CFG 公式，放大条件生成与无条件生成的差异

---

## 八、项目代码结构与关键文件

### 8.1 核心文件说明

| 文件 | 功能 | 关键函数 |
|------|------|----------|
| `generate.py` | 生成函数 | `generate()`, `add_gumbel_noise()`, `get_num_transfer_tokens()` |
| `get_log_likelihood.py` | 似然估计 | `get_log_likelihood()`, `forward_process()` |
| `eval_llada.py` | lm-eval 集成 | `LLaDAEvalHarness` 类 |
| `chat.py` | 多轮对话 | 简单的交互式对话实现 |
| `app.py` | Gradio Demo | 可视化去噪过程 |
| `GUIDELINES.md` | 训练指南 | 预训练和 SFT 代码示例 |
| `EVAL.md` | 评估指南 | 各任务参数设置 |

### 8.2 关键常量

```python
MASK_ID = 126336  # LLaDA 的 [MASK] token ID
EOS_ID = 126081   # LLaDA 的 EOS token ID
EOT_ID = 126348   # LLaDA 的 EOT token ID
```

---

## 九、扩展阅读与相关工作

### 9.1 核心论文

1. **LLaDA**: Large Language Diffusion Models (arXiv:2502.09992)
2. **iLLaDA**: Improved Large Language Diffusion Models (arXiv:2606.25331)
3. **RADD**: 理论基础 - 证明掩码扩散目标是负对数似然上界
4. **SMDM**: 首个掩码扩散模型的 Scaling Law
5. **MD4 / MDLM**: 类似的理论工作

### 9.2 相关技术

1. **MaskGIT**: 图像生成中的掩码预测模型
2. **LLaDA-V**: 扩散视觉语言模型
3. **LLaDA 1.5**: 引入 VRPO 减少梯度方差
4. **Dream**: 从 Qwen2.5 微调的扩散语言模型
5. **Block Diffusion**: 缓解固定上下文长度
6. **一致性蒸馏**: 加速采样

### 9.3 后训练方法

1. **VRPO**: LLaDA 1.5 使用的偏好对齐方法
2. **diffu-GRPO**: 扩散模型的 GRPO
3. **MDPO**: 扩散模型的 DPO
4. **ESPO**: 原则性偏好优化

---

## 十、面试实战建议

### 10.1 回答框架

1. **先说本质**：一句话概括核心思想
2. **对比传统方法**：与自回归模型的区别
3. **技术细节**：具体实现和数学原理
4. **优劣势分析**：客观评价
5. **应用场景**：什么时候用扩散模型更合适

### 10.2 常见追问准备

- "为什么不直接用自回归模型？" → 双向推理优势、数据效率、可控生成
- "采样效率怎么解决？" → Block Diffusion、一致性蒸馏、缓存方法
- "能 scale up 吗？" → SMDM 的 scaling law、iLLaDA 的 12T tokens 训练
- "实际应用价值？" → 反转推理、长文本规划、多模态、数据受限场景

### 10.3 代码复现要点

1. 理解 `forward_process` 的掩码采样逻辑
2. 掌握 `generate` 函数的去噪循环
3. 理解 CFG 的实现方式
4. 熟悉评估框架的集成方式

---

## 十一、总结

LLaDA 代表了扩散语言模型的重要探索，证明了非自回归模型也能获得强大的语言能力。核心贡献：

1. **理论突破**：证明掩码扩散目标是负对数似然上界
2. **实践验证**：8B 规模媲美 LLaMA3 8B
3. **技术创新**：双向注意力、随机掩码、无分类器引导
4. **开源贡献**：完整的训练和评估代码

对于面试，重点掌握：
- 掩码扩散 vs 自回归的本质区别
- 训练目标的数学原理
- 推理采样的关键策略
- 优劣势的客观分析
- 代码实现的核心细节

---

*最后更新：2026-06-28*

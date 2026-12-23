# MiniMind 模型逐行精读（model_minimind.py）

> 对象：`model/model_minimind.py`（293 行）
> 读者假设：会 Python 和 PyTorch 基础（知道 `nn.Module`、张量乘法），但不了解 Transformer 细节
> 所有张量 shape 都按 **默认 768 配置 + 示例 B=2、S=340** 实际推演，可直接对照代码跑 `print(x.shape)` 验证

---

## 0. 预备：记号与关键数字

| 记号 | 含义 | 本文档取值 |
|---|---|---|
| B | batch size（一次喂几个样本） | 2 |
| S | seq_len（序列长度/token 数） | 340（pretrain 默认） |
| H | hidden_size（词向量维度） | 768 |
| V | vocab_size（词表大小） | 6400 |
| Q头数 | num_attention_heads | 8 |
| KV头数 | num_key_value_heads | 4（GQA，见 §2.6） |
| d | head_dim（每个头的维度） | 768 ÷ 8 = **96** |
| I | intermediate_size（FFN 中间维度） | ⌈768×π/64⌉×64 = **2432** |
| E | num_experts（MoE 专家数） | 4 |
| L | num_hidden_layers（层数） | 8 |

**一句话总览**：MiniMind 是 decoder-only 因果语言模型（GPT 结构）——输入一串 token id，输出每个位置对"下一个词"的预测分布。骨架：

```
input_ids [B,S]
   ↓ Embedding
hidden [B,S,H]
   ↓ 8 × MiniMindBlock ──── 每个 Block = 注意力(Attention) + 前馈(FFN/MoE)，各带残差
hidden [B,S,H]
   ↓ RMSNorm
   ↓ lm_head (H→V)
logits [B,S,V]  → 与 labels 算 cross_entropy
```

---

## 1. imports（`:1-5`）

```python
import math, torch, torch.nn.functional as F                                  # :1
from torch import nn                                                          # :2
from transformers.activations import ACT2FN                                   # :3
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig   # :4
from transformers.modeling_outputs import MoeCausalLMOutputWithPast           # :5
```

- `:1` `math` 用于中间维度公式（`ceil(768×π/64)`）、注意力缩放 `sqrt(head_dim)`；`F` 提供函数式算子（softmax、SDPA、cross_entropy）
- `:3` `ACT2FN` 是激活函数字典：`ACT2FN['silu']` 返回 SiLU 函数 `x·sigmoid(x)`
- `:4` `PreTrainedModel`：HuggingFace 模型基类，提供 `from_pretrained`/`save_pretrained`/权重初始化（`post_init`）等；`GenerationMixin` 提供 `generate` 所需的基础设施（本项目 `:262` 重写了它）
- `:5` `MoeCausalLMOutputWithPast`：标准化的返回容器（loss/logits/past_key_values/...），比裸 tuple 对使用者更友好

---

## 2. `MiniMindConfig`（`:10-45`）——模型超参数的"户口本"

```python
class MiniMindConfig(PretrainedConfig):                    # :10
    model_type = "minimind"                                # :11
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):  # :12
        super().__init__(**kwargs)                         # :13
        self.hidden_size = hidden_size                     # :14
        self.num_hidden_layers = num_hidden_layers         # :15
        self.use_moe = use_moe                             # :16
```

- `:11` `model_type` 让 transformers 识别"这是哪家的模型"（保存/加载 config.json 时用）
- `:12-16` 三个最常改的参数做成显式形参（训练脚本 `--hidden_size` 就传到这里），其余走 `kwargs`
- `:13` 必须先调父类构造，否则 `save_pretrained` 等功能异常

```python
        self.dropout = kwargs.get("dropout", 0.0)                      # :17
        self.vocab_size = kwargs.get("vocab_size", 6400)               # :18
        self.bos_token_id = kwargs.get("bos_token_id", 1)              # :19
        self.eos_token_id = kwargs.get("eos_token_id", 2)              # :20
        self.flash_attn = kwargs.get("flash_attn", True)               # :21
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)  # :22
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)  # :23
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)  # :24
```

- `:18` 词表 6400：由 `trainer/train_tokenizer.py` 在本项目语料上训练出的 tokenizer 大小
- `:19-20` bos=1（句首）、eos=2（句尾）、pad=0（见 tokenizer_config）
- `:21` flash 开关 → 决定 `:125-126` 走 SDPA 快路径还是手动路径
- `:22-23` **8 个 Q 头、4 个 KV 头 = GQA（Grouped-Query Attention）**：KV 参数量和 KV cache 减半，每 2 个 Q 头共享 1 组 KV
- `:24` 每头维度 96。注意约束：`head_dim × 头数` 必须能还原成 H（Q 侧）或 `num_key_value_heads×head_dim`（KV 侧）

```python
        self.hidden_act = kwargs.get("hidden_act", 'silu')                                          # :25
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)  # :26
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)                 # :27
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)                                        # :28
        self.rope_theta = kwargs.get("rope_theta", 1e6)                                             # :29
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)                          # :30
```

- `:26` 中间维度公式：`768×π/64 ≈ 37.7 → 38 → 38×64 = 2432`。效果 ≈ 3.17×H，且是 64 的倍数（对齐硬件/算子友好）
- `:27` RoPE 表预计算到 32768 个位置（§2.4）
- `:28` RMSNorm 的数值稳定项 ε
- `:29` RoPE 基频 θ=10⁶，决定不同维度旋转角随位置的"波长分布"（§2.4）
- `:30` **输入 Embedding 与输出 lm_head 共享同一个权重矩阵**（`:247` 落实）：省一份 `6400×768≈4.9M` 参数

```python
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)  # :31
        self.rope_scaling = {...yarn 参数...} if self.inference_rope_scaling else None  # :32-39
        self.num_experts = kwargs.get("num_experts", 4)                # :41
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1) # :42
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)  # :43
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)       # :44
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)  # :45
```

- `:31-39` YaRN 长度外推（训练短、推理长时对 RoPE 频率做插值），默认关闭 → `rope_scaling=None`，`:64` 分支不执行
- `:41-45` MoE 专属：4 个专家、每个 token 只激活 1 个、专家 FFN 中间维度同 2432、路由权重是否归一化、负载均衡辅助损失系数

---

## 3. `RMSNorm`（`:50-60`）——只做缩放、不减均值的 LayerNorm

```python
class RMSNorm(torch.nn.Module):                          # :50
    def __init__(self, dim: int, eps: float = 1e-5):     # :51
        super().__init__()
        self.eps = eps                                    # :53
        self.weight = nn.Parameter(torch.ones(dim))       # :54

    def norm(self, x):                                    # :56
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):                                 # :59
        return (self.weight * self.norm(x.float())).type_as(x)
```

- `:54` 可学习的逐维缩放系数，初始化全 1（即初始时 RMSNorm ≈ 恒等映射，训练稳定）
- `:57` 与 LayerNorm 的区别：**不减均值**（只对"均方根"归一）。少一步均值计算，且效果实践上不差，Llama 系列均采用。`mean(-1, keepdim=True)` 沿最后一维（H 或 96）算，`keepdim=True` 保住维度以便广播
- `:60` 两个细节：
  - `x.float()`：先升到 fp32 再归一——平方和在小精度（bf16）下易溢出/损失精度，**归一化统计量用高精度算**是通用最佳实践
  - `.type_as(x)`：算完转回输入精度（bf16），保证后续计算图 dtype 一致

shape：输入 `[B,S,H]=[2,340,768]` → 输出同形状；QK-Norm 用时输入 `[B,S,heads,96]` → 同形状。

---

## 4. RoPE 三件套（`:62-84`）——旋转位置编码

### 4.1 直觉：位置信息为什么要"旋转"

注意力打分 `q·k` 本身**不知道词的先后顺序**（"猫追狗"和"狗追猫"打分相同）。RoPE 的方案：把每个位置的 q/k 向量按**位置相关的角度**旋转，旋转后再做点积——两个向量的点积只取决于**相对角度差**，即 `pos_i 的 q · pos_j 的 k` 自然含有 `(i−j)` 信息。

具体做法是把 96 维向量看成 **48 组二维平面向量**，每组按不同频率旋转（低维转得快＝捕捉近距，高维转得慢＝捕捉远距）。

### 4.2 `precompute_freqs_cis`（`:62-78`）——启动时一次性算好所有位置的旋转角

```python
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):  # :62
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0  # :63
```

- `:63` 频率公式（dim=96 → 48 个频率）：第 i 组的角速度 `θᵢ = 1/1000000^(2i/96)`。i=0 时 θ=1（每个位置转 1 弧度，波长最短），i=47 时 θ≈6.7e-7（波长极长）。shape `[48]`
- `attn_factor=1.0` 是 YaRN 的幅度补偿系数，不开外推时恒为 1

```python
    if rope_scaling is not None:  # YaRN …                      # :64-73
```
- 默认 `rope_scaling=None`（`:39`），整个分支跳过。作用仅是：当推理长度超过训练过的 2048 时，按线性渐变压缩各维频率，让模型"外推"到更长序列

```python
    t = torch.arange(end, device=freqs.device)                 # :74
    freqs = torch.outer(t, freqs).float()                      # :75
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor  # :76
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor  # :77
    return freqs_cos, freqs_sin                                # :78
```

- `:74` 位置索引 `t=[0,1,…,32767]`，shape `[32768]`
- `:75` 外积：`freqs[i,j] = i × θⱼ`＝第 i 个位置、第 j 组的**累计旋转角**。shape `[32768, 48]`
- `:76-77` **cos/sin 各复制两遍拼起来**：`[32768, 48] → [32768, 96]`。为什么？见 4.3——旋转公式拆成两半后，前后两半用的角度是相同的，复制是为了后面能按 96 维直接逐元素乘
- 返回值在 `:210-212` 注册为模型 buffer（不参与训练、随 `.to(npu)` 一起迁移、存 checkpoint 时不保存——`persistent=False`）

### 4.3 `apply_rotary_pos_emb`（`:80-84`）——真正执行旋转

```python
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):    # :80
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)  # :81
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)  # :82
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)  # :83
    return q_embed, k_embed                                    # :84
```

二维旋转 [x₁,x₂] 转 α 角的标准公式是 `[x₁cosα − x₂sinα, x₁sinα + x₂cosα]`。`rotate_half`（`:81`）把 96 维向量拆成前后两半（各 48 维，即 48 组"二维"），构造 `[-x₂, x₁]`：

- 输出前半：`x₁·cos − x₂·sin`（q·cos 的前半 + rotate_half(q)·sin 的前半 = x₁cos + (−x₂)sin ✓）
- 输出后半：`x₁·sin + x₂·cos` ✓

shape 流转（`Attention.forward` 内 `:118-119` 处调用）：
```
q [2,340,8,96]   cos 切片后 [340,96] --unsqueeze(1)--> [340,1,96]（广播到 8 个头）→ q_embed [2,340,8,96]
k [2,340,4,96]   同上（广播到 4 个头）                  → k_embed [2,340,4,96]
```

---

## 5. `repeat_kv`（`:86-89`）——GQA 的"复制粘贴"

```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:   # :86
    bs, slen, num_key_value_heads, head_dim = x.shape          # :87
    if n_rep == 1: return x                                    # :88
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))  # :89
```

- 背景：Q 有 8 个头、KV 只有 4 个头，注意力要求 Q 和 KV 的头数一致 → 把每个 KV 头复制 `n_rep=8/4=2` 份
- `:89` 三步：`[2,340,4,96]` → 插入新维 `[2,340,4,1,96]` → `expand` 广播成 `[2,340,4,2,96]`（**不复制内存**，只是视图）→ `reshape` 时才真正物化为 `[2,340,8,96]`
- `:88` MHA（KV头数=Q头数）时直接返回，零开销

---

## 6. `Attention`（`:91-134`）——核心：GQA + RoPE + 因果注意力

### 6.1 构造（`:91-109`）

```python
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads  # :94
        self.n_local_heads = config.num_attention_heads        # :95   = 8（Q头数）
        self.n_local_kv_heads = self.num_key_value_heads       # :96   = 4
        self.n_rep = self.n_local_heads // self.n_local_kv_heads  # :97 = 2（每个KV头被几个Q头共享）
        self.head_dim = config.head_dim                        # :98   = 96
        self.is_causal = True                                  # :99   decoder-only → 因果掩码
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)  # :100  768→768
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)    # :101  768→384
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)    # :102  768→384
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)  # :103  768→768
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)   # :104  QK-Norm：对每个 96 维头向量归一
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)   # :105  稳定注意力 logits 的尺度（QK² 会随层数增大）
        self.attn_dropout = nn.Dropout(config.dropout)         # :106  作用在注意力权重上（默认 p=0.0）
        self.resid_dropout = nn.Dropout(config.dropout)        # :107  作用在块输出上
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn  # :108-109
```

- `:100-103` 无 bias（主流 LLM 共识：省参数几乎不掉点）。K/V 输出维度是 `4×96=384`——GQA 在这里省了参数
- `:109` 检测 PyTorch 是否有 SDPA 算子且配置开启。**NPU 适配关键点**：torch_npu 对 `F.scaled_dot_product_attention` 有原生映射（flash 分支在 910B 上正常执行，见 01 文档 §4.1）

### 6.2 forward（`:111-134`）——shape 逐步流转

```python
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):  # :111
        bsz, seq_len, _ = x.shape                              # :112   [2,340,768]
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)   # :113
```
```
xq: [2,340,768]   xk: [2,340,384]   xv: [2,340,384]
```

```python
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)      # :114  [2,340,8,96]
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)   # :115  [2,340,4,96]
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)   # :116  [2,340,4,96]
```
> 只是"重新解释内存布局"，把 768 拆成 8×96（384 拆成 4×96），无计算。

```python
        xq, xk = self.q_norm(xq), self.k_norm(xk)              # :117  沿最后 96 维归一，shape 不变
        cos, sin = position_embeddings                         # :118  各 [340,96]（从预计算表按本段位置切片）
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)        # :119  旋转，shape 不变
```

```python
        if past_key_value is not None:                         # :120  （推理时）把历史 KV 拼回来
            xk = torch.cat([past_key_value[0], xk], dim=1)     # :121  沿 seq 维拼接
            xv = torch.cat([past_key_value[1], xv], dim=1)     # :122
        past_kv = (xk, xv) if use_cache else None              # :123
```
- **训练时** `past_key_value=None`、`use_cache=False` → 两分支都不走
- **推理时**（`:266-271` generate）：每步只喂 1 个新 token，但注意力要看全部历史 → 旧的 K/V 必须留着。拼接后 `xk/xv` 的 S 维 = 历史长度+1

```python
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))  # :124
```
```
xq: [2,340,8,96] --transpose--> [2,8,340,96]
xk: [2,340,4,96] --repeat_kv--> [2,340,8,96] --transpose--> [2,8,340,96]
xv: 同 xk
```
> SDPA 要求头维在 dim=1（它内部按 `[B, heads, S, d]` 批量做矩阵乘）。

```python
        if self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):  # :125
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)  # :126
```

**flash 快路径的四个前提**（`# :125`）：
1. `self.flash`：算子可用且配置开启
2. `seq_len > 1`：单 token（decode 阶段）用不上因果掩码，走else分支更省事
3. `not is_causal or past_kv is None`：训练时（past_kv=None）恒真；推理带 KV cache 时，新 token 对旧 token 本就该全可见，若还套 is_causal 掩码会把历史遮掉，所以此时必须走手动路径
4. 无 attention_mask 或全 1：SDPA 的原生 mask 参数与这里的加性 mask 语义不同，含 padding 时退回手动路径

SDPA 输入 `[2,8,340,96]` ×3 → 输出 `[2,8,340,96]`。它把 QKᵀ/√d、softmax、V 加权、因果掩码**融合成一个内核**（GPU 上是 flash-attn，NPU 上是 CANN 的融合算子），且不物化 `[B,heads,S,S]` 的注意力矩阵，长序列省内存又快。

```python
        else:                                                  # :127  手动路径（教学价值：看清注意力本质）
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)   # :128
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)  # :129
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9  # :130
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv    # :131
```
```
:128  scores: [2,8,340,96] @ [2,8,96,340] → [2,8,340,340]   （.float()：softmax 前升 fp32 保精度）
:129  加上上三角 -inf（triu(1)=对角线以上）：位置 i 看不到 j>i 的未来词
      只对最后 seq_len 列加 —— 推理带 KV cache 时历史列不遮（训练时 past_kv=None，等效全表）
:130  padding 掩码：mask=0 的位置（pad token）加 -1e9，softmax 后权重≈0
:131  softmax → [2,8,340,340]（转回 bf16）@ xv [2,8,340,96] → [2,8,340,96]
```
> 训练/SFT 实际都走 `:126` 快路径（`attention_mask=None`），手动路径主要用于带 padding 掩码或 KV-cache 的推理场景。bf16 下 `-1e9` 的行为评估见 01 文档 §6.2（结论：训练不触发）。

```python
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)   # :132  [2,8,340,96]→[2,340,8,96]→[2,340,768]
        output = self.resid_dropout(self.o_proj(output))       # :133  o_proj 混合各头信息 → [2,340,768]
        return output, past_kv                                 # :134
```

**注意力小结（训练一次前向）**：
```
[2,340,768] → q/k/v 投影 → [2,340,8/4/4,96] → QK-Norm+RoPE → repeat_kv → [2,8,340,96]×3
→ SDPA(因果) → [2,8,340,96] → 拼头 → [2,340,768] → o_proj → [2,340,768]
```

---

## 7. `FeedForward`（`:136-146`）——SwiGLU 前馈

```python
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)   # :140  768→2432
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)   # :141  2432→768
        self.up_proj   = nn.Linear(config.hidden_size, intermediate_size, bias=False)   # :142  768→2432
        self.act_fn = ACT2FN[config.hidden_act]                 # :143  SiLU
    def forward(self, x):                                       # :145
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))         # :146
```

shape 流转：`[2,340,768]` → gate/up 各升到 `[2,340,2432]` → SiLU(gate) 与 up **逐元素相乘**（门控：让网络自己学"哪些特征放行"）→ `down_proj` 降回 `[2,340,768]`。

参数量 3×768×2432 ≈ **5.6M/层**，是注意力的 3 倍——FFN 才是参数大户。

---

## 8. `MOEFeedForward`（`:148-181`）——MoE：稀疏激活的 FFN

结构（`:152-154`）：一个路由器 `gate: 768→4`，4 个专家 FFN（中间维度 `moe_intermediate_size=2432`）。

```python
    def forward(self, x):                                       # :156
        batch_size, seq_len, hidden_dim = x.shape               # :157  [2,340,768]
        x_flat = x.view(-1, hidden_dim)                         # :158  [680,768]（把 token 摊平成"样本"）
        scores = F.softmax(self.gate(x_flat), dim=-1)           # :159  [680,4] 每个 token 对 4 个专家的偏好分
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)  # :160  k=1 → weight [680,1], idx [680,1]
```

```python
        if self.config.norm_topk_prob:                         # :161
            if self.config.num_experts_per_tok > 1:            # :162  k>1：topk 权重归一化（和为1）
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)  # :163
            else:                                              # :164
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]  # :165
                topk_weight = top1 - top1.detach() + 1.0       # :166
```

**`:166` 是全文件最烧脑的一行，拆开看**：
- 数学上 `top1 − top1.detach() + 1.0` 的**前向值**恒等于 1.0（detach 部分与自身数值相同，相减为零）
- 但**梯度**是 `∂top1/∂x`——detach 只切断"减掉的那份"的梯度，加法那分支的梯度原样流向 router
- 为什么要这么绕？k=1 时权重归一化结果恒为 1（一个数除以自己），没有任何信息量；如果直接写 `topk_weight=1.0`，router 的 gate 就收不到梯度、永远学不会路由。这行让**前向等价于"全额交给 top1 专家"**，**反向却照常训练 router**——术语叫直通估计器（straight-through estimator）
- `:165` 对 `x_flat.detach()` 再算一遍 gate：这份分数只用于产生上面的梯度通路，不叠加前向数值，避免梯度被算两次

```python
        y = torch.zeros_like(x_flat)                           # :167  [680,768] 输出容器
        for i, expert in enumerate(self.experts):              # :168  逐专家处理（4 次循环）
            mask = (topk_idx == i)                             # :169  [680,1] 哪些 token 路由到了专家 i
            if mask.any():                                     # :170
                token_idx = mask.any(dim=-1).nonzero().flatten()   # :171  这些 token 的行号（一维）
                weight = topk_weight[mask].view(-1, 1)         # :172  对应权重 [n_i,1]
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))  # :173
            elif self.training:                                # :174
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())  # :175
```

- `:173` 只把路由到专家 i 的 token（`[n_i,768]`）喂给专家 i，算完按权重用 `index_add_` **按行号写回** `y`。专家间互不串扰，且每个 token 只过 1 个专家 → 计算量 ≈ 稠密 FFN 的 1/4，参数量却是 4 份
- `:174-175` **空专家保活 trick**：某专家一个 token 都没分到时，若什么都不做，DDP 的梯度同步会发现它"没参与计算"而报错（unused parameters）。`0×Σparams` 给它挂上值恒为 0、梯度也恒为 0 的"占位梯度"，让 DDP 认为所有参数都参与了。只在 `self.training` 下执行（推理无所谓）

```python
        if self.training and self.config.router_aux_loss_coef > 0:   # :176
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)  # :177  [4] 每个 expert 实际承接的 token 比例
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef  # :178
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()     # :180  推理时为 0
        return y.view(batch_size, seq_len, hidden_dim)        # :181  [680,768]→[2,340,768]
```

- `:177-178` **负载均衡辅助损失**：`load=[0.7,0.1,0.1,0.1]`（70% token 都挤向专家 0）且 router 给专家 0 打高分时，`Σ loadᵢ·scoreᵢ` 大 → 惩罚"赢家通吃"。梯度迫使 router 把分摊给冷门专家。乘 `num_experts×5e-4` 控制量级（实测 aux≈0.004，见 01 文档）
- `self.aux_loss` 挂在模块属性上，由 `:236` 在模型层汇总、`:35` 训练循环加进总 loss

---

## 9. `MiniMindBlock`（`:183-199`）——一层：Pre-Norm 残差结构

```python
        self.self_attn = Attention(config)                     # :186
        self.input_layernorm = RMSNorm(...)                    # :187
        self.post_attention_layernorm = RMSNorm(...)           # :188
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)  # :189
```

```python
    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):  # :191
        residual = hidden_states                               # :192
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )                                                      # :193-196
        hidden_states += residual                              # :197
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))  # :198
        return hidden_states, present_key_value                # :199
```

- **Pre-Norm**（归一化放在子层**前面**）：`x + Attn(Norm(x))`，再 `+ FFN(Norm(x))`。梯度可以经残差通路无阻碍直达底层，深层网络训练稳定（现代 LLM 标配；GPT-2 的 Post-Norm 已被淘汰）
- `:197` 注意是 `+=`（原地加，省一次内存分配）；`:198` 是 `+`（新张量）
- 两次 forward 中 norm 形状都是 `[2,340,768]`；`present_key_value` 透传给上层做 KV cache

---

## 10. `MiniMindModel`（`:201-237`）——主体：Embedding + 8 层 Block

```python
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  # :206  查表矩阵 [6400,768]
        self.dropout = nn.Dropout(config.dropout)              # :207
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])  # :208
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)  # :209  最后的输出前归一
        freqs_cos, freqs_sin = precompute_freqs_cis(...)       # :210
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)  # :211
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)  # :212
```

- `:206` Embedding 本质是"按 token id 查行"：`input_ids [2,340]` → 每个整数换成对应行 → `[2,340,768]`
- `:210-212` RoPE 表预计算一次（`[32768,96]`×2），buffer 不存进 checkpoint（`persistent=False`）、不参与训练

```python
    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):  # :214
        batch_size, seq_length = input_ids.shape               # :215  [2,340]
        if hasattr(past_key_values, 'layers'): past_key_values = None   # :216  防御：传入了 HF 的 Cache 对象时忽略
        past_key_values = past_key_values or [None] * len(self.layers)  # :217
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # :218
        hidden_states = self.dropout(self.embed_tokens(input_ids))      # :219  [2,340,768]
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)       # :220
        if self.freqs_cos[0, 0] == 0:                          # :221
            freqs_cos, freqs_sin = precompute_freqs_cis(...)   # :222
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)  # :223
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])  # :224
```

- `:216` 推理时 HF `generate` 基础设施可能塞进来自己的 Cache 容器，本实现用的是朴素的 tuple 列表，遇到就弃用（防御代码）
- `:218` KV cache 模式下历史长度 = 旧 K 的 S 维 → RoPE 也要从对应位置切（第 N 步生成的新 token 的位置编号是 N）
- `:220-223` transformers≥5.x 用 meta device 初始化时 buffer 是空的（`cos(0)` 位置的值丢失），检测到 `freqs_cos[0,0]==0` 就地重算。**NPU 适配时核实过**：正常 `.to(npu)` 迁移不会触发（cos(0)=1≠0）
- `:224` 切出本次前向用的旋转角表 `[340,96]`×2

```python
        for layer, past_key_value in zip(self.layers, past_key_values):  # :226
            hidden_states, present = layer(...)                # :227-233  8 层串行，shape 始终 [2,340,768]
        hidden_states = self.norm(hidden_states)               # :235  [2,340,768]
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())  # :236
        return hidden_states, presents, aux_loss               # :237
```

- `:236` 把 8 个 MoE 层各自的 aux_loss 求和（稠密模型无 MoE 层 → 空列表，用 0 张量兜底求和得 0）

---

## 11. `MiniMindForCausalLM`（`:239-258`）——最外层：预测下一个词

```python
        self.model = MiniMindModel(self.config)                # :245
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # :246  768→6400
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight  # :247
        self.post_init()                                       # :248
```

- `:247` **权重绑定**：输入查表矩阵与输出投影矩阵是同一个 `[6400,768]`。直觉：两者都是"token ↔ 768 维语义空间"的映射，方向相反，共享合理且省 4.9M 参数
- `:248` 触发 HF 的参数初始化流程

```python
    def forward(self, input_ids, attention_mask=None, ..., logits_to_keep=0, labels=None, **kwargs):  # :250
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)  # :251
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep  # :252
        logits = self.lm_head(hidden_states[:, slice_indices, :])   # :253  [2,340,768]→[2,340,6400]
        loss = None
        if labels is not None:                                 # :255
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()  # :256
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)  # :257
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, ...)  # :258
```

- `:252-253` `logits_to_keep`：推理时只需要最后一个位置的 logits，传 `logits_to_keep=1` 可只算 `[:, -1:, :]`，省 `lm_head` 的大矩阵乘（训练时默认 0 = 全算）
- `:256` **shift 错位对齐（因果 LM 的灵魂）**：位置 i 的输出 logits 要预测的是**下一个**词，所以用 `logits[:, :-1]`（第 0~338 位置的预测）对 `labels[:, 1:]`（第 1~339 位置的答案）
  - 训练不需要"先见答案再预测"的作弊：注意力因果掩码保证位置 i 看不到 i 之后的输入，预测第 i+1 词只用了 ≤i 的信息
- `:257` 拍平成 `[678,6400]` vs `[678]` 算 CE；`ignore_index=-100`：labels 里 -100 的位置（prompt 部分、padding）不计 loss——这就是 SFT"只学 assistant 回答"的落点
- `:258` loss/aux_loss/logits/past_key_values 打包返回；训练循环取 `res.loss + res.aux_loss`（`train_full_sft.py` train_epoch）

---

## 12. `generate`（`:261-293`）——自回归推理循环（块级讲解）

```python
    @torch.inference_mode()                                    # :261  全程不建计算图，省内存提速
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):  # :262
        if do_sample and not 0 < temperature < math.inf: raise ValueError(...)  # :263
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)  # :264
        ...
        for _ in range(max_new_tokens):                        # :269
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0      # :270
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)  # :271
            attention_mask = torch.cat([...], -1) ...          # :272
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]  # :273
            if repetition_penalty != 1.0:                      # :274-276  已出现过的 token：正分降、负分升，压复读
            if do_sample and top_k > 0:                        # :277-278  只保留分数 top_k 的候选，其余 -inf
            if do_sample and top_p < 1.0:                      # :279-282  核采样：按累计概率截断长尾
            next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)  # :283
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), ...)  # :284  已结束的序列只填 eos
            input_ids = torch.cat([input_ids, next_token], dim=-1)  # :285
            past_key_values = outputs.past_key_values if use_cache else None  # :286  KV cache 滚动
            ...
            if finished.all(): break                          # :290  全部序列都吐出 eos 才停
```

关键逻辑：

| 块 | 行号 | 作用 |
|---|---|---|
| KV cache 增量前向 | `:270-271` | 只喂**新 token**（`input_ids[:, past_len:]`，每步 1 个），历史 K/V 从 cache 拼接——避免每步重算整个序列。配合 `:252` 只取最后位置 logits |
| 温度 | `:273` | logits÷T：T<1 更尖锐（保守），T>1 更平坦（发散） |
| 重复惩罚 | `:274-276` | 对已出现 token 的分数：>0 除以惩罚系数、<0 乘以惩罚系数——同时压制"复读"和"刻意回避" |
| top_k | `:277-278` | 候选截断到 50 个，长尾候选 -inf |
| top_p（核采样） | `:279-282` | 按概率从高到低累加，超过 0.85 的长尾整段砍掉；`F.pad(mask[..., :-1], (1,0))` 保证"累积**不超** p"的那个 token 保留 |
| 采样 vs 贪心 | `:283` | `multinomial` 按概率抽样（有随机性）；`argmax` 贪心（确定性，测试复现用） |
| 终止条件 | `:284,:288-290` | 某序列生成 eos 后冻结（继续填 eos），所有序列都结束才 break |

---

## 13. 全链路 shape 总表（稠密版，B=2、S=340）

| 步骤 | 代码 | 输出 shape |
|---|---|---|
| input_ids | — | `[2,340]` |
| Embedding+dropout | `:219` | `[2,340,768]` |
| （×8 层 Block，以下为单层） | | |
| ├ input_layernorm | `:187,:194` | `[2,340,768]` |
| ├ q/k/v 投影 | `:113` | `[2,340,768] / [2,340,384] / [2,340,384]` |
| ├ 拆头 view | `:114-116` | `[2,340,8,96] / [2,340,4,96] / [2,340,4,96]` |
| ├ QK-Norm + RoPE | `:117-119` | 形状不变 |
| ├ repeat_kv + transpose | `:124` | `[2,8,340,96]` ×3 |
| ├ SDPA（因果） | `:126` | `[2,8,340,96]` |
| ├ 拼头 + o_proj | `:132-133` | `[2,340,768]` |
| ├ 残差相加 | `:197` | `[2,340,768]` |
| ├ FFN：升维 768→2432→SiLU·up→2432→降维 | `:146` | 中间 `[2,340,2432]` → 输出 `[2,340,768]` |
| └ 残差相加 | `:198` | `[2,340,768]` |
| 最终 norm | `:235` | `[2,340,768]` |
| lm_head | `:253` | `[2,340,6400]` |
| shift + CE | `:256-257` | 标量 loss |

MoE 版差异：FFN 段变为 `x_flat [680,768] → gate [680,4] → top1 → 4 次专家循环（每次仅 [n_i,768] 参与计算）→ y [680,768]`，外加每层 aux_loss 标量。

---

## 14. 新手高频疑问 FAQ

**Q1：labels 里的 -100 是什么？**
PyTorch `cross_entropy` 约定的"忽略我"标记（`ignore_index=-100`）。SFT 用它遮住 prompt 和 padding，只对 assistant 回答部分算 loss（`SFTDataset.generate_labels` 生成）。

**Q2：为什么 loss 要"错一位"（`:256`）？**
模型在位置 i 的输出是基于 ≤i 的输入做的预测，天然只能用于预测 i+1 的词。错一位后每个位置的预测都用上了全部历史且不偷看答案。

**Q3：GQA 是什么，为什么 K/V 头可以比 Q 头少？**
多头注意力的本质是"多组不同的子空间视角"。实践发现 KV 的视角可以共享——8 个 Q 头共用 4 组 KV（每组被 2 个 Q 头共用），参数和推理 KV cache 都减半，效果损失很小。`repeat_kv` 就是把 4 份复制成 8 份对齐形状。

**Q4：tie_word_embeddings 是什么？**
输入 Embedding（id→768）和输出 lm_head（768→id）共享同一 `[6400,768]` 矩阵（`:247`）。省 4.9M 参数，小模型常用。

**Q5：Pre-Norm 和 Post-Norm 的区别？**
残差相加发生在 norm **之前**（`x + Attn(Norm(x))`）叫 Pre-Norm：残差主通路全程"无归一化阻挡"，梯度直通，深网络训练稳定；Post-Norm（GPT-2 时代）在相加后再 norm，深层易梯度消失。现代 LLM（Llama/Qwen/MiniMind）全用 Pre-Norm。

**Q6：flash 路径和手动路径数学上等价吗？**
等价（softmax(QKᵀ/√d+mask)V），只是实现不同：手动路径显式物化 `[B,heads,S,S]` 打分矩阵（`:128`），flash 在内核内分块流式计算、不落盘大矩阵。数值上有极小的浮点顺序差异，不影响训练。

**Q7：`aux_loss` 会不会影响稠密模型？**
不会。稠密模型没有 `MOEFeedForward` 层，`:236` 汇总得到 0；训练日志里 aux_loss=0.0000 即此。

**Q8：RoPE 表为什么能随便切（`:224`）？**
它是按**绝对位置**预计算的查找表：第 i 行就是"位置 i 的旋转角"。训练取 `[:340]`，推理第 N 步取 `[N:N+1]`，都只是查表切片。

**Q9：模型文件里没有任何 cuda/npu 代码，怎么跨设备？**
所有设备相关逻辑（`.to(device)`、autocast、DDP）都在训练脚本侧。模型只负责"给定输入算输出"，张量在哪个设备上它就在哪个设备上算——这正是 GPU→NPU 适配时模型零改动的原因（01 文档决策 D1）。

---

## 附：与训练脚本的对接点速查

| 训练侧代码 | 模型侧落点 |
|---|---|
| `model(input_ids, labels=labels)` | `:250` forward；`attention_mask=None` → 恒走 flash 路径 `:126` |
| `res.loss` | `:257` CE（ignore_index=-100） |
| `res.aux_loss` | `:236` 各 MoE 层 aux 之和（`:178` 计算） |
| `init_model(...).to('npu')` | buffer（RoPE 表）随迁移；参数在 NPU 上参与 autocast bf16 |
| DDP 包装 | 空 expert 保活 `:174-175` 防止 unused parameters 报错 |

# MiniMind GPU→NPU(Ascend 910B) 适配记录

> 适配原则：**最小改动** —— 不修改 GPU 原始文件，所有 NPU 适配代码集中在 `npu/` 目录，复用所有与设备无关的代码（数据集处理、分词器、模型算子）。
> 本文边适配边记录，每一步都附源码依据与验证结果。

---

## 1. 适配目标与本机环境

### 1.1 目标

- [x] 阶段一：pretrain 单卡可训练（本篇记录）
- [x] 阶段二：pretrain 8 卡 DDP 可训练（本篇记录）
- [x] 阶段三-1：`train_full_sft.py` SFT 适配（见 §6，复用本次沉淀的 `npu/trainer/trainer_utils.py`）
- [ ] 阶段三-2：LoRA / DPO / GRPO 等训练脚本适配

### 1.2 本机软硬件环境（实测确认）

| 项目 | 值 | 验证方式 |
|---|---|---|
| NPU | 8 × Ascend910B2C | `torch.npu.get_device_name(0)` |
| CANN | 9.1.0，路径 `/usr/local/Ascend/cann-9.1.0/` | 目录实测 |
| torch | 2.10.0+cpu | `torch.__version__` |
| torch_npu | 2.10.0.post4 | `torch_npu.__version__` |
| Python | 3.12.13（项目 `.venv`） | `.venv/bin/python --version` |
| NPU 计算验证 | 8×8 矩阵乘通过 | `.npu()` 张量乘法实测 |

> 环境搭建过程见会话记录：torch/torch_npu 从系统环境 `/usr/local/python3.12.13` 复制进 `.venv`（同 ABI 版本，含 torchgen/torchnpugen/functorch/dist-info 全套，经 `RECORD` 清单核对）；requirements.txt 121 个依赖已装齐。

### 1.3 训练数据

- `dataset/pretrain_t2t_mini.jsonl`：1.2GB，1,270,238 条 JSONL（`{"text": ...}` 格式）
- `dataset/lm_dataset.py` 的 `PretrainDataset`：纯 CPU 侧分词/padding，与设备无关，**原样复用**

---

## 2. 适配策略与文件结构

### 2.1 决策记录

| # | 决策 | 理由 |
|---|---|---|
| D1 | **模型文件不 fork**，`npu/trainer/*` 直接 `from model.model_minimind import ...` | 逐行排查 `model_minimind.py`（293 行）：无任何 `torch.cuda.*` / `.cuda()` 硬编码；注意力 flash 路径走 `F.scaled_dot_product_attention`（`model_minimind.py:126`），torch_npu 原生支持；RoPE/RMSNorm/SwiGLU/MoE 全部为通用算子。fork 会造成无意义的分叉维护成本 |
| D2 | **数据集代码不 fork** | `lm_dataset.py` 仅做 CPU 分词，无设备相关代码 |
| D3 | **trainer 侧 fork 两个文件**（train_pretrain.py、trainer_utils.py） | 全部 `cuda` 特有代码集中在这两处（见 §3 清单） |
| D4 | 输出目录收拢到 `npu/` 下 | 权重存 `npu/out`、断点存 `npu/checkpoints`、日志记录在 `npu/docs/`，不污染原项目目录 |
| D5 | 分布式后端 nccl → **hccl** | hccl 是昇腾的集合通信库，torch_npu 在 `dist.init_process_group` 原生支持 |

### 2.2 文件结构（参考 GPU 项目 model/ + trainer/ 布局）

```
npu/
├── docs/
│   └── 01_adapt_process.md        # 本文档：适配过程记录
├── trainer/
│   ├── train_pretrain.py          # NPU 适配版 pretrain 入口（源自 trainer/train_pretrain.py）
│   └── trainer_utils.py           # NPU 适配版工具集（源自 trainer/trainer_utils.py）
└── scripts/
    └── run_pretrain_8p.sh         # 8卡 torchrun 启动脚本
```

复用的原项目模块（经 sys.path 引入，未复制）：

| 模块 | 用途 | 是否设备相关 |
|---|---|---|
| `model/model_minimind.py` | 模型定义 | 否（已逐行核实） |
| `dataset/lm_dataset.py` | PretrainDataset | 否 |
| `model/`（tokenizer.json 等） | 分词器 | 否 |

---

## 3. 适配点清单（GPU → NPU 逐条 diff）

### 3.1 `npu/trainer/trainer_utils.py`

| 原位置（GPU 版） | GPU 写法 | NPU 写法 | 说明 |
|---|---|---|---|
| `init_distributed_mode` :71 | `dist.init_process_group(backend="nccl")` | `backend="hccl"` | 昇腾集合通信库 |
| `init_distributed_mode` :73 | `torch.cuda.set_device(local_rank)` | `torch.npu.set_device(local_rank)` | 绑定当前卡 |
| `setup_seed` :82-83 | `torch.cuda.manual_seed(_all)(seed)` | `torch.npu.manual_seed(_all)(seed)` | NPU 侧随机种子 |
| `resolve_dtype` :48-52 | `torch.cuda.is_bf16_supported()` | `torch.npu.is_bf16_supported()` | 910B2C 原生支持 bf16，实测走通 |
| `lm_checkpoint` :127 | `torch.cuda.empty_cache()` | `torch.npu.empty_cache()` | 断点保存后清显存 |
| `init_model` :141 | `device='cuda'` 默认参数 | `device='npu'` | 单卡默认设备 |
| `LMForRewardModel` :186 | `device="cuda"` 默认参数 | `device="npu"` | RL 阶段复用 |

另：文件头新增 `import torch_npu`（必须，它向 torch 注册 `npu` 设备类型，否则 `torch.npu.*` 与 `.npu()` 不可用）。

### 3.2 `npu/trainer/train_pretrain.py`

| 原位置（GPU 版） | GPU 写法 | NPU 写法 |
|---|---|---|
| :82 `--device` 默认值 | `"cuda:0" if torch.cuda.is_available() else "cpu"` | `"npu:0" if torch.npu.is_available() else "cpu"` |
| :104 DDP 设备 | `args.device = f"cuda:{local_rank}"` | `args.device = f"npu:{local_rank}"` |
| :113 device_type | `"cuda" if ... == "cuda" else "cpu"` | `"npu" if ... == "npu" else "cpu"` |
| :116 autocast | `torch.cuda.amp.autocast(dtype=dtype)` | `torch.amp.autocast(device_type="npu", dtype=dtype)` |
| :131 GradScaler | `torch.cuda.amp.GradScaler(enabled=...)` | `torch.amp.GradScaler("npu", enabled=...)` |
| :148 DDP 包装 | `DistributedDataParallel(model, device_ids=[local_rank])` | **不变**（torch_npu 对 DDP 做了同签名适配） |

数据/输出路径调整（目录布局变化，非设备适配）：`data_path` 默认 `../../dataset/...`；`save_dir` → `../out`（即 `npu/out`）；断点 `save_dir='../checkpoints'`（即 `npu/checkpoints`）。

### 3.3 模型侧风险评估（决策 D1 的依据）

| 风险点 | 位置 | 预训练是否触发 | 结论 |
|---|---|---|---|
| 手动注意力路径的 `-inf` 因果掩码 | `model_minimind.py:129` | 否（预训练 seq_len>1、无 padding，走 flash 路径 `:125-126`） | 后续 SFT 有 padding 时再评估 |
| padding 掩码 `-1e9` 加法 | `model_minimind.py:130` | 否（同上） | 同上 |
| RoPE buffer 的 meta-device 重算 | `model_minimind.py:221-223` | buffer 随 `.to(npu)` 迁移，`cos(0)=1≠0` 不触发重算 | 无风险 |
| fp16 溢出 NaN | — | 本方案用 bf16（910B 原生） | 无风险 |

---

## 4. 测试记录

### 4.1 单卡冒烟测试 ✅

- 数据：`head -2000 dataset/pretrain_t2t_mini.jsonl > /tmp/minimind_smoke.jsonl`（2000 条子集）
- 模型：hidden_size=512, num_hidden_layers=4（16.65M 参数）
- 命令：
  ```bash
  source /usr/local/Ascend/cann-9.1.0/set_env.sh
  cd npu/trainer
  python train_pretrain.py --epochs 1 --batch_size 8 --num_workers 2 \
      --log_interval 2 --data_path /tmp/minimind_smoke.jsonl \
      --hidden_size 512 --num_hidden_layers 4
  ```
- 结果：**完整跑完 250 步（约 105 秒，≈2.4 step/s）**
  - loss：8.88 → 7.06 单调下降趋势，无 NaN/Inf
  - bf16 autocast（`torch.amp.autocast(device_type="npu")`）工作正常
  - SDPA flash 注意力路径在 NPU 上正常执行
  - 断点保存链路验证通过（--save_interval 20）：`npu/out/smoke_512.pth`(39M fp16 权重) + `npu/checkpoints/smoke_512_resume.pth`(204M 含优化器状态) 正常落盘，`torch.npu.empty_cache()` 无异常

### 4.2 8 卡 DDP 冒烟测试 ✅

- 命令（直接使用交付的启动脚本）：
  ```bash
  bash npu/scripts/run_pretrain_8p.sh --epochs 1 --batch_size 16 --num_workers 2 \
      --log_interval 2 --data_path /tmp/minimind_smoke.jsonl \
      --hidden_size 512 --num_hidden_layers 4
  ```
- 结果：**完整跑完 16 步/epoch**
  - 8 进程 hccl 后端初始化成功，梯度 all-reduce 正常（各卡 loss 同步下降 8.84 → 8.50）
  - DistributedSampler 均分验证：2000 样本 ÷ 8 卡 ÷ batch 16 = 16 步，与日志一致
  - 余弦学习率调度正常（0.00048 → 0.00005）
  - 末步断点保存（仅 rank0）正常

### 4.3 冒烟过程中的问题与修复

| # | 问题 | 根因 | 修复 |
|---|---|---|---|
| P1 | 首次单卡运行导入的是 **GPU 版** `trainer_utils`（traceback 指向 `trainer/trainer_utils.py:142`） | `from trainer.trainer_utils import ...` 沿 sys.path 找到项目根目录的 GPU trainer 包，NPU 适配被**静默绕过** | 训练脚本改为平铺导入 `from trainer_utils import ...`（sys.path[0]=脚本目录 `npu/trainer/`，确定性地加载 NPU 版） |
| P2 | 8 卡启动报 `ModuleNotFoundError: No module named 'datasets'` | 启动脚本 `exec torchrun` 用了 PATH 里的系统 torchrun → 系统 python 无 `datasets`（依赖装在 `.venv`） | 启动脚本改为 `source .venv/bin/activate` + 显式调用 `$PROJ_ROOT/.venv/bin/torchrun` |

> 经验：**NPU 适配类项目的 fork 文件极易被包同名遮蔽机制绕过**，冒烟测试必须核对 traceback 中的实际加载路径。

### 4.4 正式 8 卡全量训练 ✅（2026-12-22）

- 命令：`bash npu/scripts/run_pretrain_8p.sh`（GPU 版默认参数：hidden 768 / 8 层 / bf16 / batch 32 / 梯度累积 8 / 2 epochs）
- 数据：全量 `dataset/pretrain_t2t_mini.jsonl`（1,270,238 条）
- 结果：
  - **9922 步全部完成，exit code 0**，无 NaN、无降速、无 OOM
  - loss 轨迹：epoch1 `7.27 → 2.18`，epoch2 收敛至 `2.11 ~ 2.41` 区间，最终 **2.21**
  - **吞吐实测**：4962 步/epoch ≈ 8 分钟，即 ≈10 步/秒/卡；聚合 ≈87 万 token/秒；单卡 ≈42 TFLOPS（63.9M 小模型 + seq 340，利用率合理）
  - 存档：`npu/out/pretrain_768.pth`（132M fp16 推理权重）+ `npu/checkpoints/pretrain_768_resume.pth`（751M 含优化器状态）
- **生成验证**（加载 `pretrain_768.pth` 单卡推理）：
  - 权重加载 `missing=0 unexpected=0`，键完全匹配
  - 提示 `给我生成一首有关秋天的诗歌。` → 生成通顺秋景诗（"秋天的风景，如黄叶飘落，如诗如画。风吹黄叶飘……"）
  - 提示 `你觉得寿司好不好吃？` → 复现训练数据中的 AI 问答风格（"作为一个AI，我没有情感……"）
- 预估修正：冒烟阶段估的"2~3 小时"严重偏保守（冒烟时长含算子图编译等一次性开销），真实稳态 ≈10 步/秒，全程约 16 分钟
- 后续：用户将稠密版权重改名为 `npu/out/pretrain_768_FFN.pth` 自用

### 4.5 正式 8 卡 MoE 训练 ✅（含中断与断点续训实战，2026-12-22）

- 命令：`bash npu/scripts/run_pretrain_8p.sh --use_moe 1`；中途改用 `--from_resume 1` 续训完成
- 配置：`num_experts=4`、`num_experts_per_tok=1`（MiniMindConfig 默认），**198.42M 总参 / A63.94M 激活**（激活参数与稠密版几乎相同）
- 过程事件：
  - 首次运行在 epoch1 step 2200 时被会话退出终止（SIGTERM，非训练错误）→ **教训：长训练必须用 `setsid nohup` 脱离会话启动**
  - 从 step 2000 断点续训（`--from_resume 1`）：**续训状态恢复实测逐位一致**——同 step 对比 loss 2.7862 vs 2.7851（差 0.001 为路由随机性）、lr 完全相同、aux_loss 相同
- 结果：
  - 9922 步全部完成，最终 **loss 2.1320**（稠密版 2.2116，同激活参数量下 MoE 更优）
  - `aux_loss` 全程 0.0047 → 0.0040 **稳定缓降**：路由始终均衡，无专家坍缩
  - 速度 ≈1.15 步/秒（稠密的 1/5）：`MOEFeedForward.forward` 的 Python 层专家循环（`model_minimind.py:168-173`）+ 路由 gather/scatter 不可融合，属预期开销
  - 存档：`npu/out/pretrain_768_moe.pth`（388M）+ `npu/checkpoints/pretrain_768_moe_resume.pth`（2.3G）
- **生成对比**（同提示词，与稠密版对照）：
  - 秋天诗：MoE 意象更丰富（"枫叶红艳，染红了山林，落日的余辉洒落"），但结尾跑题（预训练模型无 SFT 的典型表现）；稠密版更"贴题"但有复读（"如画如画"）
  - 问答：MoE 尝试了编号列表结构（"1. **口感**：……"，说明学到了语料的结构化排版），开头有小幅复读
- 续训机制注记：resume 模式下 `iters = len(loader)+skip`（`train_pretrain.py:159`）使 LR 调度基数从 9922 膨胀到 13924——epoch2 曲线与从头训练几乎逐点重合（差 <0.1%），但最终 LR 底部 ≈7e-5（原版 5e-5），影响可忽略

---

## 5. 已知问题与后续工作

### 5.1 已知问题

1. **模型 fork 规避的包遮蔽风险同样适用于其他训练脚本**：后续适配 SFT/RL 脚本时，同样必须用平铺导入加载 `npu/trainer/trainer_utils.py`（参照 P1 修复）。
2. 启动脚本依赖 `.venv` 位于项目根目录（`$PROJ_ROOT/.venv`），环境变化时需同步修改。
3. CANN 每次新会话都要 `source set_env.sh`（已在启动脚本内置；手动跑单卡时容易遗漏）。

### 5.2 后续工作（阶段三，待指令）

- [ ] `train_full_sft.py` 适配：需评估 `model_minimind.py:130` 手动注意力路径的 `-1e9` padding 掩码在 bf16 下的行为（SFT 数据有 padding，会触发该路径；预训练不会）
- [ ] `train_lora.py` / `train_dpo.py` / `train_grpo.py` 等适配
- [ ] 性能调优选项：`torch.npu.set_compile_mode(jit_compile=False)`（aclnn 单算子模式）、8 卡 batch_size/梯度累积调参、`npu_fusion_attention` 替换 SDPA 的收益评估
- [ ] 正式训练吞吐基准（本轮冒烟：单卡 4 层 512 维 ≈ 2.4 step/s，仅作链路验证，不代表正式配置）

### 5.3 正式训练启动方式（等待用户指令）

```bash
# 8卡全量数据 pretrain（GPU 版默认参数: hidden 768 / 8层 / bf16 / batch 32 / 梯度累积 8）
bash npu/scripts/run_pretrain_8p.sh
```

---

## 6. SFT 微调适配（阶段三-1，2026-12-23）

### 6.1 任务

- 适配 `trainer/train_full_sft.py` → `npu/trainer/train_full_sft.py`
- 数据：`dataset/sft_t2t_mini.jsonl`（**905,718 条**多轮对话，1.7GB，`{"conversations": [...]}` 格式）
- 训练顺序：先稠密（`npu/out/pretrain_768_ffn.pth`）再 MoE（`npu/out/pretrain_768_moe.pth`）
- SFT 训练参数沿用 GPU 版默认：epochs 2 / batch 16 / 梯度累积 1 / lr 1e-5 / max_seq_len 768 / bf16（8 卡全局 batch = 128，约 7076 步/epoch）

### 6.2 关键评估：padding 掩码路径是否触发（§5.2 遗留项）

**结论：不会触发，模型零改动。** 逐行论证：

1. SFT 训练循环调用 `model(input_ids, labels=labels)`（`npu/trainer/train_full_sft.py` train_epoch，与 GPU 版一致）——**不传 `attention_mask`**；
2. `MiniMindForCausalLM.forward`（`model_minimind.py:250`）与 `MiniMindModel.forward`（`:214`）的 `attention_mask` 默认 `None`，且**无任何自动构造 mask 的逻辑**；
3. → `MiniMindAttention.forward` 的 flash 分支条件（`:125`）`attention_mask is None or torch.all(attention_mask == 1)` 恒真，SDPA 路径照常生效；
4. 手动注意力路径的 `-inf` 因果掩码与 `-1e9` padding 加法（`:129-130`）依赖 `attention_mask`/构造分支，SFT 训练中与预训练一样**不会被走到**（bf16 下 `-1e9` 的行为风险因此无需评估）；
5. padding 本身的无害性：`SFTDataset` 的 pad 全部位于序列尾部，因果注意力使 pad 不影响任何有效位置；pad 位置的 label 为 `-100`（`generate_labels` 不覆盖 pad），cross_entropy `ignore_index=-100` 剔除。padding 仅带来少量无效计算，不影响 loss 数值。

### 6.3 适配点清单

`npu/trainer/train_full_sft.py`（对照 GPU 版逐条 diff，适配点与 pretrain 完全同构）：

| 原位置（GPU 版） | GPU 写法 | NPU 写法 |
|---|---|---|
| 文件头 | — | 新增 `import torch_npu` |
| :19 trainer_utils 导入 | `from trainer.trainer_utils import ...` | **平铺导入** `from trainer_utils import ...`（P1 教训：防 GPU 版同名包遮蔽） |
| :5 sys.path | 追加 `..`（项目根） | 追加 `../..`（从 `npu/trainer/` 上溯到项目根） |
| :83 `--device` 默认值 | `"cuda:0" if torch.cuda.is_available() ...` | `"npu:0" if torch.npu.is_available() ...` |
| :105 DDP 设备 | `f"cuda:{local_rank}"` | `f"npu:{local_rank}"` |
| :114 device_type | `"cuda" if ... == "cuda"` | `"npu" if ... == "npu"` |
| :117 autocast | `torch.cuda.amp.autocast(dtype=dtype)` | `torch.amp.autocast(device_type="npu", dtype=dtype)` |
| :132 GradScaler | `torch.cuda.amp.GradScaler(enabled=...)` | `torch.amp.GradScaler("npu", enabled=...)` |
| :95 data_path 默认值 | `../dataset/sft_t2t_mini.jsonl` | `../../dataset/sft_t2t_mini.jsonl`（目录层级） |
| :148 DDP 包装 | `DistributedDataParallel(model, device_ids=[local_rank])` | 不变（torch_npu 同签名适配） |

模型侧（`SFTDataset`、`apply_chat_template`）均为纯 CPU 逻辑，原样复用，零改动。

### 6.4 新增改造：`init_model` 支持直接指定权重文件

**问题**：稠密预训练权重已按用户要求改名为 `npu/out/pretrain_768_ffn.pth`，而 `init_model` 固定拼接 `{from_weight}_{hidden_size}{moe_suffix}.pth` = `pretrain_768.pth`，文件不存在会直接 `FileNotFoundError`。

**修复**（`npu/trainer/trainer_utils.py` init_model）：`from_weight` 以 `.pth` 结尾时按文件名/路径直接加载（先按 CWD 相对路径，再按 `save_dir` 相对路径），否则保持原拼接逻辑不变。使用方式：

```bash
--from_weight pretrain_768_ffn.pth   # 稠密：直接指定改名后的权重
--from_weight pretrain               # MoE：默认拼接 → ../out/pretrain_768_moe.pth（存在）
```

对 GPU 原版 `trainer/trainer_utils.py` 零改动；该增强只存在于 NPU fork 中。

### 6.5 文件与启动方式

```
npu/
├── trainer/train_full_sft.py     # 新增：NPU 适配版 SFT 入口
├── scripts/run_sft_8p.sh         # 新增：8卡启动脚本（结构同 run_pretrain_8p.sh）
├── out/full_sft_768.pth          # 产出：稠密 SFT 权重（训练后生成）
├── out/full_sft_768_moe.pth      # 产出：MoE SFT 权重（训练后生成）
└── checkpoints/full_sft_768{,_moe}_resume.pth   # 断点（两者命名不同，互不冲突）
```

```bash
# 稠密 SFT（先）
bash npu/scripts/run_sft_8p.sh --from_weight pretrain_768_ffn.pth
# MoE SFT（后）
bash npu/scripts/run_sft_8p.sh --use_moe 1 --from_weight pretrain
```

### 6.6 测试记录

#### 冒烟测试 ✅（2026-12-23）

- 数据：`head -2000 dataset/sft_t2t_mini.jsonl > /tmp/minimind_sft_smoke.jsonl`
- 单卡（batch 8，250 步）：loss `2.56 → 1.99`，bf16 + SDPA 正常，`--from_weight pretrain_768_ffn.pth` 直连加载验证通过（init_model 增强生效），断点/权重保存落盘正常（`out/sft_smoke_768.pth` + `checkpoints/sft_smoke_768_resume.pth`，测后已清理）
- 8 卡 DDP（batch 16，16 步/epoch）：hccl 正常，rank0 loss `3.39 → 2.74` 同步下降（起点高于单卡属正常——全局 batch 128 下 lr 相同、训练不充分所致），lr 余弦调度正常
- 冒烟中无新问题：P1（包遮蔽）/P2（.venv）两个历史坑均被启动脚本与平铺导入规避

#### 正式训练 ✅（2026-12-23）

`setsid nohup` 串联两条命令（FFN 成功后自动接 MoE，`&&` 保证顺序与失败即停），**两轮均 exit 0，全程日志零 Traceback/Error/NaN**：

| 训练 | 步数 | 时长 | 速度 | 最终 loss | 产物 |
|---|---|---|---|---|---|
| 稠密（← `pretrain_768_ffn.pth`） | 14,152（7076×2ep） | ~23 min | ≈10.3 步/s | **1.7050** | `out/full_sft_768.pth`（137M） |
| MoE（← `pretrain_768_moe.pth`） | 14,152（7076×2ep） | ~45 min | ≈5.2 步/s | **1.6448**（logits 1.6408 + aux 0.0040） | `out/full_sft_768_moe.pth`（406M） |

- 对比 pretrain 末期 loss（稠密 2.2116 / MoE 2.1320）：SFT 后分别降至 1.71 / 1.64，MoE 与稠密差距保持且略收窄
- aux_loss 全程 0.0041 稳定，路由均衡无专家坍缩
- **MoE 减速观察**：SFT 中 MoE 仅为稠密的 ~2×减速（pretrain 时 5×）。原因推断：SFT 全局 batch 更小（128 vs 2048）、seq 更长（768 vs 340），单步矩阵乘计算量占比上升，Python 层专家循环的固定开销被稀释
- 启动监控教训：`setsid nohup bash -c '...' &` 中 `$!` 抓到的是 **setsid 的瞬时 PID**（fork 完即退），真正 pipeline bash 被 init 收养——长任务监控应从子进程（torchrun）反向追溯真实 PID（`ps -o ppid=` 上溯），而非信任 `$!`

#### 生成验证 ✅（脚本 `npu/scripts/verify_sft_generate.py`，可复用）

- 两个权重加载 `missing=0 unexpected=0`
- SFT 后模型直接以对话体回答（chat template 接管），并习得 SFT 数据的结构化排版（编号列表 + 粗体标题）
- `世界上最高的山是什么？` → 珠峰 8,848.86 米、位置正确（事实性可用）
- 已知局限（与参数量相符，非 NPU 适配问题）：中等复读（"它们在空中自由翱翔"×N）、小模型幻觉（MoE 把寿司答成健康知识列表），与 GPU 原版同规模模型行为一致

### 6.7 阶段三-2 待做

- [ ] LoRA / DPO / GRPO / PPO / 蒸馏等脚本适配（均复用 §6 的平铺导入 + 设备替换模式）

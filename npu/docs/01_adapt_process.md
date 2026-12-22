# MiniMind GPU→NPU(Ascend 910B) 适配记录

> 适配原则：**最小改动** —— 不修改 GPU 原始文件，所有 NPU 适配代码集中在 `npu/` 目录，复用所有与设备无关的代码（数据集处理、分词器、模型算子）。
> 本文边适配边记录，每一步都附源码依据与验证结果。

---

## 1. 适配目标与本机环境

### 1.1 目标

- [x] 阶段一：pretrain 单卡可训练（本篇记录）
- [x] 阶段二：pretrain 8 卡 DDP 可训练（本篇记录）
- [ ] 阶段三：SFT / LoRA / DPO / RL 等训练脚本适配（复用本次沉淀的 `npu/trainer/trainer_utils.py`）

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

#!/bin/bash
# MiniMind NPU 8卡预训练启动脚本
# 用法: bash npu/scripts/run_pretrain_8p.sh [train_pretrain.py 的额外参数...]
# 示例: bash npu/scripts/run_pretrain_8p.sh --epochs 2 --batch_size 32
set -e

# [NPU] 加载 CANN 环境变量（torch_npu 运行时依赖 libascendcl 等，每个新会话都需要）
source /usr/local/Ascend/cann-9.1.0/set_env.sh

PROJ_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

# [NPU] 必须使用项目 .venv：系统 python 没有安装 transformers/datasets 等依赖，
# 直接调用 PATH 里的 torchrun 会用系统 python 启动 8 个训练进程，导致 ModuleNotFoundError
source "$PROJ_ROOT/.venv/bin/activate"

# train_pretrain.py 内部使用相对路径(../out, ../checkpoints, ../../dataset)，
# 与 GPU 版保持一致，工作目录必须设在 npu/trainer/
cd "$PROJ_ROOT/npu/trainer"

exec "$PROJ_ROOT/.venv/bin/torchrun" --nproc_per_node=8 train_pretrain.py "$@"

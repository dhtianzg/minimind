"""SFT 产物生成效果验证脚本（单卡 NPU）
用法: source /usr/local/Ascend/cann-9.1.0/set_env.sh && $PROJ_ROOT/.venv/bin/python npu/scripts/verify_sft_generate.py
验证 out/ 下的 SFT 权重（稠密 + MoE）加载与对话生成质量。
"""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
import torch_npu
from transformers import AutoTokenizer
from model.model_minimind import MiniMindForCausalLM, MiniMindConfig

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../model'))
OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../out'))
PROMPTS = [
    "给我生成一首有关秋天的诗歌。",
    "你觉得寿司好不好吃？",
    "世界上最高的山是什么？",
]

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
for weight_name, use_moe in [('full_sft_768.pth', False), ('full_sft_768_moe.pth', True)]:
    print(f'\n{"=" * 60}\n权重: {weight_name} (use_moe={use_moe})')
    config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=use_moe)
    model = MiniMindForCausalLM(config)
    state = torch.load(os.path.join(OUT_DIR, weight_name), map_location='cpu')
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f'权重加载: missing={len(missing)} unexpected={len(unexpected)}')
    if missing or unexpected:
        print(f'  missing: {list(missing)[:3]}... unexpected: {list(unexpected)[:3]}...')
    model = model.to('npu').eval()
    for prompt in PROMPTS:
        messages = [{'role': 'user', 'content': prompt}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors='pt').input_ids.to('npu')
        with torch.no_grad():
            out_ids = model.generate(
                ids, max_new_tokens=300, eos_token_id=tok.eos_token_id,
                do_sample=True, temperature=0.85, top_p=0.85, top_k=50,
            )
        answer = tok.decode(out_ids[0][ids.shape[1]:], skip_special_tokens=True)
        print(f'\n[提示] {prompt}\n[生成] {answer.strip()}')
    del model, state
    torch.npu.empty_cache()

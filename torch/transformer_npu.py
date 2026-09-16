"""
transformer_npu.py —— transformer.py 的 NPU 适配版本
改动点：
  1. 原有的 MultiHeadAtention / PositionWiseFeedForward 类保持原样，仅补充注释
  2. 新增测试用例：输入输出 tensor 形状 [2, 3, 5]，均完整打印
  3. 设备选择：优先 NPU 0（真机），NPU 不可用时回退 CPU
     （注意 d_model=5 时 num_heads 只能取 1 或 5，因为 d_model 必须能整除 num_heads）
"""
import torch
import torch.nn as nn
import math


class MultiHeadAtention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super(MultiHeadAtention, self).__init__()
        # d_model 必须能被 num_heads 整除，否则无法把 d_model 平均拆分到每个头
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # 定义线性变换层（无需偏置）
        self.W_q = nn.Linear(d_model, d_model)  # 查询变换
        self.W_k = nn.Linear(d_model, d_model)  # 键变换
        self.W_v = nn.Linear(d_model, d_model)  # 值变换
        self.W_o = nn.Linear(d_model, d_model)  # 输出变换

    def split_heads(self, x):
        """
        将输入张量 x 拆分为多个头
        输入: x 形状为 (batch_size, seq_len, d_model)
        输出: 形状为 (batch_size, num_heads, seq_len, d_k)
        """
        batch_size, seq_len, d_model = x.size()
        # 先将最后一维拆分为 (num_heads, d_k)，再调整维度顺序
        # view: [2,3,5] -> [2,3,1,5]（num_heads=1 时）；transpose: -> [2,1,3,5]
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def combine_heads(self, x):
        """
        将多个头的输出合并为一个张量
        输入: x 形状为 (batch_size, num_heads, seq_len, d_k)
        输出: (batch_size, seq_len, d_model)
        """
        batch_size, num_heads, seq_len, d_k = x.size()
        # transpose 回 [batch, seq, heads, d_k]；contiguous() 把 view 需要的内存排布变成连续
        # 再 view 合并最后两维: [2,3,1,5] -> [2,3,5]
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        计算缩放点积注意力
        Q/K/V: (batch_size, num_heads, seq_len, d_k)
        mask:  (batch_size, 1, seq_len_q, seq_len_k)，1 表示保留，0 表示屏蔽
        """
        # 注意力分数 = Q·K^T / sqrt(d_k)
        # 除以 sqrt(d_k) 是为了防止 d_k 大时点积值过大、softmax 梯度消失
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        # 应用掩码（如填充掩码或未来信息掩码）
        # masked_fill 把 mask==0 的位置填成 -1e9，softmax 后这些位置权重趋近于 0
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)

        # 最后一维 softmax 归一化成注意力权重（每个查询位置对所有键位置的权重和为 1）
        attn_probs = torch.softmax(attn_scores, dim=-1)

        # 用注意力权重对 V 加权求和，得到该位置的上下文表示
        output = torch.matmul(attn_probs, V)
        return output

    def forward(self, Q, K, V, mask=None):
        """
        前向传播
        输入形状: Q/K/V: (batch_size, seq_length, d_model)
        输出形状: (batch_size, seq_length, d_model)
        """
        # 线性变换并分割多头: [2,3,5] -> [2,1,3,5]
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        # 计算注意力
        attn_output = self.scaled_dot_product_attention(Q, K, V, mask)

        # 合并多头 [2,1,3,5] -> [2,3,5]，再经 W_o 输出变换
        output = self.W_o(self.combine_heads(attn_output))
        return output


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super(PositionWiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)  # 第一层全连接：升维 d_model -> d_ff
        self.fc2 = nn.Linear(d_ff, d_model)  # 第二层全连接：降维 d_ff -> d_model
        self.relu = nn.ReLU()  # 激活函数（逐元素，不改变形状）

    def forward(self, x):
        # 前馈网络：对每个位置独立做两层 MLP —— [2,3,5] -> [2,3,d_ff] -> [2,3,5]
        # "Position-wise"：序列中每个 token 共享同一组权重，但各自独立计算
        return self.fc2(self.relu(self.fc1(x)))


# ============================================================
# 测试用例：tensor 形状 [2, 3, 5]
# 含义：batch=2, seq_len=3, d_model=5
# ============================================================
def test_attention(device):
    print(f"\n===== 测试 1: MultiHeadAtention（设备 {device}） =====")

    torch.manual_seed(42)  # 固定随机种子，保证结果可复现

    # 1. 构造输入 [2, 3, 5]（自注意力：Q=K=V=x）
    x = torch.randn(2, 3, 5, device=device)
    print("输入 x 形状:", tuple(x.shape))
    print("输入 x:")
    print(x)

    # 2. d_model=5，num_heads 只能取 1 或 5（须整除）；这里取 1，d_k=5
    attn = MultiHeadAtention(d_model=5, num_heads=1).to(device)
    print("\n参数量:", sum(p.numel() for p in attn.parameters()))

    # 3. 前向计算（无掩码自注意力）
    y = attn(x, x, x)
    print("\n输出 y 形状:", tuple(y.shape), "（应与输入相同）")
    print("输出 y:")
    print(y)
    assert y.shape == x.shape, "注意力输出形状应与输入一致"
    print("✅ 形状校验通过")

    # 4. 因果掩码（causal mask）性质验证：
    #    掩码形状 [1, 1, 3, 3]，下三角为 1 —— 位置 i 只能看见 <= i 的 token
    #    若实现正确，遮挡后续 token 后，前面位置的输出应完全不变
    causal_mask = torch.tril(torch.ones(3, 3, device=device))  # 下三角全 1
    causal_mask = causal_mask.view(1, 1, 3, 3)
    print("\n因果掩码:\n", causal_mask[0, 0])

    y_masked = attn(x, x, x, mask=causal_mask)
    # 掩码后第 0 个位置（只能看见自己）的输出应与无掩码时相同吗？——不同！
    # 注意：无掩码时第 0 位置能看到所有 token（是"作弊"的双向注意力），
    # 所以这里验证的是掩码本身起作用：mask 掉的位置注意力权重严格为 0。
    # 改为直接验证：篡改"未来"token 后，掩码模式下前面位置的输出不变
    x_perturb = x.clone()
    x_perturb[:, -1, :] = torch.randn(2, 5, device=device)  # 只改最后一个 token
    y_perturb = attn(x_perturb, x_perturb, x_perturb, mask=causal_mask)
    diff = (y_masked[:, :-1, :] - y_perturb[:, :-1, :]).abs().max().item()
    print(f"篡改最后一个 token 后，前 2 个位置输出的最大差异: {diff:.3e}（应为 0 附近）")
    assert diff < 1e-5, "因果掩码应使前面位置不受后续 token 影响"
    print("✅ 因果掩码校验通过")


def test_ffn(device):
    print(f"\n===== 测试 2: PositionWiseFeedForward（设备 {device}） =====")

    torch.manual_seed(42)

    # 1. 构造输入 [2, 3, 5]，d_model=5，d_ff=10（升维再降维）
    x = torch.randn(2, 3, 5, device=device)
    print("输入 x 形状:", tuple(x.shape))
    print("输入 x:")
    print(x)

    ffn = PositionWiseFeedForward(d_model=5, d_ff=10).to(device)

    # 2. 前向计算
    y = ffn(x)
    print("\n输出 y 形状:", tuple(y.shape))
    print("输出 y:")
    print(y)
    assert y.shape == x.shape, "FFN 输出形状应与输入一致"

    # 3. 手动复算验证：y = fc2(relu(fc1(x)))，直接调用各子层
    y_manual = ffn.fc2(ffn.relu(ffn.fc1(x)))
    max_diff = (y - y_manual).abs().max().item()
    print(f"\n手动复算与模块输出的最大误差: {max_diff:.3e}")
    assert max_diff == 0.0, "FFN 输出应与手动计算完全一致"
    print("✅ 数值校验通过")


if __name__ == "__main__":
    # 设备选择：优先 NPU 0（真机运行），NPU 不可用时回退 CPU
    device = torch.device("npu:0" if torch.npu.is_available() else "cpu")
    print(f"使用设备: {device}")

    test_attention(device)
    test_ffn(device)

    print("\n===== 所有测试完成 =====")

import torch
import torch_npu

N = 1024

# 方式1：数据直接在NPU上创建
a1_npu = torch.randn(N, N, device='npu:0')
b1_npu = torch.randn(N, N, device='npu:0')
print(f'[Device] 直接在NPU上创建矩阵, a1.device: {a1_npu.device}')

c1_cpu = torch.mm(a1_npu, b1_npu)
print(f'[Device] NPU完成矩阵乘法, 结果形状: {c1_cpu.shape}')

# 方式2：数据先在CPU上创建，再搬运到NPU上(适用于加载已有数据)
a2_cpu = torch.randn(N, N)
b2_cpu = torch.randn(N, N)

a2_npu = a2_cpu.npu()
b2_npu = b2_cpu.npu()
print(f'[Host -> Device] 数据从 CPU 搬运到 NPU, a2_npu.device={a2_npu.device}, b2_npu.device={b2_npu.device}')

c2_npu = torch.mm(a2_npu, b2_npu)
print(f'[Device] NPU完成矩阵乘法, 结果形状: {c2_npu.shape}')

# ---- Device -> Host：结果搬回 CPU ----
c2_cpu = c2_npu.cpu()
print(f'[Device -> Host] 结果搬回 CPU, C.device={c2_cpu.device}')
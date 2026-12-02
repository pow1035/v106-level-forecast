# -*- coding: utf-8 -*-
"""mstok2 硬校验 (12-02晚): ①零init起点等价—同seed下 mstok2开/关 两个模型前向逐位一致; ②分支活性—人为扰动ms2_proj后输出必须变化且梯度流动。CPU即核。"""
import io, os, sys
import numpy as np
import torch

SRC = r'C:\Users\hp\v106-level-forecast\scripts\v106_it_feat_x.py'
src = io.open(SRC, encoding='utf-8').read()
i0 = src.index('class ITF'); i1 = src.index('def predict')
ns = {'torch': torch, 'nn': torch.nn, 'GZA': True}
exec(src[i0:i1], ns)  # 仅提取ITF类定义(含mstok/mstok2分支), 不触发训练
ITF = ns['ITF']

torch.manual_seed(0)
m_off = ITF(5, 120, 30, 729, mstok2=False)
torch.manual_seed(0)
m_on = ITF(5, 120, 30, 729, mstok2=True)

# 共享模块逐位一致(RNG配对验证)
pairs = [('embed.weight', m_off.embed.weight, m_on.embed.weight),
         ('enc.L0.self_attn.in_proj_weight', m_off.enc.layers[0].self_attn.in_proj_weight, m_on.enc.layers[0].self_attn.in_proj_weight),
         ('head.weight', m_off.head.weight, m_on.head.weight)]
for nm, a, b in pairs:
    assert torch.equal(a, b), f'共享模块RNG不配对: {nm}'
print('① 共享模块init逐位一致 (embed/attn/head) OK', flush=True)

g = torch.Generator().manual_seed(42)
x = torch.randn(4, 120, 5, generator=g)
ft = torch.randn(4, 729, generator=g)
m_off.eval(); m_on.eval()
with torch.no_grad():
    o_off = m_off(x, None, ft)
    o_on = m_on(x, None, ft)
assert torch.equal(o_off, o_on), '零init下起点不等价!'
print('② 零init起点等价: mstok2开关前向逐位一致 OK (max|diff|=%.2e)' % float((o_off-o_on).abs().max()), flush=True)

# 分支活性: 扰动proj后输出必须变化
with torch.no_grad():
    m_on.ms2_proj.weight.add_(torch.randn_like(m_on.ms2_proj.weight) * 0.01)
    m_on.ms2_proj.bias.add_(torch.randn_like(m_on.ms2_proj.bias) * 0.01)
    o_on2 = m_on(x, None, ft)
d = float((o_on2 - o_on).abs().max())
assert d > 1e-6, '扰动后输出无变化=死分支!'
print(f'③ 分支活性: 扰动ms2_proj后 max|diff|={d:.3e} > 0 OK', flush=True)

# 梯度链: proj为最外层必须有梯度; proj非零后conv必须有梯度
m_on.train()
out = m_on(x, None, ft)
out.pow(2).mean().backward()
assert m_on.ms2_proj.weight.grad is not None and float(m_on.ms2_proj.weight.grad.abs().sum()) > 0, 'proj无梯度!'
cgrad = sum(float(cv.weight.grad.abs().sum()) for cv in m_on.ms2_convs if cv.weight.grad is not None)
assert cgrad > 0, 'conv无梯度!'
print(f'④ 梯度链: proj grad非零, conv grads和={cgrad:.3e}>0 OK', flush=True)

# 前向形状/长度: 各尺度conv输出长度必须=120
m_on.eval()
with torch.no_grad():
    xw = x.permute(0, 2, 1).reshape(-1, 1, 120)
    for cv, k in zip(m_on.ms2_convs, m_on.ms2_ks):
        assert cv(xw).shape == (20, 8, 120), f'conv k={k} 输出长度不是120: {cv(xw).shape}'
print('⑤ conv输出长度逐尺度=120 OK', flush=True)
print('ALL CHECKS PASS', flush=True)

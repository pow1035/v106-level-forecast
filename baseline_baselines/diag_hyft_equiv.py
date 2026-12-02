# -*- coding: utf-8 -*-
"""hyft 硬校验 (12-02晚): ①零init起点等价(同seed开关hyft前向逐位一致) ②分支活性(扰动hy_o输出变化) ③梯度链 ④检索权重跨样本自适应"""
import io, os, sys
import numpy as np
import torch

SRC = r'C:\Users\hp\v106-level-forecast\scripts\v106_it_feat_x.py'
src = io.open(SRC, encoding='utf-8').read()
i0 = src.index('class ITF'); i1 = src.index('def predict')
ns = {'torch': torch, 'nn': torch.nn, 'GZA': True}
exec(src[i0:i1], ns)
ITF = ns['ITF']

torch.manual_seed(0)
m_off = ITF(5, 120, 30, 729, hyft=False)
torch.manual_seed(0)
m_on = ITF(5, 120, 30, 729, hyft=True)

assert torch.equal(m_off.embed.weight, m_on.embed.weight), 'RNG不配对'
assert torch.equal(m_off.head.weight, m_on.head.weight), 'RNG不配对'
print('① 共享模块init逐位一致 OK', flush=True)

g = torch.Generator().manual_seed(42)
x = torch.randn(4, 120, 5, generator=g)
ft = torch.randn(4, 729, generator=g)
m_off.eval(); m_on.eval()
with torch.no_grad():
    o_off = m_off(x, None, ft)
    o_on = m_on(x, None, ft)
assert torch.equal(o_off, o_on), f'零init起点不等价! max|diff|={float((o_off-o_on).abs().max()):.2e}'
print('② 零init起点等价: 逐位一致 OK', flush=True)

with torch.no_grad():
    m_on.hy_o.weight.add_(torch.randn_like(m_on.hy_o.weight) * 0.01)
    m_on.hy_o.bias.add_(torch.randn_like(m_on.hy_o.bias) * 0.01)
    o_on2 = m_on(x, None, ft)
d = float((o_on2 - o_on).abs().max())
assert d > 1e-6, '死分支!'
print(f'③ 分支活性: 扰动hy_o后 max|diff|={d:.3e} OK', flush=True)

m_on.train()
out = m_on(x, None, ft)
out.pow(2).mean().backward()
assert m_on.hy_o.weight.grad is not None and float(m_on.hy_o.weight.grad.abs().sum()) > 0
assert float(m_on.hy_q.weight.grad.abs().sum()) > 0, 'hy_q无梯度(检索分支死)!'
print('④ 梯度链: hy_o/hy_q梯度非零 OK', flush=True)

# 检索权重跨样本自适应: 不同样本ft下检索分布应不同
with torch.no_grad():
    tfv = m_on.lnf(m_on.fembed(ft))
    qh = m_on.hy_q(m_on.ln_hy(m_on.ln(m_on.embed(x.permute(0, 2, 1)))))
    kh = m_on.hy_k(tfv).view(4, m_on.hy_G, -1)
    ag = torch.softmax(qh @ kh.transpose(1, 2) / (qh.shape[-1] ** 0.5), -1)
s = float(ag.std(0).mean())
print(f'⑤ 检索权重[样本]std={s:.2e} (随机init下应>0)', flush=True)
print('ALL CHECKS PASS', flush=True)

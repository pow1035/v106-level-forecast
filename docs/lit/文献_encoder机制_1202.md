# V106 encoder 内注意力机制创新候选检索报告（文献 agent，2026-12-02，WebSearch×9+WebFetch×7 全一阶核验）

> 检索口径：每个候选均抓取 arXiv HTML / 原始 PDF 提取公式原文，非二手转述。当前基线 test R² = 0.7690±0.0035（itfhq 正典），效应量以 ±0.001（≈1σ）为单位。

## 候选 1（推荐优先）：互补注意力滤波器组 (I−A)V + 自适应谱门控

**① 来源核验**：FAiT: Frequency-Aware Inverted Transformer，[arXiv:2606.01306](https://arxiv.org/html/2606.01306v1)（UESTC，2026-05-31，**preprint 无正式 venue**）。一阶核验修正预设误解：其 "inverted" 不是变量 token 反转，而是**反转注意力矩阵本身**：标准注意力 A 作为低通滤波器，(I−A) 作为互补高通。attention 直接建在频域特征上、即插即用实验含 iTransformer（+3.00% MSE / +1.84% MAE，一阶验证正结果）。

**② 公式级机制**（原文 Eq.6–8）：
- 低通流：`A = softmax(QKᵀ/√D)`，`Z_low = A·V`（行随机平滑 = 跨 token 共识，最小化 Dirichlet 能量）
- 高通流：`Z_high = V − Z_low ≡ (I−A)·V`（特异性偏差分量，最大化 Dirichlet 能量）
- 自适应谱门控：`G_L = σ(W_L·Z + b_L)`，`G_H = σ(W_H·Z + b_H)`，`Z̃ = G_L ⊙ Z_low + G_H ⊙ Z_high`
- GSP 理论：{A, I−A} 构成全通滤波器组，无信息损失拆分共识/特异分量

**③ 绕开死因论证**：不增 token（patch 死因是 6→25 碎片化）；不是路由（门作用于两条确定性流的凸组合权重，无归一化竞争→无门塌缩空间）；不是熵正则（不改 logits 分布形状）；多尺度体现在图谱频率轴（A 已算出，免费），与 patch 时间分段死因不同源。

**④ 最小实现**（attention 块内 ~10 行）：`Z_low = AV`（现有输出）；`Z_high = V − Z_low`；`g_low = σ(Linear(V))`，`g_high = σ(zero_init Linear(V))`（**零初始化高通门 → ep0 严格等价现基线**；g 逐样本逐 token 有界标量可审计）；`out = g_low⊙Z_low + g_high⊙Z_high`。6 token 的 A 是 6×6，(I−A)V 零成本。stat token 可强制 g_high≡0 保持纯消费地位。

**⑤ 预期与风险**：唯一有"iTransformer 即插即用正收益"一阶证据；预期 **+0.001~+0.004**。风险：(a) preprint 无同行评审；(b) 解码端零初始化残差已处理低频趋势，高通流可能争抢同一方差份额——须逐 horizon R² 分解验证；(c) stat token 高通语义不明→强制 g_high≡0。

## 候选 2：差分注意力（Differential Attention）

**① 来源核验**：Differential Transformer，[arXiv:2410.05258](https://arxiv.org/abs/2410.05258)，**ICLR 2025**（Ye et al.，微软）。时序/变量 token 轴应用为文献空白（机会+无基准风险）。

**② 公式**（Eq.1–3）：`DiffAttn = (softmax(Q₁K₁ᵀ/√d) − λ·softmax(Q₂K₂ᵀ/√d))·V`；`λ = exp(λ_q1·λ_k1) − exp(λ_q2·λ_k2) + λ_init`，`λ_init = 0.8 − 0.6·exp(−0.3(l−1))`；逐头 RMSNorm 乘 (1−λ_init)；头数减半保参数量。

**③ 绕开死因**：对消两图共有的 spurious 注意力质量（55 通道瞬时共动伪相关），与熵正则（全局压 logit）死因正交。无新 token、无路由。

**④ 风险**：仅 2 层 6 token，λ 学习信号弱；负权重可能扰动 stat token 读出（建议 stat 行用标准 softmax 或 λ≥0 钳制）。预期**高方差 −0.002~+0.004**。

## 候选 3：频段峰值均衡 + 通道轴频域注意力（Fredformer，KDD 2024，arXiv:2406.09009）

核验修正："去偏"= **子带内逐段标准化**（引理保证各子带峰值能量拉平），非 logits 加权。token 数不变（FFT 在每个变量 token 内部 120 步时间轴做，频段作分组维）——绕开 patch 碎片化死因与 MPS 绞锁形状路径。
**前置诊断要求**：先分解现有 encoder 注意力熵按频段，确认高频段确被垄断再实装（液位 Δy30 均值由低频承载，去偏可能把容量让给无用高频）。预期 **−0.002~+0.003**。

## 候选 4（条件级+重大告警）：FTB 因子化拓扑先验 PPᵀ（MILETS@KDD 2026 oral）

**其自家消融显示 FTB 直接套 iTransformer 无改进（−0%）**——C=6 全容量注意力自己能学持久结构，PPᵀ 无增量（PPP 诊断：C>100 才受益区）。只取其两部件：**近零门控消费门（w_g init −1.0 → g₀≈0.27）**与交错时间/变量注意力骨架。PPᵀ 挂起至 token 数扩张。

## 已核验降权备查
CARD（ICLR 2024：EMA 作用于 Q/K 投影非注意力权重；跨通道动态投影瓶颈与已验证 Soft-MoE 同族）/ Leddam（ICML 2024：通道注意力=普通 softmax；循环移位 K/V 与逐圈精炼死因相邻）/ TQNet（ICML 2025：与已实现逐 horizon 查询重叠）/ DUET（KDD 2024：频谱 Mahalanobis 软掩码公式可取，Bernoulli 重采样须去掉取确定性 log P）/ FreEformer（IJCAI 2025：patch 底座死）/ LIFT（来源未核验，不提案）。

## 优先级
1 → 候选 1（FAiT (I−A)V 谱门控）；2 → 候选 2（差分注意力，正交对照）；3 → 候选 3（先诊断后实装）；4 → 候选 4（只取门控部件）。

# V106 A 路对抗代码审查报告（2026-11-30 14:1x）

审查人：A 路代码审查员（只读审查 + 数值复核；未修改任何生产文件；全部计算 CPU + `nice -n 10` + `/Users/c/V106_venv/bin/python -I`）
数值复核脚本存于 `/tmp/v106_audit_final/A_work/check1.py / check2.py / check2b.py`（均为只读）。

总体结论一句话：**主链 F2b（v106_loopformer_v2.py）与 fuse3 弹药链的锚口径、因果性、train-only 归一化、blkCI 修复全部核实通过；真 P0 只有一个——trl_moe_v1 的 REALBAL 补丁是坏的（首 batch 即 NameError，且即使不崩也进不了 total loss）；另有两个 P1 级弹药包装器地雷（v2_valpred 丢 KAPPA 覆盖、F 家族 valpred 的 MODEPRED=valpath 会把 test 数据写进 val 命名弹药）。**

---

## 三问直答

### Q1 REALBAL 有梯度吗？——**没有。补丁是坏的，且首 batch 即崩溃**

`/tmp/v106_audit2/trl_moe_v1.py:243-247`：

```python
243  l_bal = float(_bal_t.detach()) if not os.environ.get('REALBAL') == '1' else 0.0
244  if os.environ.get('REALBAL') == '1':
245      fit_loss = fit_loss + COEF_BAL * _bal_t   # REALBAL=1: 均衡项真梯度(修复历史float()无梯度哑雷)…
246  fit_loss = losses[-1] if (ABL['DEEPSUP0'] or NPASS == 1) else sum(l * m for l, m in zip(LAM, losses))
247  loss = fit_loss + COEF_BAL * l_bal
```

三处独立缺陷：

1. **首 batch 必 NameError**：`fit_loss` 在 L245 被使用，但全脚本唯一赋值点在 L246（epoch 循环前无任何定义）。REALBAL=1 时第一个 batch 执行 L245 即 `NameError: name 'fit_loss' is not defined`。已做最小复现确认（check2.py，REALBAL=1 环境下同构代码段立即 NameError）。
2. **即使不崩，L245 的加法也会被 L246 覆盖丢弃**：`fit_loss += bal` 先执行、L246 随后整体重赋值 `fit_loss`，均衡项被无条件丢弃。
3. **REALBAL=1 时 `l_bal` 被设为 0.0（L243）**，L247 的 `loss = fit_loss + COEF_BAL * 0.0` 也加不进去。

结论：**REALBAL=1 既不能运行（崩溃，失败是响的，不会静默产错数字），其声称的"均衡项真梯度"在数学上也不成立**。默认路径（REALBAL 未设）`l_bal=float(_bal_t.detach())` 确为无梯度哑雷——这与注释宣称的"默认保持历史无 op 行为"一致，默认路径本身诚实。v2（`trl_moe_v2.py:264-266`）没有 REALBAL 开关，`l_bal` 恒 float()，与 v1 默认路径逐位等价（核对通过）。
**推论**：若台账/主链上存在任何标记 "REALBAL=1 有梯度" 的跑，它不可能出自本版本脚本，其数字来源必须追溯；REALBAL 消融在当前代码下不可执行。修法（供参考，不改生产文件）：把 L245 整体删除，改为在 L246 之后 `loss = fit_loss + COEF_BAL * (_bal_t if REALBAL else l_bal)`。

### Q2 fuse3 calibrate() 的因果守卫是哪一行、对不对？——**对，在 fuse3_final.py:154 / fuse3_pure.py:171**

```python
154 (final) / 171 (pure):  ok = t <= tau - 31        ← 因果守卫
155 / 172:                 if ok.sum() < min_hist: continue   ← min_hist=20 守卫（L158/175 传入 20）
```

- `t` 是**同一块内**的全部锚（外层 `for b in sorted(set(blocks_))`，`idx=np.where(blocks_==b)[0]`），只用同块残差（比协议要求的更保守）。
- `t_j <= tau-31` ⇒ 锚 j 的结局窗 `[τ_j+1, τ_j+30]` 在 `τ-1` 前结束 ⇒ 其真实 `mt_j` 在时刻 τ 已可实现可得（30 分钟后即可算出），`mp_j` 是模型在 τ_j 已产出的预测 ⇒ **残差 d_j 在 τ 时刻因果可知**。这是合法的在线滚动校准，不是 oracle。
- `min_hist=20` 不足时跳过校准（保持原预测），守卫在位。
- 校准结果只进 `fuse3_calib_test` 参照字段，**不回选权重**，headline npz 存的是未校准 `mpF3`（已复核：`fuse3_headline.npz` 的 pred 是 1 维 mp 口径、anchors=官方 20,152、复算 R²=0.76615 与 json 0.7661 一致）。
- 唯一提醒（P2）：json/print 文案只说"冻结校准参照(e9口径 None/20)"，没有明说它是"在线自适应校准（块内前 20 个锚不校准）"。建议对照行标注口径，避免被读成 oracle。

### Q3 tf52 的 cov-policy 'all' 是否含未来协变量？——**否，两档策略都只喂过去协变量，不构成泄漏**

`/tmp/v106_timesfm_wide52.py:96-103`（predict_chunk，两档策略共用）：

```python
98   ctx = [z[TGT][i - w + 1 : i + 1] ...]                       # PV 上下文：≤τ
99   cov = [np.stack([z[c][i - w + 1 : i + 1] for c in covs])]   # 协变量切片：同样 ≤τ，长度=上下文
100  out = fc.predict_batch(..., past_only_covariates=cov, past_future_covariates=None, ...)
```

- 协变量走的是 **`past_only_covariates`**，`past_future_covariates` 恒为 None；切片右端 `i+1`（含 τ），无任何未来行。
- `valid` 与 `all` 的差别**只在通道清单**：valid=剔除 9 路 mu/sd 非法通道（实测 run4 恰 9 路，见 check1）→ 42 协变量+PV=43；all=字面 51+PV=52，其中 9 路 z 后全 NaN，风险是**输出 NaN 污染**，不是泄漏（L167 `assert np.isfinite(pred).all()` 会让 all 档大概率直接崩，产不出数）。
- **主链 STAGE5 解读修正**：tf52 的 52test **不是 oracle 泄漏跑**，可以与因果行同表比较；需要披露的是 "'all' 档含 9 路 NaN 通道、输出有限性存疑"，而非 "喂了未来协变量"。
- 其余核对：锚两 split 均与参考集完全一致（split1→22,909=timesfm3_val_all；split2→20,152=timesfm3_run2_all，集合级+W 一致，check1 实测 True/True）；W=min(8192,块内)≥288 且上下文切片 `i-w+1` 恒在块内；score() 的 truth 仅评分不入模型（L141 注释与代码一致）。

---

## 逐文件审查

### 1. /tmp/v106_loopformer_v2.py —— 结论：**PASS（附 P2 提示）**

F2b 主链现役脚本。核实通过的关键点（全部有数值复核）：
- 锚构造（L58-62）`anchors_of(2,288)` 与官方 `timesfm3_run2_all.npz` anchors **逐位一致**（集合+顺序+block 三重一致，check1 实测），`max(A)+30=N-1` 右边界恰好闭合，无越界。
- 特征管线因果性（L79-89 all126 / L90-103 mech28 / L117-168 TEACH）：全部窗口右端对齐 τ（`sliding_window_view(a,121)[alist-120]` 覆盖 i-120..i；shift/roll/ema 均为过去函数），无右越界。
- 归一化 train-only：通道 z 用 npz mu/sd（实测与 train-only 统计差 7.1e-6=float32 存储舍入）；特征/教师/KAPPA 统计均只取 Ftr/Gtr/Rtr/`split==0`（L108,139,151,175）。
- 教师斜坡（L230-235）：`wcum[0]=0.0645 → wcum[29]=1.0000`，配合教师列 `/sd`（L165-167，RESID 真值时）全路径 z 量纲自洽（sd=1.6283，复核算过）。ep0 零初始化=纯教师斜坡，地板成立。
- KAPPA（L169-180）：chord/chord_ref 比值与直径 D 取值无关（D 在比值中消去），2.3 与 1.1 两处口径不冲突；κ 列拼在教师列之后，forward L230 `ft[:,-2]` 取教师、L259 `ft[:,-1]` 取 κ，一致。
- SNAPK（L334-359）：val 选 top-K、test 等权平均，`pred_lv` 平均后才算指标并存 npz，选择不碰 test。协议干净。
- WLOSS（L215-217,317）：wvec 归一后均值=1（复核通过；地板前均值 0.9192 是预归一值，非 bug）。
- v2 默认全关时与原版逐位一致：diff 全量核对，默认路径无新增模块/无 RNG 流改变。

发现：
- **[P2] v2:85,146（RICH10）`sliding_window_view(a,121)[alist-120]` 无块起点/非负守卫**。实测 run2 数据：train 恰 1 个锚 `i-120<0` → numpy 负索引回卷到**序列末端（test 时段数据）**，该样本 756 维特征含未来信息；train 24 个、val 2 个锚特征窗跨块（主窗 Xw 被 ok 清零但特征窗没有）。test 0 个。影响量级 1/108,586 训练样本，不改变结论，但属真实的未来信息进入训练特征，建议加 `alist-120>=0` 与块内裁剪。
- **[P2] v2:218 mask 形参死代码**：`make_w` 精心构造的块内 ok 掩码传入 forward 后从未使用（L226 `self.enc(t)` 不带 mask）。test 锚 W≥288 全满窗不受影响；train 24/val 2 个早块锚的零填充行参与 attention（未掩码）。
- **[P2] v2 全文无 MPS+DO>0 GUARD**（雷区清单②）。本脚本不喂 attn_mask，雷路径（float mask+DO>0）不触发；但默认 `DEV=mps, DO=0.1`，依赖"经验可跑"，与 trl 家族的 GUARD 纪律不一致。
- **[P2] v2:230 `tch=ft[:,-1/-2]` 无 TEACH 前置断言**：若 RESID≥1 但忘设 TEACH=1，教师列不存在，`tch` 静默抓到别的列（z-scored 特征），地板语义消失、不报错。F2b 正典配置 TEACH=1 不受影响；属于配置地雷。同族：RESID≥1 与 KAPPA=1 并开时 RESID 分支先返回，κ 约束失效（列退化为普通特征），语义未在头部注释声明。
- **[P2] v2:317 WLOSS 把训练目标重加权（h=1 权 3.70×，h=30 权 0.109×）**，与判决口径（30 步均值）不同 objective。头部已披露，非违规，提示选型时注意它可能以损害 h 大步为代价。

### 2. /tmp/v106_loopformer_valpred.py（F 家族包装器）—— 结论：**有问题（P1）**

- 与 f1e 基底 diff 核对：**仅插入 VALPRED 块（L253-278），特征管线逐字一致**——"prep 自建废弹药"的历史教训在本包装器已防住（同一脚本体内前向）。TEACH ridge 重拟合确定性、load_state_dict 形状不匹配即响崩，配置漂移会被拦。
- **[P1] valpred:258-259 + 264-270 `MODEPRED=valpath` 语义错误**：`_tfA = Fva if _MODE=='val' else Fte`、`_anL = AV if _MODE=='val' else A` —— valpath 档实际用 **TEST 锚 + TEST 特征** 前向，却把结果写进 `loop_{TAG}_valpath.npz` **和** `loop_{TAG}_valpred.npz`（mp 由 test 数据算出），并打印 `val_R2=...`（实为 test R²）。失败场景：任何人对已训 TAG 跑 `MODEPRED=valpath`，fuse3 `fam_val()` 消费的 `*_valpred.npz` 就被 test 派生 mp 覆盖。**现实拦截层**：fuse3_final.py:62 的 `assert np.array_equal(a, aval)` 会因锚数 20152≠23793 立即崩，故不会静默入融合；且现存盘上 4 个 valpath 文件锚均=23,793（旧正确路径产物，未被污染，实测核对）。但单独对比 valpred r2 或人工读日志时会被 "val_R2" 标签误导。
- v2_valpred 已修此语义（L287-288 val/valpath 都用 AV/Fva）——**两个包装器对同一 MODEPRED 值行为相反**，运维须知。

### 3. /tmp/v106_loopformer_v2_valpred.py —— 结论：**有问题（P1）**

- 与 v2 主体 diff 核对：仅插入 VALPRED 块（L283-305），特征管线逐字一致。
- **[P1] v2_valpred:285 VALPRED 分支重建模型丢失 KAPPA 覆盖**：`ICDD(..., intg=INTG, ...)`，而训练路径 L308 是 `intg=(1 if KAPPA==1 else INTG), ..., kap=KAPPA`。κ/intg 不改变参数形状 → **load_state_dict 静默成功，但 forward 走直出头而非 κ 积分头**。失败场景：对任何 KAPPA=1 训练跑（C2 消融臂）做 val/test 回收，产出的是另一个头的数字，且与训练日志 val 不符、无任何报错。F 家族包装器无此问题（其基类无 kap）。
- **+0.0026 小偏评估**：包装器与训练脚本逐字 diff 一致（本审查 diff 证明），`predict`/`val_score` 代码同体；现存唯一差异通道是**设备**——训练时 val_score 在 MPS 上算、valpred 默认 CPU 上算，float32 数值漂移 ~1e-3 量级足以解释。对选型的影响：f2b 与 f2b_s1 的 valpred 差仅 0.0013（0.7392 vs 0.7405），**小于设备噪声量级**，凡跨设备混用数字（MPS 训练日志 vs CPU valpred）做的贴身比较都不可靠；同批弹药应在同一设备（建议统一 CPU valpred）上出数再比。
- 其余：TESTGEN 回收分支（L300-304）有 `recovered:true` 披露，口径正确；SNAPK>0 训练的 TAG 用 TESTGEN 回收会产出"单模型"而非"快照集成"口径的 test 弹药（P2 提示，同 TAG 两种产物语义）。

### 4. /tmp/v106_audit2/trl_moe_v1.py —— 结论：**有问题（P0：REALBAL；其余 PASS）**

- **[P0] L243-247 REALBAL 补丁**：见三问 Q1。崩溃型缺陷 + 数学上不进 total loss。
- GUARD 在位（L9-10，类构造前，DO 读法与 L17 一致）；env 开关全部在模型构造前定义（L19-25）；ABL 六开关语义逐一核对：PRIOROFF=先验清零（若并 PRIORLEARN 则从零学起，语义自洽）、MOEOFF=只用 e_lvl、LOOP1=NPASS=1 且 LAM 长度校验（L22-24）、DEEPSUP0=只监督末圈（前两圈经共享 enc 仍有梯度回传，非死圈）、TEACHER0=去地板（自检 L215 有对应文案）、PRIORLEARN=解冻 prior（进 wd=1e-4 组）。默认全关时与历史逐位等价声明与代码相符。
- 特征因果性（L50-103）：rich10/roll/ema/shift/sat 及交互项全部 ≤τ；X487 归一化只用 train 行（L100-101）；教师 ridge 只 fit train、α 固定=1（无 val 重选）。
- 锚：test 直接用官方 TF['anchors']；val=train 官方同规则（base0≥119+aok+split），实测 aval=23,793 与 fuse3 断言一致。
- **[P2] L106/117 训练中打印并存 test 教师 R²**：无选择反馈，仅披露；但训练脚本里出现 test 数字，建议日志层面隔离。
- **[P2] L33 与 v2 L44 的 fastpath 策略不一致**（v1 仅 CPU 禁、v2 全禁）：MPS+DO=0 时 v1/v2 数值可能存在微差。
- **[P2] L165 `anchor_z` 死变量**（cosmetic）。
- windows()/块内清零与 loopformer 同款；val 中块内内距<120 的锚实测 2 个（主窗清零、参与选型，影响可忽略）。

### 5. /tmp/v106_audit2/trl_moe_v2.py —— 结论：**PASS（附 P2 提示）**

- GUARD 在位（L13-14）；V2 三开关在模型构造前定义（L26-27）。
- 默认全关与 v1 逐位等价：diff 核对，除 fastpath 行外训练体一致。
- FEATTOK=1：NTOK=10、prior 垫 10×10（新增行列偏置=0=全连通，不带机理假设）、专家只读前 9 token（L199-203），fembed/lnf 在 v1 已存在 → 无新 RNG 消耗、state_dict 键兼容（声明核实为真）。
- ZLOSS=1（L267-268）：用 `_gate_logits`（softmax 前 logits，L191-192）算 `1e-3*logsumexp²`，**真梯度实现正确**。
- LFB=1（L29-30, 272-275）：每 opt.step 后按硬路由占比 sign 推 lbias（no_grad、披露为无梯度纯均衡）；COEF_BAL 强制清零并把请求值记入 json（COEF_BAL_REQ），互斥处理正确。
- **[P2] L44 对 MPS 也禁 fastpath**（与 v1 策略不一致，见上）；**[P2] L264 l_bal 恒 float()**——与历史一致的无梯度哑雷是**有意保留**（注释明示），不是回归。

### 6. /tmp/v106_loopformer.py（F 家族原版）—— 结论：**PASS（历史 bug 已定位，本副本保留 bug 属预期）**

- L185-186（原版）RESID=1 线性臂缺 `rscale` 而 forward L208 引用 `self.rscale` → AttributeError，与已知记录一致。f1e 是其修复副本（见 §7）。
- 其余与 f1e 逐字一致（diff 全量核对，唯一差异即 rscale 行）。
- **[P2] L203 注释 "教师z单位mt(RESID=1时该列未z-score)" 表述错误**：L158 在 RESID 真值时教师列已 `/sd`（z 单位），代码自洽、注释误导（三处脚本同款注释，v2:230 同）。

### 7. /tmp/v106_loopformer_f1e.py —— 结论：**PASS**

- diff 实证：f1e = 原版 + **恰好一行**（L186 `self.rscale=nn.Parameter(torch.tensor(1.0))`）。`nn.Parameter(torch.tensor(1.0))` 不消耗 RNG，模块创建顺序未动 → **"只加 rscale 不动 RNG 路径" 声明成立**。
- RESID 分支（L203-210）：RESID=0 跳过、1 线性臂（零初始化 rhead + rscale=1 → ep0=教师斜坡）、KAN 臂 rscale=0.1 缩放门；与生产 F2b（L3M0R1, KANH=1）路径吻合。

### 8. /tmp/v106_fuse3_final.py —— 结论：**PASS（附 P2 披露提示）**

- 权重选择只用 val：网格搜索（L104-111）只在 Mv（LoRA val2k 2000 共同锚子集）上；旗舰家族池按 **val** 择优（L88）；test 只评一次（L116-120）。
- 锚映射（历史 23793/22909 bug 防住）：L18 断言 20152/23793；E1b val/test 形状断言+test 内容断言（0.7385±0.01，实测复算 0.7385 精确命中）；LoRA test 排序+searchsorted+断言（L46-51，实测集合一致）；LoRA val2k ⊆ aval 且有序（实测）；fam_val 断言 valpred 锚序==aval（L62）。已复核 `fuse3_headline.npz` 复算 R²=0.76615 与 json 一致。
- 陷阱重检在位（L112-113 `TRAP=w[0]>0.999`），现存 w=[0.04,0.16,0.80] 未触发。
- headline npz `pred=mpF3`：1 维 mp（30 步均值口径），非轨迹（实测 shape=(20152,)）。
- **[P2] L31/L169 `AUD.rstrip("audit2")` 字符剥除式路径构造**：靠 "audit2" 各字符恰好可全剥才落到 `/tmp/v106_audit3/...`（实测目标文件存在、路径正确）。这是 `{ns}` 格式化残留的同类异物——当前惰性有效，但属脆弱写法；L169 `... if False else ...` 为死分支残留（条件表达式不会求值死支，无害）。建议后续用 os.path.dirname 重写。
- **[P2] L86 候选池把全部家族的 test R² 在选权运行中打印并存 json**：选择本身按 val，无违规；属"test 数字可见"的披露面，建议 json 里显式声明池内 test 数字仅为披露。
- **[P2] 成员 recovered 状态未传递**：现存 f2b-ens 实际含 1 个 testgen 回收种子（f2b_s1 recovered=True, test 0.7224），fuse3 json 只记 n_seeds/tags，未传播 recovered 标志。

### 9. /tmp/v106_fuse3_pure.py —— 结论：**PASS**

- 纯化协议实现正确（L99-115）：按块 ID 排序取前半块选权（块级切分，无锚跨半泄漏）、后半块只验稳不回选；**headline 权重仍用全部 2000 锚重选**（L118-127），pure 结果仅作稳定性诊断进 json（`pure_protocol` 字段）——协议定位诚实。
- K=100 重复定义（L100 注释已自认无害）；calibrate 与 final 相同（守卫正确，见 Q2）；其余与 final 逐字同。

### 10. /tmp/v106_fam_ens_sig.py —— 结论：**PASS**

- **blkCI 分母修复正确**：L31 `out=(bmean[picks]*bw[picks]).sum(1)/bw[picks].sum(1)`——分子分母均带 `axis=1`，形状实测 (nb,) 全有限。块内均值×块权重的聚类自助（ratio 估计量），实现正确。fuse3_final.py:138 / fuse3_pure.py:155 同款 `.sum(1)` 同样正确（雷区清单①三处全部核实修复到位）。
- iid CI 标准实现；集成=成员轨迹均值再取 mp（L53，与 mp 线性等价）；vs E1b/LoRA 配对差基于同一 d=MSE_F−MSE_base，锚序断言在位（L38,51）。
- **[P2] L25 `bd` 字典建而未用；rng=default_rng(0) 跨多次 CI 调用连续消耗**（各 CI 间不再独立，方差估计无偏性不受影响，仅可复现性表述上应注明）。

### 11. /tmp/v106_dlinear.py —— 结论：**PASS**

- 评估锚=官方 TF['anchors'] 直接加载（20,152），L84 显式断言右边界 `max(anchor)+HOR<=N-1`（三处训练脚本中唯一带此断言的，实测恰好闭合）。
- mt 直出口径正确：MODE=mt 时 `Yn=Yn.mean(1)`、`H_OUT=1`、`o_fit=o[:,0,:]` 防 (B,B) 广播（L166-167 注释与实现一致）；mp_of 反归一化链（×sdf→H/C 均值→×sd_pv）量纲自洽；DIV=0/1 两种实例 norm 输出端重接口径一致。
- 归一化铁律自检在位（L39-41 实测差 7e-6）；块内起点保护照抄 windows()；SUB/VSUB 冒烟强制 OUT=/tmp。
- L218 `plv if MODE=='path' else mpt.numpy()` 安全（条件表达式短路，mt 模式不会触发 plv 未定义）。

### 12. /tmp/v106_timesfm_wide52.py —— 结论：**PASS（Q3 判定：无泄漏；附 P2 地雷）**

- cov-policy 语义见 Q3：两档均 `past_only_covariates` + 切片 `[i-w+1, i+1]`（≤τ），`past_future_covariates=None`。**'all' 不喂未来协变量，52test 不是 oracle 泄漏跑**；其风险是 9 路 NaN 通道致输出污染（L167 assert finite 大概率响崩），以及下条命名地雷。
- **[P2] L161-168：policy='all' 的产物名与 valid 档共用正典名 `timesfm3_wide52_{mode}.npz`**（tag 加 `_valid` 仅用于断点前缀；最终 savez 文件名只含 mode+suffix，policy 只在 npz 属性/json 里）。当前正典产物不存在（实测仅 smoke），地雷未触发；若未来跑 all 档且输出碰巧有限，会以正典名落盘 52 通道跑。建议 all 档强制 suffix。
- 锚自检（L55-71）集合级+W 级双重断言，两 split 实测全一致（22,909 / 20,152）；W≥288 块内窗口推导无误（`i-w+1` 恒 ≥ 块起点）；score() truth 不入模型；断点续跑 prefix 锚一致校验（L120）且不同 policy 不同 tag（L161-162 防混用）。
- 43 通道干净版=52 列−PV−9 路 bad（实测 bad 恰 9）；BASE_COV 4 路 ⊆ 前缀阶梯（L197）。

---

## 全部发现汇总（按 severity 排序）

| # | Sev | 文件:行 | 一句话 | 失败场景 |
|---|-----|---------|--------|----------|
| 1 | **P0** | trl_moe_v1.py:243-247 | REALBAL 补丁坏：L245 用未定义的 fit_loss（首 batch NameError 崩溃，已复现）；即使不崩也被 L246 重赋值丢弃，且 REALBAL=1 时 l_bal=0.0，均衡项永不进 total loss | 任何 REALBAL=1 跑无法产出结果；若台账出现 "REALBAL=1 有梯度" 结果则来源不可溯、数字不可信 |
| 2 | **P1** | v106_loopformer_v2_valpred.py:285 | VALPRED 重建模型丢 KAPPA 覆盖（intg=INTG 而非 `(1 if KAPPA==1 else INTG)`，且未传 kap） | 对 KAPPA=1 ckpt 做弹药回收：load_state_dict 静默成功但 forward 走直出头，产出的 val/test 弹药是另一个头的数字，无任何报错 |
| 3 | **P1** | v106_loopformer_valpred.py:258-270 | MODEPRED=valpath 用 TEST 锚/特征前向，却写入 `*_valpred.npz`（fuse3 fam_val 的输入文件）与 `*_valpath.npz`，打印 "val_R2"（实为 test R²）；v2_valpred:287-288 行为相反 | 误跑 valpath → 家族 val 弹药被 test 派生 mp 覆盖；fuse3 锚断言（62）会拦截、现存 4 个 valpath 文件实测未被污染，但日志/人工比对会被标签误导 |
| 4 | P2 | v106_loopformer_v2.py:85,146 | build_feats/RICH10 无非负与块起点守卫：1 个 train 锚负索引回卷到序列末端（未来数据进训练特征）；train 24/val 2 锚特征窗跨块（主窗有 ok 清零、特征窗没有） | 影响量级 1/108,586，不改变结论；test 0 个、弹药干净 |
| 5 | P2 | v106_loopformer_v2.py:218（f1e:192/valpred:192 同） | forward 的 mask 形参死代码：make_w 的块内 ok 掩码构造后从未被 attention 使用 | test 不受影响（W≥288 满窗）；train 24/val 2 个早块锚的零填充行未掩码参与 attention |
| 6 | P2 | v106_loopformer_v2.py 全文（valpred 两份同） | 无 MPS+DO>0 GUARD（默认 DEV=mps, DO=0.1） | 本族不喂 attn_mask，float-mask 雷不触发；但与 trl 家族 GUARD 纪律不一致，属 checklist 缺项 |
| 7 | P2 | v106_loopformer_v2.py:230（f1e:204, valpred:204 同） | RESID≥1 无 TEACH 前置断言；KAPPA=1+RESID≥1 时 RESID 分支先返回、κ 约束失效（列退化普通特征） | 忘设 TEACH=1 时教师列静默错抓 z-scored 特征，地板语义消失且不报错 |
| 8 | P2 | fuse3_final.py:31,169 / fuse3_pure.py:31,187 | `AUD.rstrip("audit2")` 字符剥除式路径 + `if False else` 死分支残留（{ns} 残留同类异物） | 当前惰性正确（目标文件实测存在）；AUD 改名即断（响崩），脆弱写法 |
| 9 | P2 | fuse3_final.py:158-160/167 / fuse3_pure.py:175-177/185 | calibrate 为因果在线校准（守卫正确），但披露文案未明说"在线自适应、块内前 20 锚不校准" | 对照行若不注明口径，易被读者误读为 oracle 数字 |
| 10 | P2 | trl_moe_v1.py:33 vs trl_moe_v2.py:44 | fastpath 禁用策略不一致（v1 仅 CPU 禁、v2 全禁） | MPS+DO=0 时 v1/v2 数值可能有微差；跨脚本贴身比较需注明 |
| 11 | P2 | trl_moe_v1.py:106/118 | 训练脚本打印并存储 test 教师 R² | 无选择反馈、仅披露；训练日志中出现 test 数字不利于隔离 |
| 12 | P2 | timesfm_wide52.py:161-168 | policy='all' 与 valid 档共用正典产物名（policy 只在 npz 属性/json） | 未来跑 all 档且输出碰巧有限 → 以 `timesfm3_wide52_test.npz` 正典名落盘 52 通道跑 |
| 13 | P2 | v106_loopformer_v2.py:216-217,317 | WLOSS 训练目标重加权（h=1 权 3.70×、h=30 权 0.109×），与判决口径（30 步均值）非同一 objective | 已在头部披露，非违规；贴身选型时注意其对 h30 的牺牲 |
| 14 | P2 | v106_loopformer.py:203 / f1e:204 / v2:230 | "教师列未z-score"注释与代码不符（RESID 真值时已 /sd） | 误导后续维护者，代码本身自洽 |
| 15 | P2 | v106_loopformer_v2_valpred.py:300-305 | SNAPK>0 的 TAG 走 TESTGEN 回收会产出"单模型"口径 test 弹药（训练本体产出的是快照集成口径） | 同 TAG 两种产物语义，回收 json 有 recovered 披露但未注明口径差异 |
| 16 | P2 | v106_fam_ens_sig.py:25 + rng 复用 | `bd` 建而未用；default_rng(0) 跨 CI 调用连续消耗 | 纯外观/可复现性表述 |
| 17 | P2 | fuse3_final.py:86,164 | 池内各家族 test R² 在选权运行中打印/存 json；成员 recovered 标志未传播（现存 f2b-ens 含 1 个回收种子 f2b_s1） | 选择按 val 无违规；披露面建议补 recovered 标志 |

**核验通过、无需整改的关键项**（均有数值复核）：三脚本 blkCI `.sum(axis=1)` 修复正确；v2/f1e/valpred 锚与官方 20,152 逐位一致且右边界闭合；mu/sd 与 train-only 差 7.1e-6；特征窗右端对齐 τ、教师斜坡 wcum[29]=1.0、教师/κ 列量纲自洽；fuse3 headline npz 是 mp 口径且复算 0.76615；LoRA/E1b 基线复算 0.7161/0.7385 精确命中；tf52 两 split 锚集合+W 一致、协变量仅过去；f1e 对原版仅 +1 行且不耗 RNG；v2 默认路径与原版逐位一致；trl ABL 开关语义与默认路径历史等价声明成立；fuse3 pure 块切半实现正确。

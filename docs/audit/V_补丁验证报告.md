# V 补丁验证报告（C-agent 对抗式验证，1130）

验证人：V（补丁验证员）。验证对象：
- 补丁1 = `/tmp/v106_audit2/trl_moe_v1.py` 的 REALBAL 块（对照原版备份 `/tmp/v106_audit2/trl_moe_v1.py.orig_1130prealbalfix`，md5 16426c86…/6532ca6a…）
- 补丁2 = `/tmp/v106_loopformer_v2_valpred.py` L285 的 KAPPA 覆盖（对照 `/tmp/v106_loopformer_v2.py` L285）

环境纪律：全部 `/Users/c/V106_venv/bin/python -I`、`DEV=cpu`、`nice -n 10`；未触碰 MPS（主链 PID 5501 独占中）；未改动两脚本本体；所有产物写 `/tmp/v106_audit_final/V_work/`（脚本副本仅改输出目录 4 行，diff 已核）；未 kill 任何进程。

---

## 0. 静态核查（读代码，先于跑数）

### 0.1 补丁1 diff 与声明逐字一致
`diff orig_1130prealbalfix trl_moe_v1.py` 仅一处 hunk（L243-253 区域）：
- 原（坏补丁，1130 之前的生产态）：
  - L243 `l_bal = float(_bal_t.detach()) if not REALBAL=='1' else 0.0`
  - L244-245 `if REALBAL=='1': fit_loss = fit_loss + COEF_BAL*_bal_t` ← **fit_loss 在 L246 才定义 → REALBAL=1 时第一训练 batch 必 NameError**（A2 路 P0-1 判决的机理，静态复核确认）
  - 且即便调序，L246 的 `fit_loss = …` 重赋值会**丢弃**均衡项，`l_bal=0.0` → `loss = fit_loss + 0`（三重哑雷：NameError / 项被覆盖 / 系数乘 0）
- 新（patched）：fit_loss 先算（L243）；REALBAL=1 → `l_bal=_bal_t`（真张量）+ `loss = fit_loss + COEF_BAL*_bal_t`；否则 `l_bal=float(_bal_t.detach())`、`loss = fit_loss + COEF_BAL*l_bal`（历史原样）；L253 `tot_bal += float(l_bal)`（两态兼容）。
- 唯一残留瑕疵（不阻塞）：REALBAL=1 时 `float(l_bal)`（L253）与 `float(loss)` 一样会对 requires_grad 张量转标量，每 batch 触发一条 UserWarning——纯噪音，无数值影响（orig 的 `float(loss)/float(fit_loss)` 本就同源警告）。
- 全文 grep：REALBAL/l_bal/_bal_t 触点仅此一块，补丁自包含，无第二处引用面。

### 0.2 补丁2：valpred 与训练脚本逐行同源
`diff /tmp/v106_loopformer_v2.py /tmp/v106_loopformer_v2_valpred.py` **只有一个 hunk**（`282a283,305` = 插入 VALPRED 块），即 valpred 的数据管线/特征构建/κ 列代码与训练脚本逐字节相同。
- e) ICDD 构造行（剥缩进与注释后）**逐字一致**：valpred L285 `_m=ICDD(...)` vs 训练 L285 `model=ICDD(...)`，参数串完全相同：
  `(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,DO=DO,useF=NFEAT>0,intg=(1 if KAPPA==1 else INTG),loophead=LOOPHEAD,loops=LOOPN,moe=MOE,resid=RESID,kap=KAPPA)` → **e) PASS**
- 任务书笔误更正：训练脚本模型构造行在 **L285**（非任务书所写 L308；L308 是 valpred 文件内训练段构造行的行号，即训练文件 L285 + 23 行插入偏移）。
- 修复机理（读 forward 确认）：本模型 RESID=1 时 forward 在 `if self.resid>=1:` 提前 return，`intg` 分支是死代码；`kap` 的**唯一**数值作用是教师列选择 `tch = ft[:,-2] if self.kap else ft[:,-1]`。KAPPA=1 时 ft 尾列=κ（0.157~0.227，未标准化），倒数第二列才是教师 → 旧路径（丢 kap）会把 **κ 当教师斜坡斜率**用，且 state_dict 无 kap/intg 键 → **load 静默成功、数字错**。"静默" 恰恰需要 KAPPA=1 在 env 里（κ 列已拼入、254 维对得上）；若真不设 KAPPA，则 NFEAT=253 vs ckpt fembed 254 → load **大声**报 size mismatch（见 f-C 对照）。

### 0.3 ⚠️ 任务书 f) 环境 vs 生产真实调用面
f2k 训练真实 env 在 `/tmp/v106_lp26_queue26_draft.sh:19`：
`TAG=f2k DATA=/tmp/v106_run3c_data.npz MOL=1 INTG=0 KAPPA=1 **LOOPN=3 MOE=0 RESID=1** FEATSET=all126 TEACH=1 MTAUX=0.0 DEV=mps LR=3e-4 PAT=6 EPMAX=40 LOOK=120 WD=1e-4`
任务书给的 f) env **漏了 `LOOPN=3` 与 `RESID=1`**（主链产物模型串 `LoopFormer(L3M0R1)` 即 L3=LOOPN=3、R1=RESID=1）。若按任务书原 env 跑：构造 LOOPN=1/RESID=0 模型 → ckpt 里 rhead/rscale 成 unexpected keys → load_state_dict 直接报错。**实跑按生产真实 env（补上 LOOPN=3 RESID=1）**，此偏差已如实记录。其余参数与任务书一致。

### 0.4 判据可比性核验
训练脚本 `val_score()` 与 VALPRED 块 `_r2` **同公式**：逐锚 Δy30 均值的 pooled R²，`predict(bs=1024)`、同一 AV/Fva、eval+no_grad → f) 的 0.7115±0.01 判据带直接可比。
f2k 主链锚（`/tmp/v106_master_1129.log` f2k 段）：best_val_mean **0.7115**@ep8，test mean_dy30_R2 **0.71649**；判据带 = **[0.7015, 0.7215]**。
实跑前管线复现校验（A 跑 stdout）：锚点 train 108586 / val 23793 / test 20152、特征 252 维、TEACH val=0.6995、chord_ref=0.598m、κ∈[0.1568,0.2269]、特征维度 254——**与主链 f2k 段日志逐项全等**。

---

## 1. 补丁1 实跑验证（SEED=0 DEV=cpu DO=0，均 `/tmp/v106_audit_final/V_work/trl_runs/`）

### [before] 原版 + REALBAL=1（`V_work/trl_moe_v1_o.py`＝orig 逐字节副本，仅改输出目录）
```
Traceback ... File ".../trl_moe_v1_o.py", line 245, in <module>
    fit_loss = fit_loss + COEF_BAL * _bal_t
               ^^^^^^^^
NameError: name 'fit_loss' is not defined     VORIGREALBAL_EXIT=1
```
第一训练 batch 即崩（自检/建窗口都正常走到）。**实证确认坏补丁的 NameError 雷；q28 两臂若未修，会双双秒崩而队列脚本照样写 `q28收工`（fail-open，A2 P0-1 判决成立）。**

### a) 默认路径平位（orig vs patched，SEED=0 DEV=cpu DO=0 EPMAX=1，全量 108586 训练行，比先例更严格——先例只用 15513 行子采样）
- stdout ep1 行**逐字符相同**：`ep1 fit=0.0145 bal=1.10 逐圈val=[0.7126, 0.713, 0.7134] 熵=0.97ln3 gate=[0.215, 0.391, 0.394] |pred|max=0.75 w={'e_int': 0.089, 'e_lvl': 0.245, 'e_ramp': 0.026, 'alpha': 0.198} ★`
- `★vparity_o best_val=0.7134@ep1 逐圈test=[0.7393, 0.7396, 0.7399] TEST=0.7399` ≡ `★vparity_p best_val=0.7134@ep1 …TEST=0.7399`
- json `test_final` 双方 = **0.7398686**（|Δ|=0）；`best_val` = **0.7134151**（|Δ|=0）；hist ep1 全字段相同
- **pred 数组 bitwise 相等：np.array_equal=True，max|Δ|=0.000e+00，0/20152 个元素不同**
- 判定：**a) PASS（严格 bitwise，无 CPU 非确定性）**。默认路径补丁零扰动，与 v12/trl512 历史可比性保持。
- 任务书笔误备注：trl json 的分数键叫 `test_final`（无 `mean_dy30_R2` 键，那是 loopformer 的键名）。
- 顺带发现（两跑同现、非补丁引入）：hist 里 `fit/bal` 的分母用了 `i+1`，而 hist.append 在 **val 前向循环之后**执行——`i` 是 val 循环最后一个 batch 起点（22528）而非训练批计数 → hist 数值偏小 ~2 个量级（0.00014 vs stdout 0.0145）。o/p 完全一致，纯记账瑕疵（陈旧循环变量），建议上游另开票。

### b) REALBAL=1 冒烟（patched，COEF_BAL=0.01）
- **不 NameError**：ep1 正常走完，`VREALBAL_EXIT=0`，产物三件套齐全
- `ep1 fit=0.0145 bal=1.00 逐圈val=[0.7127, 0.7132, 0.7137] 熵=1.00ln3 gate=[0.333, 0.333, 0.333] |pred|max=0.75 w={'e_int': 0.076, 'e_lvl': 0.246, 'e_ramp': 0.027, 'alpha': 0.228} ★`
- hist bal=1.00（非零、有限）；loss 有限（val/test 全有限，无 NaN）
- `★vrealbal best_val=0.7137@ep1 逐圈test=[0.7346, 0.735, 0.7354] TEST=0.7354`
- 判定：**b) PASS**
- ⚠️ 值得记录的现象：REALBAL=1 时 ep1 末 gate≈均匀（[0.333,0.333,0.333]、熵=1.00ln3），而默认路径 gate=[0.215,0.391,0.394]——均衡项把门控钉在均匀附近（bal=1.00 即均匀点），专家权重仍与默认路径分歧（e_int 0.076 vs 0.089）→ 轨迹确实被改变。这正是均衡项的预期行为方向，但**0.001/0.01 两档对门控分化（熵）的压制强度差多少，q28 收工后要专门看熵列**，别只看 test。
- ckpt 级印证（probe_gate.py，读 `gate.2.weight` 行范数/偏置）：vparity_p=[0.2378, 0.2295, 0.2363]（门控真学动了）；vrealbal=[0.0053, 0.0019, 0.0036]、bias≈3e-4（门控几乎没动）；vrealbal0=[0.23776619…, …] 与 vparity_p **逐位相同** → c 的 COEF_BAL=0 路径＝默认路径（参数级亦等）。

### c) 梯度进入证明（REALBAL=1，COEF_BAL=0.01 vs 0.0）
| | vrealbal (0.01) | vrealbal0 (0.0) |
|---|---|---|
| ep1 stdout fit | 0.0145 | 0.0145（相同，fit 不含 bal ✓） |
| bal 列 | **1.00** | 1.10（不同 ✓） |
| gate 末态 | [0.333,0.333,0.333] | [0.215,0.391,0.394] |
| best_val / TEST | 0.7137 / 0.7354354 | 0.7134 / 0.7398686 |
- **pred bitwise_equal=False，max|ΔP|=5.623e-02，20152/20152 全部元素不同**；|Δtest_final|=4.433e-03 → **COEF_BAL·_bal_t 确实进了梯度路径（P0 判据满足）**
- 交叉验证 x)：vparity_p（默认 COEF_BAL=0.001 float 加法）vs vrealbal0（REALBAL=1, COEF_BAL=0.0）pred **bitwise 相等** → 默认路径确是无梯度 no-op，REALBAL=1 且系数 0 时严格退化为历史路径（补丁的向后兼容声明成立）。
- 判定：**c) PASS**（任务书预期形态"fit 同、bal/pred 异"逐项兑现）。

### d) q28 实际调用面 CPU 冒烟（TAG=trlrealbal_0.001 的 env，DEV 换 cpu，SEED=0/默认，D=256 DO=0 REALBAL=1 COEF_BAL=0.001；EPMAX=1 而非生产 30，注明）
- `ep1 fit=0.0145 bal=1.00 … gate=[0.333,0.333,0.333] ★ (82s)`；`★vq28cpu_0.001 best_val=0.7138@ep1 TEST=0.7354808`；exit 0，产物三件套齐全，pred 全有限
- 判定：**d) PASS**——q28 两臂的完整调用面（env 解析→REALBAL 分支→产物落盘）在 CPU 上端到端走通，无需降级 harness。
- ⚠️ 给监督者的前瞻信号：0.001（d）与 0.01（b）的 ep1 差异极小（TEST 0.7354808 vs 0.7354354，Δ≈4.5e-5；gate 同为均匀、bal 同为 1.00）——q28 两档系数的"扫描"剂量响应可能很弱（均衡项在两档都足以把门控钉死在均匀），收工后两臂数字可能近乎重复；这不影响补丁正确性，但影响对扫描结果的解读。另注：生产臂 DEV=mps（30 epochs）与本次 CPU 单 epoch 数值口径不同，不可直接对比，仅验证逻辑通路。

## 2. 补丁2 实跑验证

### f) KAPPA=1 修复实跑（生产真实 env + DEV=cpu + OUTDIR=V_work，ckpt=`V_work/loop_f2k.pt`＝产品目录逐字节副本）
三变体（A=patched 脚本 KAPPA=1；B=回退旧构造行副本 KAPPA=1；C=patched 脚本不设 KAPPA）：

| 变体 | 脚本 | 结果 | exit |
|---|---|---|---|
| **A 修复版** | `/tmp/v106_loopformer_v2_valpred.py`（本体，仅 OUTDIR env） | **`VALPRED f2k val_R2=0.7113`** | 0 |
| B 旧路径 | `V_work/v2_valpred_oldpath.py`（仅 L285 回退为 `intg=INTG`、去 kap） | **`VALPRED f2k val_R2=-2.0289`**（静默错误头数字，直出头量级） | 0 |
| C 不设 KAPPA | 同 A | **RuntimeError: size mismatch for fembed.weight [512,254] vs [512,253]**（响亮失败，无产物） | 1 |

**f 判据：0.7113 ∈ [0.7015, 0.7215] PASS**——与主链 f2k best_val 0.7115 仅差 0.0002（CPU vs MPS 数值漂移量级），证明 patched L285 构造与训练态逐字对齐后重算 val 成立。产物 `V_work/loop_f2k_valpred_PATCHED.npz`（mp/anchors/r2，anchors=23793 全量 val；CPU 产出口径）。

### g) f2k 弹药落盘
- `V_work/loop_f2k_valpred_PATCHED.npz`：f2k **val** meanΔy30 R² = **0.7113**（n=23793，CPU 口径，DEV=cpu 全量锚点重算；与 MPS 训练期 val 0.7115 差 0.0002）。
- 这是 f2k 弹药第一次落盘（产品目录此前只有 loop_f2k.pt/.npz/_结果.json 训练产物，无 valpred）。

### 补丁2 必要性对照（B/C 的解读）
- **B 与 A 唯一差异 = L285 回退**（`intg=INTG`、无 `kap=KAPPA`）：**load 静默成功（exit 0、无任何警告）但 val R² = -2.0289**——旧构造把 ft 尾列 κ（0.157~0.227）当教师斜坡斜率（`tch=ft[:,-1]`），修复前任何人在 KAPPA=1 env 下跑 valpred/testgen 都会静默拿到这种直出头数字。**A 路 P1 判决（"load 静默成功但 forward 走错头"）实证成立，补丁必要性成立。**
- **C 细化学（对任务书 f) 对照项措辞的证伪）**：任务书说"不设 KAPPA 时（旧路径）静默产出错误头数字"——**不成立**。不设 KAPPA 时特征只有 253 维（κ 列不拼），fembed 253 vs ckpt 254 → `load_state_dict` **大声** RuntimeError（C，exit 1，无产物）。"静默"错数字只发生在 **KAPPA=1 已设但构造行丢 kap** 的组合（即 B＝历史生产态真实风险面）。A 路判决原文（"原丢 kap→load 静默成功但 forward 走错头"）本身正确，任务书转述时把触发条件写偏了。

## 3. 结论

| 验证步 | 结果 | 关键证据 |
|---|---|---|
| a) 默认路径平位 | **PASS** | pred bitwise 相等（0/20152 差异，max\|Δ\|=0），test_final/best_val/hist/ep1 stdout 全等 |
| b) REALBAL=1 冒烟 | **PASS** | 无 NameError，bal=1.00 非零有限，loss/val/test 全有限 |
| c) 梯度进入 | **PASS** | 0.01 vs 0.0 pred 20152/20152 全不同（max\|ΔP\|=5.6e-2）；x) 默认 vs REALBAL=0 逐位相同 |
| d) q28 调用面 (CPU) | **PASS** | 完整 env 端到端跑通，产物齐全有限（EPMAX=1 注明） |
| [before] 原态实证 | 补丁必要性成立 | orig+REALBAL=1 首个训练 batch `NameError: fit_loss`（L245），exit 1 无产物 |
| e) ICDD 行 diff | **PASS** | valpred L285 与训练 L285 参数串逐字一致（valpred 文件＝训练文件＋VALPRED 块单一插入） |
| f) KAPPA=1 实战 | **PASS** | val_R2=**0.7113** ∈ [0.7015,0.7215]（主链 0.7115−0.0002） |
| f-B) 旧路径对照 | 静默错误实证 | 同 ckpt 同 env val_R2=**-2.0289**，exit 0 无任何告警 |
| f-C) 不设 KAPPA | 任务书措辞证伪 | 响亮 RuntimeError（fembed 253 vs 254），并非"静默错数字"；静默错只在 KAPPA=1＋丢 kap 组合 |
| g) f2k 弹药落盘 | 完成 | `V_work/loop_f2k_valpred_PATCHED.npz`（n=23793，CPU 口径） |

### 最终判决行

**REALBAL 补丁 可上链**——默认路径与原版逐位相同（严格 bitwise，全量 108586 行比先例更严），REALBAL=1 无 NameError、bal 有限非零、COEF_BAL·_bal_t 经 20152/20152 全元素 pred 差异实证进梯度；原版坏补丁的 NameError 已实证（q28 原样点火必两臂全崩）。附带两条给 q28 的解读提示：①两档系数 ep1 差异仅 ~4.5e-5、门控均被钉在均匀，扫描剂量响应可能很弱；②REALBAL=1 改变训练体制（gate 近零、熵 1.00ln3），与历史 run 不可混表。

**v2_valpred KAPPA 补丁 有效**——与训练脚本构造行逐字对齐（e），同 ckpt 重算 val R²=0.7113 落主链 0.7115±0.0002；旧构造行实证静默产出 -2.0289（错头数字、exit 0），修复必要性成立。任务书"不设 KAPPA 静默错数字"的表述被证伪（该变体响亮报 fembed 尺寸错），A 路原判决（KAPPA=1＋丢 kap 才静默）正确。

### 验证环境与产物清单（全部在 V_work，产品目录零写入）
- 脚本副本：`trl_moe_v1_o.py`（orig＋输出目录 4 行改动）、`trl_moe_v1_p.py`（patched＋同 4 行）、`v2_valpred_oldpath.py`（仅 L285 回退）——diff 已核，其余逐字节同源
- 产物：`trl_runs/{vparity_o,vparity_p,vrealbal,vrealbal0,vq28cpu_0.001}.{pt,_pred.npy,_结果.json}`、`loop_f2k_valpred_PATCHED.npz`、`loop_f2k_valpred_OLDPATH.npz`
- 日志：`vparity.log`、`realbal.log`、`valpred.log`；比对脚本 `compare_v1.py`、`probe_gate.py`
- 纪律：全程 `/Users/c/V106_venv/bin/python -I`＋`nice -n 10`＋`DEV=cpu`；MPS 未触碰（主链独占未受扰）；未 kill 进程；两脚本本体 md5 验后未变


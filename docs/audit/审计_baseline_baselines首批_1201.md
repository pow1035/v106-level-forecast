# 审计行 · baseline_baselines 首批（2026-12-01，Mac 审计站）

- 对象：`baseline_baselines/results/` DLinear×4 / LSTM×4 / iTransformer×4 / PatchTST×3（npz+json，作者 ccxinyi1，commit 97dae0a~79b6dc7）
- 方法：`scripts/audit_incoming.py` 从原始 mp 逐位复算；锚=官方 20,152 `np.array_equal`；R²/RMSE 独立重算对照 json
- 环境：`/Users/c/V106_venv/bin/python -I`，CPU

## 一、逐位复算：15/15 PASS

全部 `anchors_ok=true`（与官方逐位相等），json_R2 diff ≤ 4.9e-8（float32 存储舍入级）。审计器判定 0 FAIL。

| 模型 | 4种子均值±std (ddof=0) | 逐种子 | json 一致 |
|---|---|---|---|
| DLinear | **0.3127±0.0013** | 0.3137/0.3126/0.3140/0.3106 | ✓ |
| LSTM | **0.4578±0.0212** | 0.4287/0.4477/0.4714/0.4835 | ✓ |
| iTransformer | **0.5229±0.0061** | 0.5145/0.5251/0.5313/0.5207 | ✓ |
| PatchTST | **0.3976±0.0051**（3种子） | 0.4011/0.4013/0.3904 | ✓ |

声称数字全部复现，**可引用**。RMSE 同口径复算一并 PASS。

## 二、代码审查结论（common.py / harness.py / run_baseline.py / vendor/）

**协议合规项（全部核实）**：官方锚 assert（20,152 + 定义复验 split2&w≥288）；train-only mu/sd（禁重算）；train/val 锚 108,586/23,793 assert；**仅PV损失**（loss 只打 PV 通道输出，与 Mac 口径一致）；mp=(z→level−pv[τ]).mean(1) 口径正确；早停只用 val R²；测试只评一次；4种子（PatchTST 3种子）。

**关键澄清（审计曾立案、已解除）**：`run_baseline.py:66 use_norm=0` 曾疑为"关闭窗归一化"——实查 vendor 副本已删 `use_norm` 开关、归一化**无条件执行**（iTransformer.py:52-55 / PatchTST.py:84-88 means/stdev 硬编码），该参数是死参数。**"窗归一化永远开着"属实**。建议删掉 `use_norm=0` 防后来人误读。

**配置与 HANDOFF §5.1 钉死项的偏差（iT 行）**：钉死=LOOK120/仅PV损失/窗归一/**lr 3e-4/d512/全通道**；实跑=lr 1e-4+type1 折半 / d128 / **7通道**（前四项中前三个合规）。**iT 0.5229 vs Mac 探索版 0.5636 的 −0.041 缺口主因=通道集（7 vs ~21）+ 容量/lr 配置**，非协议违规（TSLib 官方脚本默认有出处）。裁决：**TSLib 官方配置行合法可引用**，但论文并排 Mac 0.5636 时必须标"加强配置参照"；若要与 Mac 行同基准，需按钉死配置补跑一版。

**通道集披露**：`[PV, SV, MV, FT1040, FIC1009, FT1037, TIC1285]`（7条，外生负荷4条；无 dev/u/devI 派生）。DLinear/LSTM/iT/PatchTST 四族同输入。

**PatchTST 低于 LSTM（0.3976<0.4578）**：TSLib 官方小配置（d_model16/e3/patch16-stride8），如实报，不作解释性上调。

## 三、待办（给 Windows）

1. **DLinear 主行（标准协议版）仍欠**：单PV、mt直出、减窗均值重接，3种子——已跑的 0.3127 留作"官方直跑"披露行
2. json 补披露字段：`lr/lradj/窗口归一化有无/loss_mode/amp精度（bf16）/epoch 数`（channels/look/hor 已有）
3. 卫生：`results_smoke/` 与 `__pycache__/` 混入正推目录——移出或 gitignore
4. 队列余量：transformer/informer/ridge 正式版、patchtst_s3、GRU（Mac 那行是 ep1 截断，正好补完整）

## 四、与 Mac 探索版对照（供论文定稿选数）

| 行 | Windows 正式（本次） | Mac 探索版 | 关系 |
|---|---|---|---|
| DLinear 官方直跑 | **0.3127±0.0013** | — | 新行 |
| DLinear 标准协议 | 待跑 | 0.4616/0.4383（2种子） | 主行待 Windows 3种子 |
| LSTM | **0.4578±0.0212** | —（同族 GRU 0.4880, ep1截断） | 新行 |
| iTransformer（TSLib官方配置） | **0.5229±0.0061** | 0.5636（加强配置） | 双报，注明配置 |
| PatchTST | **0.3976±0.0051** | — | 新行 |

—— Mac 审计站，2026-12-01

## 附记（同日 16:2x 补审）
- patchtst_s3 到货即审：**PASS**（锚逐位、json diff 2.6e-8，R²=0.4001）→ PatchTST 升为 4 种子完整：**0.3982±0.0045**（0.4011/0.4013/0.3904/0.4001）。审计累计 16/16 PASS。

## 第二轮审计（同日 20:4x，tuned 批次）：21 件全 PASS（累计 37/37）

**流程核实（代码审查）**：`--tune` 模式 test 零接触（只看 val，ckpt 存 tune/）；冻结后 seed0 复用 tune ckpt 评 test 一次（json 有 seed_reuse_note/test_eval 声明），s1-s3 重训；`tune_provenance` 落盘；网格=用户 v2 规则逐字执行（架构原样/7ch 不变/固定 lr 禁 type1/patience 6）。**协议合规。**

| 模型 | tuned 4种子 (ddof=0) | val 选优配置 | 逐种子 |
|---|---|---|---|
| Ridge | **0.6907** (确定性 std=0) | alpha val 选 | ×4 全同 |
| iTransformer | **0.5791±0.0041** | **d128** lr3e-4 固定（d512 val 0.4161 落选） | 0.5854/0.5799/0.5748/0.5762 |
| LSTM | **0.5758±0.0345** | h256 lr3e-4 固定 | 0.6341/0.5446/0.5665/0.5580 |
| PatchTST | **0.5002±0.0033** | d16 lr3e-4 固定 | 0.4990/0.5040/0.5023/0.4953 |
| DLinear | **0.4493±0.0067** | lr1e-3 固定（无网格其余不可调） | 0.4563/0.4507/0.4384/0.4520 |

### 审计站两点更正与结论

1. **更正前轮归因**：首轮我曾判"iT 缺口主因=通道 7 vs 23"。tuned 结果证明**错主因了——lr 调度才是大头**：7 通道+d128+固定 lr3e-4 → **0.5791，反超 Mac 23ch 的 0.5636**。且 val 选优显示 7ch 下 **d512 反而输给 d128**（0.4161 vs 0.4710）——容量过拟合与 Mac TRL 线 d512<d256 同构，跨设置再次成立。Mac 0.5636 本身也欠调。
2. **LSTM 0.5758（s0 高达 0.6341）**：循环家族被 Mac 截断版（GRU 0.4880, ep1）严重低估——论文里 GRU/LSTM 行以 Windows 本组为准。

### 基线阶梯（7ch tuned，官方 20,152 锚）
PatchTST 0.500 < DLinear 0.449 < LSTM 0.576 < iT 0.579 < **Ridge 0.6907** ｜ 参照：TimesFM 零样本 0.6424、LoRA-TF 0.7161、E1b 0.7385（23ch 时代，另列）
—— **全部深度基线 < Ridge 0.6907 < 全部 Ours 系**；"原始窗口线性天花板"结论强化。

### 遗留待办
- DLinear 标准协议行（单PV/mt直出/减窗均值重接）仍未跑——0.4493(tuned 7ch)≈Mac 0.4616/0.4383(单PV norm) 带内，两行关系需在论文里写清
- transformer/informer tune 进行中（trackA 队列）
- 旧 vanilla 行（0.3127 等）保留为"官方默认直跑"披露行

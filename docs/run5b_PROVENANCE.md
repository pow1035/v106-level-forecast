# run5 PROVENANCE — "E1+干净插补+widescan25并线 test 0.7633" 考古与 run5 建包

日期: 2026-12-02 · 执行: 数据管线考古员+构建者 · 红线: 只读 run4d/对齐缓存/审计树, 只写本目录; 全 CPU, 未触碰 MPS。
产物: `build_run5.py` / `verify_run5.py` / `run5_data.npz` (55通道) / `B1_fill_vs_new_复算0.7633.log` / `run5_build_meta.json` / 本文件。

---

## 一、任务A考古结论: 0.7633 的确切管线（已找到并逐位复算闭环）

### 1.1 数字 → 脚本 → 行号

| 数字 | 含义 | 出处 | 复算 |
|---|---|---|---|
| **test 0.7633 / val 0.7344** | V3 = E1(487维) + 25宽表列×rich10 干净插补并线, Ridge α=1, 20152 官方 test 锚 | **`/tmp/v106_review_B1/fill_vs_new.py` line 109-111**（`probe(F_v3,'V3 =V2+10新通道(全P1-1)')`）, 2号-B1拆解探针 11/29 20:15 | ✅ 12/02 重跑逐位复现 `dim=587 a=1 val=0.7344 TEST=0.7633`（见 §1.6 与随附 log） |
| test 0.7556–0.7596 | V4 = E1 + 仅10个真正新通道（基座仍 0 填充） | 同上 line 112-114 | ✅ 0.7556/0.7596 复现 |
| test 0.7510 (+0.0127) | V2 = 纯"干净插补"效应（15重叠通道换成缓存干净版） | 同上 line 97-108 | ✅ 0.7510 复现（拆解.md 写的 +0.0127 即 0.7383→0.7510） |
| test 0.7618–0.7624 | ws25×7统计版（严格因果 7 统计, 非 rich10） | `/tmp/v106_review_B1/ws_join.py` line 94（`E1+ws25x7causal`） | 未复跑（次要变体） |
| "E1+干净插补+widescan25并线" 的引用记录 | 协同板 line 50 / windows_任务单_1202.md B1 行 | `/Users/c/v106_github/docs/协同板.md`, `/Users/c/v106_github/docs/windows_任务单_1202.md` | 一致 |

### 1.2 它用的宽表列清单（关键勘误）

- **不是** `s3_贪心增量.json`，而是 **`/tmp/v106_widescan/s3b_结果.json` 的 `final.sel`（K=25）**——fill_vs_new.py line 58 与 ws_join.py line 60 都是读它。
- 25 列 = `2203_TT_1013/107B/1286/109B/109A/1289/1146_AVG/108B/1119_AVG/1016(=TIC_1016同值)/1285.PV`、`TIC_1016`、`FT_1014`、`PT_1021`、`LIC_1019_SPLIT.MV1`、`TIC_1285.MV`、`TIC_1056.MV`、`PT_1027`、`TIC_1282.MV`、`TT_1176_AVG`、`FT_1013`、`PT_1016`、`LIC_1019A.PV`、`LT_1008`、`PT_1028`、`TIC_1014`（全带 `2203_` 前缀, `.PV` 后缀略写）。
- 相对 run3（42通道基座）切分：**overlap 15 列**（已在新包但被悬崖 0 填充污染）+ **new 10 列**（TT_1176_AVG/FT_1013/PT_1016/TT_1285/LIC_1019A.PV/LT_1008/PT_1028/TIC_1014/PT_1027/TIC_1282.MV —— fill_vs_new.py line 61-62）。**run4d 的 52 通道已把这 25 列全部吸收**（12/02 实测 25/25 全在）。
- 阶梯全景见 拆解.md 第三节：E126 0.6291 → 机理28 0.6730 → rich10 升级 0.6843 → 宽表20ch 0.7121 → 长滞后/EMA/饱和39维 0.7383(E1) → roll长窗37维 0.7385(E1b) → **+ws25×rich10 干净插补 0.7633**。

### 1.3 插补法（0.7633 的"干净插补"到底是什么）

- **特征级 train 均值填充（z-0 语义）**：`fill_vs_new.py` line 66-74 `clean_feats()` —— 对 25 列的 rich10 特征逐列 `F[nan, j] = nanmean(F[train锚, j])`（train 锚 = aok∩split0∩idx≥119）；ws_join.py line 69-74 同款并自注"按train均值填充(z-0语义, 与widescan管线一致)"。
- **不是** run3c 式 ffill（那是假修复），**不是** 0 填充，**不是**跨洞线性插值。
- 注意它作用在**特征层**（shift/roll 之后），且 15 个重叠列先整体换成缓存干净值（line 76 `F_ov`），等效于"缓存原始值 + 特征级 train 均值填洞"。

### 1.4 特征构造与 E1/E1b 特征族定义

- **rich10（每通道10维）**：`fill_vs_new.py` line 34-36 = `[v, shift5, shift15, shift30, shift60, roll15, roll30, roll60, (v−shift15)/15, (v−shift30)/30]`（roll=右端对齐因果均值, shift=因果滞后）。
- **E1 = 487 维** = 42通道×rich10 (420) + 机理G 28 (line 39-46: u净失衡10 + MV/HICA各6 + DEV 6) + EXTRA 39 (line 47-54: roll120/240、长差分、EMA10/30/60/120、饱和交互11)。逐字同构定义另见 `/tmp/v106_audit2/e1b_linear_max.py` line 71（`X1 = ... # 487 = E1`）。
- **E1b = 526 维** = E1 + 39（`e1b_linear_max.py` line 76-83：roll360/720、(v−shift240)/240、EMA5/90/240、SV/FT/FIC 长窗、dev·roll(dev,30)、u·dev、sat·dev 等）。
- **并线训练协议**（0.7633 的 fit 口径）：特征在锚行取矩阵 → train-only z（mean/std over 前 ntr 行, line 90-91）→ `Ridge(alpha∈{1,3,10})` → 目标 = 锚后 1..30min 的 `mean(pv[τ+k]−pv[τ])`（line 81-83），val/test R² 按 23793/20152 官方锚。判决行 = α=1。
- run3b→run4 的 52 通道包与 E1 特征管线同构（run4d 建包器 `/tmp/v106_build_run4d.py` 只动插补与统计, 不动特征定义）。

### 1.5 widescan 对齐缓存的可信度（本次重新审计）

- `/tmp/v106_widescan/aligned_162k.npz`：162013×695 float32, `kept_ts`=剔除后分钟标签, 由 `/tmp/v106_widescan/s1_align_cache.py` line 12-25 按**时间戳 reindex**（v1 轴有洞不能连续切片）生成; 建包时 PV 对齐验证 corr=0.99967 / MAD=0.0227（s1_meta.json）。
- **12/02 逐位复审（build_run5.py 闸门）**：30 个与 run4d 重叠通道中 **29 个在缓存有限位上 float32→float64 逐位相等**; 唯一例外 = `LIC_1019_SPLIT.MV1`（见 §2.4）。PV 本尊与 DEV 因 |corr|>0.999 被 s1 排除在缓存外（drop='PV拷贝'/'v1已有21通道'）, 故 PV 检查走 "run4d 逐位 + s1 元数据" 双证。
- 泄漏警戒（沿用拆解.md）：widescan 的 s2/s3b 统计版含 1min 未来项（泄漏版 0.7461 已判死隔离）; fill_vs_new/ws_join 用的是**原始值自建 rich10/rich7c 严格因果特征**, 无此问题。

### 1.6 复算 log（12/02, venv /Users/c/V106_venv, CPU 147s）

```
[V2 E1换干净15列(纯插补修复)] dim=487 a=1 val=0.7226 TEST=0.7510
[V3 =V2+10新通道(全P1-1)] dim=587 a=1 val=0.7344 TEST=0.7633   ← 与 11/29 深夜数字逐位一致
[V4 E1+10新通道(仅新颖性)] dim=587 a=1 val=0.7334 TEST=0.7556
```
全文见随附 `B1_fill_vs_new_复算0.7633.log`。

---

## 二、任务B: run5 建包决策记录（每条规格 → 实现与证据）

1. **基底** = `/tmp/v106_run4d_data.npz` 全部 52 通道逐位原样; `split_i/aok/run/ENG_U` 逐位原样（verify PASS）。npz test aok 锚 = 21200 是 run4d 语义, **官方 20152** = `时序大模型_test_v1/timesfm3_run2_all.npz` anchors 且 ⊆ npz test 锚（verify PASS）——双口径并存与 teacher4 双锚记录一致。
2. **候选** = `s3_贪心增量.json` 前 30 列 → 27 列 short-name 已在 run4d（跳过）→ 剩 PT_1019.PV / PT_1017.PV / LIC_1019A.SV → 同值拷贝检查: 三者对 52 基底通道及彼此在共同有限位**均不逐位相同**（LIC_1019A.SV vs LIC_1019A.PV maxdiff=0.215, 非拷贝）→ **新增 3 列**。TIC_1012≡TT_1012≡TIC_1012.SV、TIC_1016≡TT_1016 等 dup 例全在 run4d 里, 天然跳过。
3. **提取**：`tags.index(位号全名)` → `W['X'][:, i]` float32→float64（与 run4d 通道 dtype 一致）。动手前闸门 = §1.5 的逐位复核。
4. **悬崖 NaN 插补 = 考古找到的 0.7633 同款（train 均值填充, z-0 语义）**，在通道级落地：`NaN 位 <- 该通道 split_i==0 行有限值均值`（与 run4d 建包器对宽表通道的回填公式同款）。PT_1019/PT_1017 各填 8888 位（idx 1440..10327, 与悬崖窗逐位重合）; LIC_1019A.SV 无 NaN。**已定案, 非未定案**（任务书第4条的兜底 ffill 方案未启用）。
5. **mu/sd 全部重算**：split_i==0 train-only, ddof=0（run4d 宽表公式）。与 run4d 存值差异呈四桶（46 精确+ddof1 / 5 个 stale / MV1 特例, 见 §2.3-2.4）; run5 存值与其自身数组严格自洽（verify 重算 max|Δ|=0）。
6. **落盘同构**：61 键 = 55 通道 + ENG_U/aok/cols/mu/run/sd/split_i, 与 run4d 键集合逐项同构（verify PASS）。
7. **verify**：19/19 PASS（全文见 §四）。

### 2.3 考古附带发现 A: run4d 的 mu/sd 存值有四类口径（历史遗留, run5 已消除）

| 桶 | 通道 | 现象 |
|---|---|---|
| 精确一致 | 32 | 重算 == 存值 (<1e-9) |
| ddof=1 旧口径 | 14 | 存值 sd=ddof=1, 相对差 4.4e-6 |
| **stale 统计** | PIC_1004/PIC_1025/PIC_1028A/PIC_1044/TIC_1025 | 存值 sd 比**任何 mask×ddof 组合**高 ~2.5% —— 继承自旧数组, run4d 包内部不一致 |
| **MV1 特例** | LIC_1019_SPLIT.MV1 | 存值统计(mu=43.54/sd=2.24)描述的是 run3 **真值数组**, 而存的是 0 填充数组; run5 重算 mu=41.39/sd=9.50, 与存数组一致 |

### 2.4 考古附带发现 B: MV1 的"真插补"其实没修（真值就在缓存里）⭐

- 悬崖 8888 位（idx 1440..10327）: 缓存(原始 parquet) MV1 = **真实起伏值 41.87~48.00**, 且与 **run3 的 MV1 逐位相等**（12/02 已核）。
- run3c 把它换成 **0×8588 + 44.707031×300**（合成值; 44.707 是 train 均值量级常数, 300 位在 idx 1440..1739）, run4→run4d 原样继承。
- run4d "真插补"的触发条件是 `raw parquet isNaN & v==0.0`（build_run4d.py line 21-22）, 而 MV1 的 raw **不缺**（NaN 全 False）→ 回填从未触发。即"run3c 假修复只改 MV1 一列"的准确含义是: **它把 run3 的真 MV1 打成了 0+常数**。
- 其余 29 个宽表通道: 缓存 NaN 8888 位中, run3/4 在前 300 位继承 ffill 常量（如 TT_107A=198.2844）, 后 8588 位为 0, run4d 回填 train 均值 —— 即 run4d 宽表通道悬崖 = ffill300 + train均值8588。
- **影响**：run5 按规格基底=run4d 逐位原样（MV1 保持合成值）; "用缓存/run3 真值还原 MV1 的 8888 位"是零成本、零泄漏的可 A/B 项, 预期方向未知（B1 的 V2 探针显示插补修复值 +0.0127, 但那是别的通道; MV1 是被"修坏"的孤例）。**不在本包范围内擅动。**

---

## 三、run5 通道清单

- **基底 52**：与 `/tmp/v106_run4d_data.npz` cols 逐位同序同值（20 核心 + 32 宽表/派生, 全清单见 `run5_build_meta.json`/npz `cols` 键）。
- **新增 3**（追 greedy order）：

| 通道 | 贪心位次 | 增量Δ | 缓存 NaN | 填充 | train/val/test 非NaN率(填充后) | 有限值域 |
|---|---|---|---|---|---|---|
| 2203_PT_1019.PV | #23 | +0.00386 | 8888 (5.49%) | train均值 14.6212 | 1.000/1.000/1.000 | 11.80~14.82 |
| 2203_PT_1017.PV | #25 | +0.00280 | 8888 (5.49%) | train均值 14.7186 | 1.000/1.000/1.000 | 11.89~14.91 |
| 2203_LIC_1019A.SV | #29 | +0.00073 | 0 | — | 1.000/1.000/1.000 | 0.00~18.42 |

- 注: PT_1019/PT_1017 与基底 PT_1021.PV 同族（s3b families: 高相关非同值）; PT_1019/PT_1017 缓存原始在 train 锚上非NaN率 0.96（悬崖在 train 段）。
- **备用扩展清单（K>30 时才会进包, 本次未含）**：#31 LT_1019A.PV, #32 PT_1037.PV, #35 PIC_1028A.SV, #37 TT_1014.PV, #38 PY_1040D.IN, #39 FT_1027.PV, #40-42 PIC_1023_SPLIT.MV1/PIC_1023.MV/PY_1023D.IN, #43-46 PY_1030D.IN/PIC_1030.MV/PY_1029D.IN/PIC_1029.MV, #47-48 TIC_1023A.SV/TIC_1025.MV, #49-50 TIC_1288.PV/TT_1288.PV（增量已转负, 排序价值低）。

---

## 四、verify_run5.py 输出（12/02, exit=0）

```
[PASS] npz 键集合与 run4d 同构+新增列 keys=61 (run4d 58 + 新列 3)
[PASS] 52 基底通道逐位 == run4d
[PASS] split_i/run/aok/ENG_U 逐位 == run4d
[PASS] train 锚 = 108586
[PASS] val 锚   = 23793
[PASS] npz test aok 锚 = 21200 (run4d 语义)
[PASS] 官方 test 锚文件 = 20152
[PASS] 官方 20152 锚 ⊆ run5 test aok(≥119) 锚
[PASS] 缓存重叠 33 通道: 32 个有限位逐位一致, 例外=['2203_LIC_1019_SPLIT.MV1'] (已知: MV1 悬崖8888位 run4d合成值 vs 缓存真值)
[PASS] PV = run4d PV 逐位 (缓存无 PV 列, s1 corr_pv=0.99967 为建包对齐证)
[PASS] 55 通道无残留 NaN/Inf 全部 162013 位有限
[PASS] 新增列 2203_PT_1019.PV 非全零非全常数 sd=0.1507 mean=14.6290 (train均值填充 8888 位)
[PASS] 新增列 2203_PT_1017.PV 非全零非全常数 sd=0.1514 mean=14.7269 (train均值填充 8888 位)
[PASS] 新增列 2203_LIC_1019A.SV 非全零非全常数 sd=1.4858 mean=8.6503 (train均值填充 0 位)
[PASS] 新增列与基底通道无同值拷贝 LIC_1019A.SV≠LIC_1019A.PV 等全部核过
[PASS] mu 全 55 通道 train-only 重算可复现 (max|Δ|=0.000e+00)
[PASS] sd 全 55 通道 train-only 重算可复现 ddof=0 (max|Δ|=0.000e+00)
[PASS] vs run4d 存值差异全部落在已知四桶 (exact/ddof1 46 + stale5 + MV1)
       TIC_1025.PV:stale=0.0253 PIC_1028A.PV:stale=0.0248 PIC_1004.PV:stale=0.025
       PIC_1044.PV:stale=0.0246 PIC_1025.PV:stale=0.0253 MV1:mv1-stat-from-real-array=3.23
  非NaN率 train: min=1.000000 (55通道)
  非NaN率 val:   min=1.000000 (55通道)
  非NaN率 test:  min=1.000000 (55通道)
[PASS] train/val/test 三段每通道非NaN率全部 = 1.0
===== verify_run5: 19/19 PASS, 0 FAIL =====
```

## 五、未决/移交事项
1. MV1 真值还原 A/B（§2.4）—— ✅ 已做, 见 §3 / run5b。
2. run5 与 0.7633 的关系须诚实: run5 ≠ 0.7633 复现包（那是 E1 特征级探针, 基座 run3 42通道）; run5 是"run4d 主帧 + 3 新通道"的训练数据包, 其 E1 级并线增益预期 ≈ V4 方向（新通道边际）, 0.7633 里的大头（干净插补 +0.013）已含在 run4d 基底里。
3. run4d 的 5 个 stale 统计通道与 MV1 统计错位数已在 run5 修正; 任何直接复用 run4d mu/sd 的旧代码在 run5 上会有上述已知差异。

---

## §3 (追加 12/02) MV1 A/B: run5=合成值版 vs run5b=真值版

### 3.1 run5b 规格 → 实现映射
1. 基底 = run5 全部 55 通道逐位原样（54 非MV1通道 + split_i/aok/run/ENG_U 逐位 == run5, verify PASS）。
2. **MV1 还原真值**：`2203_LIC_1019_SPLIT.MV1` 悬崖 8888 位（idx 1440..10327）由合成值 `0×8588 + 44.707031×300` 换为对齐缓存真值 41.8671~47.9997（7687 个唯一值）; 缓存 MV1 ≡ run3 MV1 逐位（动手前 assert 已核）→ **run5b 的 MV1 ≡ run3 MV1 ≡ 缓存, 全 162013 位**。非悬崖 153125 位与 run5 逐位一致（只动 8888, verify PASS）。
3. mu/sd 全部重算, 同 run5 法（split_i==0 train-only, ddof=0）; 54 通道统计与 run5 **逐位相同**, MV1: 41.3915/9.4992（合成数组口径）→ **43.5367/2.2433（真值数组口径）**, 后者恰与 run4d 存值口径吻合（run4d 存的 MV1 统计本就描述真值数组, 见 §2.3 第四桶——即 run5b 把"统计与数组错位"完全对齐了）。
4. verify_run5b.py = verify_run5.py 同款 19 项 + 4 项 MV1 专项（差异恰 8888 位/悬崖值域 7687 唯一值/非悬崖位不动/统计吻合）, **24/24 PASS**（全文见 §3.4）。
5. 落盘 `/tmp/v106_newresearch/run5/run5b_data.npz`（72.3MB, 61键, 与 run5/run4d 同构）。

### 3.2 对照判读设计（给训练执行方）
- **单变量 A/B**：run5 与 run5b 的唯一差异 = MV1 悬崖 8888 位（7.54% 时间轴, **全部落在 train 段**; val/test 段的 MV1 **原始数组完全相同**）。传导通道有二: ①训练分布本身（train 段 MV1 从 0+常数变成真值起伏）; ②归一化统计（npz 存的 MV1 mu/sd: 41.39/9.50 → 43.54/2.24, 若消费方按 npz mu/sd 做 z-score, val/test 的 MV1 特征也会有此尺度差）。
- **判读**：morning 双跑（同脚本同种子各跑一次, 唯一变量 `DATA=npz` 路径）→ 官方 20152 test 锚均值Δy30 R²：Δ = R²(run5b) − R²(run5)。
  - Δ ≈ 0：MV1 悬崖合成值无害（B1 的 V2/D4 结论"0填对该块无害"外推成立）, 收档。
  - Δ > 0：真值还原即免费增益, run5b 升为主包。
  - Δ < 0 且超出块级噪声（±0.03~0.05, 拆解.md D6 口径）：说明 run3→run3c 的改写当初有依据（如 MV1 真值本身带坏点）, 回 run5 并把该段列入 blk39 类披露项。
  - 附加观测（免训练）：E1/Ridge 级探针在两包上各跑一遍教师行, 看 val 侧 108586 train 锚分布变化的传导; 若 val 先动而 test 不动, 按 D9 口径记"val 证据, test 未证"。
- **注意**：val/test 输入相同 ⇒ 两包差异只能经由"训练分布 + 归一化统计"传导, 预期幅度小（同量级于 B1 V2 的 +0.0127 与 D4 的 +0.000 之间）; 不要用 <0.01 的 Δ 下任何强结论（D6: 一切 <0.01 排名不可分辨）。

### 3.3 run5b 落盘清单
`build_run5b.py` / `verify_run5b.py` / `run5b_data.npz` / `run5b_build_meta.json` / `verify_run5b_final.log`（与本 PROVENANCE 同目录）。

### 3.4 verify_run5b 输出（12/02, exit=0, 24/24 PASS）

```
[PASS] npz 键集合与 run4d 同构+新增列 keys=61 (run4d 58 + 新列 3)
[PASS] 54 非 MV1 通道逐位 == run5
[PASS] split_i/run/aok/ENG_U 逐位 == run5
[PASS] MV1 差异 = 恰 8888 位 (idx 1440..10327), run5 侧为合成值 0×8588+44.707×300  diff=8888, idx 1440..10327
[PASS] MV1 悬崖窗已还原为缓存真值 (值域 41.87~48.00, 7687 个唯一值, ≡run3 MV1 逐位)  真值 41.8671~47.9997 uniq=7687
[PASS] MV1 非悬崖 153125 位与 run5 逐位一致 (只动 8888)
[PASS] train 锚 = 108586
[PASS] val 锚   = 23793
[PASS] npz test aok 锚 = 21200 (run4d 语义)
[PASS] 官方 test 锚文件 = 20152
[PASS] 官方 20152 锚 ⊆ run5b test aok(≥119) 锚
[PASS] 缓存重叠 33 通道全部有限位逐位一致 (MV1 真值还原后无例外)  bitwise 33/33, 例外=[]
[PASS] PV = run4d PV 逐位 (缓存无 PV 列, s1 corr_pv=0.99967 为建包对齐证)
[PASS] 55 通道无残留 NaN/Inf 全部 162013 位有限
[PASS] 新增列 2203_PT_1019.PV 非全零非全常数 sd=0.1507 mean=14.6290 (train均值填充 8888 位, 同 run5)
[PASS] 新增列 2203_PT_1017.PV 非全零非全常数 sd=0.1514 mean=14.7269 (train均值填充 8888 位, 同 run5)
[PASS] 新增列 2203_LIC_1019A.SV 非全零非全常数 sd=1.4858 mean=8.6503 (train均值填充 0 位, 同 run5)
[PASS] 新增列与基底通道无同值拷贝 LIC_1019A.SV≠LIC_1019A.PV 等全部核过
[PASS] mu 全 55 通道 train-only 重算可复现 (max|Δ|=0.000e+00)
[PASS] sd 全 55 通道 train-only 重算可复现 ddof=0 (max|Δ|=0.000e+00)
[PASS] 54 非 MV1 通道 mu/sd 与 run5 逐位相同
[PASS] MV1 统计 = 真值数组统计, 且与 run4d 存值口径吻合(其存值本就描述真值数组)  真值 mu=43.5367 sd=2.2433; run5 合成版 mu=41.3915 sd=9.4992 -> run5b 43.5367/2.2433
[PASS] vs run4d 存值差异 = stale5(~2.5%) + MV1(已单验吻合), 无超纲  exact/ddof1=47 超纲=[]
  非NaN率 train: min=1.000000 (55通道) / val: min=1.000000 / test: min=1.000000
[PASS] train/val/test 三段每通道非NaN率全部 = 1.0
===== verify_run5b: 24/24 PASS, 0 FAIL =====
```

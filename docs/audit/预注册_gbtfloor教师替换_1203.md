# 预注册：非线性教师地板替换 itfhq_gbtfloor（12/03 21:2x，先于点火）

## 动机
地板家族扫描（论文消融表缺角）：同一 729 特征上，教师类 = 闭式线性（ridge 0.7416/0.7493）vs 非线性（HistGradientBoosting）vs 记忆（kNN 0.4650 已判死）。hgbt1v2（旧单模型纪录 0.7531，存活线 2/2）证明非线性教师 solo 更强，但**从未与正典深读出组合**。若地板类可升级，正典 0.7672 的地板分量（+0.036 消融价）存在上调空间。

## 构造（复用 born.npz 全部材料，特征严格同 729）
- 数据：r729r_born.npz 的 Xtr/Xva/Xte（108586/23793/20152 × 729）+ mt_* 目标——与 ridge 教师逐字同特征同目标，唯一差异=学习器类。
- 学习器：sklearn HistGradientBoostingRegressor(squared_error, max_iter=2000, learning_rate=0.05, early_stopping=True, validation_fraction=0.1, random_state=0)。
- **交叉拟合条款（防 in-sample 残差饿死）**：pred_tr 必须 5-fold cross-fitted（stacking 文献标准，Wolpert 1992 系）——HGB 可把 train 残差压到近 0，深读出将学不到残差尺度；交叉拟合给深读出留真实尺度的残差目标。pred_va/pred_te 用全量拟合模型（无 val 泄漏：early stopping 只用 train 内部 10% 切分，val/test 不参与拟合）。
- 产出 npz：pred_tr/pred_va/pred_te + 各段锚，与 born.npz 同构（cfa.py TEACHER_NPZ 直换）。

## 质量门与判据
- **教师 solo 门**：hgbt floor solo val ≥ 0.7416（=ridge）才点火替换臂；否则记"非线性教师在同特征上不胜线性"，封卷。
- **替换臂**：itfhq_gbtfloor = 正典 cfa.py 全同（FLOOR=1 HQRY=2 FEAT=1 TEACH=0 CFA=0 SEED=0，run5b），唯一差异=TEACHER_NPZ 换 hgbt 地板。门 0.7416205 不变。
- **判决**：vs 正典同种子 s0 0.7724；vs 6 种子均值 0.7672±0.0038。正方向 → s1/s2 晋升（2/2 纪律）。

## 风险
1. HGB solo 若 val 0.73-0.74（不胜 ridge）→ 封卷不点火（零 MPS 消耗）。
2. 深残差在更强地板上重校准不足 → val 门死（同 LF729 先例，如实记）。
3. CPU 5×HGB 与 MPS 种子链并行内存压力 → HGB 峰值 ~2-3GB（<kNN 探针），风险可控；s3 若再死即中止 HGB 串行化。

## 判决（12/03 22:0x）：**判死，零 MPS 消耗**
- HGB solo val **0.6913 < 门 0.7416**（ridge），in-sample train R²=0.9904 = 过拟合塌缩（n_iter=2000 跑满，早停未触发）。gbtfloor 替换臂按门自动跳过。
- **教师家族×形状家族 2×2 表定谳（同 729 特征，val）**：
  | | 斜坡形状 | 逐 horizon 形状 |
  |---|---|---|
  | 线性（闭式） | **0.7416 ✓ 正典** | 0.6640 ✗ |
  | 非线性（HGB） | 0.6913 ✗ | 未跑（无意义） |
  | 记忆（kNN） | 0.4650 ✗ | 未跑 |
- **结论**：凸闭式线性 + 斜坡结构 = 教师空间的局部最优；地板不是任意 baseline，而是该特征块上的最优信息抽取器（与残差探针"729 特征非线性上界仅 +0.004"互证）。hgbt1v2 旧纪录 0.7531 来自其自有特征族，非本 729 块。论文证据行：地板形式（凸+斜坡）是承重设计，非工程便利。

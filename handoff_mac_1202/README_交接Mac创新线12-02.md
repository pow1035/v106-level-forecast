# Mac 创新线 12/02 收敛交接包 → Windows 正式训练线

> Mac 审计+创新会话（c-7c）× 监督会话（c-94）双人验证产物。判决全部经预注册判据 + 独立复核 + CI。
> 数据协议：/tmp/v106_run4_data.npz（split 整 run 切 30/6/8，run 在全局时间线交错）；全部缓存以 roworder=concat(AT,AV,A) 对齐，Windows 复用前必须核锚点一致（assert np.array_equal）。

## 一、今晚收敛的判决（Windows 该要什么）

### A 区主行正典（单模型行）
| 臂 | test (3种子) | val | 判决 | 配方 |
|---|---|---|---|---|
| **LoopFormer-AB**（expAB：逐horizon条件化查询×patch轴，**正典主行**） | s0 0.7480 / s1 0.7476 / s2 0.7423（**均值 0.7460±0.003**） | 3种子均值 0.7382 | **wave-2 通过，3/3 test 同向**（Δ +0.0187/+0.0141/+0.0095 vs 同种子 ctrl 0.7293/0.7335/0.7328，ctrl 均值 0.7319；s0 val CI 与 s1 test CI 各自排零；池化 CI 受块间异质性边缘跨零——正典行以方向一致性+分种子排零立论） | `scripts/v106_loopformer_expab.py` |
| **hgbt1v2**（树λ门斜坡，树列禁入fembed） | s0 **0.7531（项目单模型历史新高）** / s1 0.7283 | s0 0.7499 / s1 **0.7548（val新高）** | 存活线 2/2 通过；**val 硬柱**（双CI排零）/ **test 弱柱**（池化CI跨零）；λ 0.955/1.18 全开 | `scripts/v106_loopformer_hgbt1v2.py` |
| **ABTree**（expAB×树λ门 三层级同网，架构创新臂） | s0 0.7419 / s1 0.7367 | **s0 0.7577 / s1 0.7523** | **val系臂**（2种子：vs expAB Δval +0.0187/+0.0157 2/2 正，Δtest −0.0061/−0.0109 2/2 负 → 组合增益 test 域未实证；**边界条件：val 可加 ≠ test 可加**） | `scripts/v106_loopformer_abtree.py` |
| mret5（两段式检索） | 2/2 种子正小（+0.005/+0.003） | s0 +0.0106 | solo 判死；**集成成员资格保留**（err corr 0.912） | `scripts/v106_loopformer_slope.py` |

**关键负结果（Windows 不要再走这些路）**：直喂特征（view1/mret3b）、naive 残差叠加、无门注入（hgbt1v1 泄漏形态）——"无门直加→val↑test崩"家族六案全部判死。**消费者家族错配**：同一特征空间 HGB 树 +0.024 / MLP 头 −0.02~−0.08，平滑 MLP 族消费不了轴对齐条件结构。

### B 区集成池（部署行）
预测 npz（含 val_pred/test 预测，roworder 对齐）已附：`results/*.npz`（expAB×3 / hgbt1v2×2 / mret5×2 / ctrl×2 / abtree_s0）。
- Mac 侧探针集成：mret5+expAB 等权 **val 0.7510**（超最佳单臂 +0.011），err corr 0.912-0.94（远低于克隆线 0.908）
- 新成员首选：hgbt1v2（与 expAB 误差不同源）+ ABTree；等权起步，stacking 权重 val 上学

### C 区/其他
- Windows A21 结论已双向确认：容量轴死（d128≈d512），特征宇宙 100% 解释差距——主行扩容无意义，特征/消费轴才是杠杆
- refeat1 跨平台复现 ✓（0.6482±0.0024 ∈ 验收带）

## 二、正典配方（env 逐字）

所有臂共用基座：`DATA=/tmp/v106_run4_data.npz RICH10=1 INTG=0 MOE=0 FEATSET=all126 TEACH=1 MTAUX=0.3 DEV=mps LR=3e-4 PAT=6 EPMAX=30 LOOK=120 WD=1e-4 MOL=1 KANH=0 LOOPN=1`

| 臂 | 增量 env | 脚本 |
|---|---|---|
| LoopFormer-AB | `RESID=1 DO=0 SERIES_TOKEN=0 CALIB=0 TP_TOK=0 SPEC_TOK=0 DIFF_TOK=0 CORR_ATTN=0 MEM_LOOP=0 SLOPE=0 MRET=0 MRETD=0 MRET5=0 FEATVIEW=0 HGBT=0 HQRY=2 PATCH_TOK=1` | v106_loopformer_expab.py |
| hgbt1v2 | `RESID=2 HGBT=1`（slope 系；HGBT 缓存=`hgb_teacher.npz`，**树列禁入 fembed=已内置**） | v106_loopformer_hgbt1v2.py |
| ABTree | expAB 全套开关 + `HGBT=1` | v106_loopformer_abtree.py |
| mret5 | `RESID=2 MRET5=1 RETK=8 MRET5_CACHE=<K64缓存>`（50MB 缓存未附，用 `builder_mret5.py` 重建） | v106_loopformer_slope.py |

## 三、判决纪律（Windows 侧复现时必须遵守）

1. **判据先于数字落板**（预注册），wave-2 = 2种子同向 + Δval均值≥+0.008 或块级配对 CI；单跑差 <0.02=噪声级
2. **复刻检测三件套**：ps eww 读进程 env（15 秒）+ json 开关标签（60 秒）+ 跨 TAG 位模式比对（同配置同种子必逐位等，逐位相等=复刻铁证）
3. **杀树前先验证诊断**（今天 7 个 bug 教训：env 插槽错位/列索引/属性同名/泄漏通道/缩进/MPS-numpy混算）
4. 均值 Δy30 判决口径（官方 20,152 锚逐位 assert）；test 单发；val 选型
5. 时间因果掩码 n+30≤q 适用于一切跨 run 检索（mret 缓存已内置，重建时勿删）

## 四、文件清单
- `scripts/`：4 个正典训练器 + 2 个缓存构建器 + 探针×2 + stud_seeds.py（教师特征管道，hgb_second_teacher2.py 依赖它）
- `caches/hgb_teacher.npz`：HGB 第二教师残差列（STUD353 配方 3 种子选 s0，val_total 0.7541；roworder 对齐，含 seed/val_total 元数据）
- `results/`：正典 json + mp 向量 npz（`mp`=均值Δy30 预测向量，anchors 对齐官方口径；expAB 系为 test mp，slope 系含 val_mp/val_anchors 供 B 区集成）——按 Windows 协议不推全轨迹 npz
- mret5 的 K=64 检索缓存（50MB）未附：`builder_mret5.py` 可确定性重建（纯 CPU numpy），或单独拉取

## 五、已知边界（诚实披露）
- hgbt1v2 的 test 增益跨种子不稳（+0.009/−0.004）：单模型行正典建议 = **LoopFormer-AB（test 3 种子稳）为主行，hgbt1v2/ABTree 为 val 系与集成成员**；部署行集成收割 test
- abtree_s1 判决今晚出（s0 双配对：val +0.0187 ✓ / test −0.006）
- 树教师缓存冻结 seed=0（与 Mac 全臂口径一致）
- MPS 确定性已立（Mac 侧），Windows CUDA 侧不承诺逐位一致，只承诺协议一致

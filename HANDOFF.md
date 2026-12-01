# V106 液位预测 · Windows 正式训练交接文档

> 交接方: Mac 侧监督会话（"二棒"，负责审计/收数/协议把关）
> 接收方: Windows Claude Code 会话（负责正式训练与结果推送）
> 日期: 2026-12-01。此前 11/29-12/01 全部 Mac 实跑定位为**探索性尝试**，正式数字以 Windows CUDA 重跑为准。
> 用户总目标: 单模型三种子均值 ≥0.75（当前探索值 0.7281±0.019），部署行（集成+校准）已有 0.7756。

## 0. 协作治理（用户 12/01 定，最高优先级）

1. **任务领取**: 你的具体任务由**用户直接向你布置**（本仓库跑序只作参考）。领取后按本文档协议执行。
2. **完成即 push**: 每做完一项（哪怕单个 run）立即 commit+push，让用户与 Mac 审计侧实时可见——**禁止攒批**。
3. **参考代码不信任**: `scripts/` 下的全部代码是 Mac 探索期参考件，你**必须自行审查后再用**，用出的数字责任在你。发现 bug 请 push 修正并在 commit message 注明。
4. **开源优先**: 模型代码有官方开源实现的一律用开源，**不自己造**（对照清单见 §5.1）。自研部分仅限本项目原创架构（LoopFormer/F2b 系——论文贡献本体，无开源可替）。
5. **Mac 侧角色**: 只做 pull/审计/复算/协议把关，不下任务、不跑正式实验。

## 1. 项目 30 秒

预测 V106 液位（DCS 位号 `2203_LIC_1019B.PV`）未来 30 分钟变化量。
- **唯一判决口径**: 均值 Δy30 test R²。`mp = pred 轨迹 30 步均值`，`mt = mean(PV[τ+1..τ+30]) − PV(τ)`。
- `RMSE = sqrt(mean((mp−mt)²))` 同口径。
- **官方 test 锚 = 20,152 个**，定义在 `data/official_anchors_timesfm3_run2_all.npz` 的 `anchors` 字段（int 数组，另有 `block` 字段=块号）。任何产物必须 `assert np.array_equal(产物anchors, 官方anchors)`。
- val 官方锚 = 23,793（同协议 `split_i==1 & aok & 历史窗≥120`）。
- 数据: 162,013 分钟 / 44 物理连续块，train/val/test = 108,586/23,793/20,152 锚（时间切分，test 是最后时段）。

### 1.1 输出形态约定（12/01 补，Windows 会话提问触发的定版）

**任务预测的是"变化量"，不是"绝对液位"**。所有模型的评测端统一汇合到同一个 `mp`：
- **曲线类模型**（F2b/iT/GRU/DLinear/TRL/TimesFM 等）: 吐 30 步**液位曲线**（level），`mp = (pred − pv[anchor])[:,None].mean(1)`——即曲线均值减锚点 = 平均变化量。
- **Ridge/线性类**（E1b 机理 ridge 等）: **直接吐一个数 = 未来 30 分钟平均变化量（就是 mp）**。这是 Ridge 的天然形态，也是 E1b 0.7385 旧口径。**不要**为了"形态一致"硬改成吐 30 步曲线（30 个系数阵列=过拟合风险，且偏离旧口径不可交叉验证）。
- 两者在评测函数里完全可比：都只是在算 `R²(mp, mt)`。

## 2. 环境（Windows）

```bash
# 主环境
conda create -n v106 python=3.12 -y && conda activate v106
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt        # numpy/pandas/sklearn/pykan/lightgbm/pyarrow
# TSFM 环境 (可复用同一环境; 若 timesfm 依赖冲突则单独建)
pip install "timesfm[torch]==3.0.2"    # HF 权重 google/timesfm-3.0 首次运行自动下载
```
- 训练脚本统一走 `--device cuda`（脚本用 `DEV` 环境变量或默认检测；MPS 专用 GUARD 在 CUDA 上不生效、无需理会）。
- CUDA 下 batch 可加大（现 bs=512），预计 2-4× 提速。**不要改协议参数**（lr/PAT/EPMAX/LOOK/WD）。
- 注意: CUDA 的 SDPA 实现与 MPS 不同，同种子不保证逐位复现 Mac 数字——以"同协议重跑的新数字"为准，显著性用配对 CI 重算（`scripts/v106_fam_ens_sig.py`）。

## 3. 数据地图 (`data/`)

| 文件 | 内容 | 用于 |
|---|---|---|
| `run1_data.npz` | 21 通道核心包（refeat1 的原始包） | refeat1 系 |
| `run2_data.npz` | 23 通道（含 ENG_U/ENG_U_AREA） | iT/TT/GRU 系 |
| `run3_data.npz` | 41 通道 = 21+20 宽表（悬崖窗 0 填充） | 教师线 E1b/E8/fuse3 成员1 |
| `run4_data.npz` | 52 通道 = 21+31 宽表（悬崖窗 0 填充） | **F2b 家族/消融/创新臂（主包）** |
| `run4d_data.npz` | run4 + 宽表悬崖 0→train均值填充（27通道/231,876位置），填充通道 mu/sd 已重算(split_i==0) | **F2b-refill（冲 0.75 均值的正式包）** |
| `主数据_剔除后.parquet` | 162,013 min × 20 列原始底表 | 数据审计/重建包 |
| `official_anchors_timesfm3_run2_all.npz` | **官方 20,152 test 锚 + block + TimesFM pred** | 一切评测的锚定义 |

npz 内部结构（以 run4 为例）: 每通道一列数组（键=位号全名如 `2203_LIC_1019B.PV`），另有 `cols`(列名列表), `mu`/`sd`(逐通道 train 统计, **归一化必须用包内 mu/sd**), `split_i`(0=train/1=val/2=test), `aok`(可用锚掩码), `run`(块号), `ENG_U`。
通道分类: `core20`(20核心物理位号) / `derived`(ENG_U/SPLIT/.DEV) / `wide`(其余宽表位号)。

## 4. 生产脚本用法 (`scripts/`)

所有自训脚本统一接口: 环境变量配置 + `python -I scripts/xxx.py`。产物落到 `--out` 或环境变量 `OUT` 指定目录（**Windows 侧设 `OUT=./results`**）。

### 4.1 F2b 主力（LoopFormer，`loopformer_v2.py`）
```bash
# F2b 单跑（KAN头旗舰）; Linux/Windows 下加 DO 无所谓(默认0.1, 族内一致)
env TAG=f2brefill_s0 SEED=0 DATA=data/run4d_data.npz RICH10=1 INTG=0 MOE=0 \
    FEATSET=all126 TEACH=1 MTAUX=0.3 DEV=cuda LR=3e-4 PAT=6 EPMAX=30 LOOK=120 WD=1e-4 \
    MOL=1 RESID=1 KANH=1 LOOPN=3 OUT=./results python -I scripts/v106_loopformer_v2.py
```
- 结构: MOL机理token 9条(`[PV,SV,dev,u,MV,devI9,devI18,FT1040,FIC1009]`) + 312维特征token(52通道×6统计) + 3圈Transformer + 教师斜坡地板(TEACH=1) + KAN残差头(KANH=1,RESID=1)。
- 关键开关: `MOL`(机理token) `RESID`(0直出/1残差头/2MLP头/3窗口自适应增益v3) `KANH`(1=KAN头) `LOOPN`(圈数) `SNAPK`(快照集成) `TWEIGHT`(陡变加权) `HMIX`(视野混叠,v3) `KAPPA`(κ硬约束,v2) `REALBAL`(TRL真均衡)。
- 产物: `{TAG}_结果.json`(必含 n=20152/mean_dy30_R2) + `{TAG}.npz`(**pred=level路径, 求 mp 必须减锚点 y 再均值**: `mp=(pred - pv[anchors][:,None]).mean(1)`) + `{TAG}.pt`。
- **弹药回收**: `VALPRED=1 MODEPRED=test TAG=xxx`(经 `v106_loopformer_v2_valpred.py`) 从 ckpt 重出 test——训练中断时用。
- v3 (`loopformer_v3.py`): = v2 + HMIX/RESID=3（已过对抗审查: 默认路径与 v2 逐位等价，HMIX conv 只作用于 30 步共预测输出、无未来泄漏）。

### 4.2 线性教师栈（`scripts/v106_e1b_linear_max.py` 系）
E1b 526 维机理特征 ridge，val 选 α。**教师地板特征在 run4d 上需重算**（悬崖窗特征将从 0 变为均值填充）。参照 `audit/` 下 B/C 报告中的复算脚本。

### 4.3 TRL-MoE（`trl_moe_v1.py/v2.py`）
`D=256 DO=0 REALBAL=1 COEF_BAL=x`（REALBAL=已修复的真梯度均衡项；DO=0 是 TRL 族正典——MPS 雷已随 CUDA 消失但口径保留）。

### 4.4 TSFM（`timesfm_lora_v1.py` / `timesfm_wide52.py` / `lora_eval_seed.py`）
- LoRA: `--steps 1200 --batch 8 --rank 16 --alpha 32 --lr 1e-4 --bucket_probs 512:0.3,1024:0.4,2048:0.2,4096:0.1 --seed N --ckpt_dir ...`（CUDA 上可加大 batch 但须汇报）。
- tf52 原生协变量: `--mode val --device cuda --cov-policy valid --suffix valid43 --per-core-batch 16`；**cov-policy 只用 valid 或 past_only（past_only_covariates，右端=τ，因果干净）**。val≥0.60 才准跑 test。
- 红线: chronos-2-finetuned 权重禁用（旧切分泄漏）。

### 4.5 融合与显著性（`fuse3_final.py` / `fam_ens_sig.py`）
- fam_ens_sig: 家族集成 vs E1b/LoRA 双基线的 iid+块双 CI（blkCI 分母 axis=1 已修）。
- fuse3: 三方 val 选权融合（权重只在 LoRA val2k 共同锚上选）。成员 pred 载入见脚本内注释；`loop_*_npz` pred 是 level 路径。

## 5. 任务清单与参考跑序

### 5.1 用户指定主任务：重新做所有 baseline（开源优先，完成即 push）

| Baseline | 官方开源实现（优先用，勿自造） | 口径要点 |
|---|---|---|
| DLinear | github.com/cure-lab/LTSF-Linear（官方） | 单PV与多通道两版；mt 直出；官方 20,152 锚 |
| iTransformer | github.com/thuml/iTransformer（官方） | 配置参照 Mac 探索版: LOOK=120/仅PV损失/**窗归一化必须开**/lr 3e-4——缺一即崩（见 HANDOFF §7-9） |
| GRU | torch.nn.GRU（原生即可） | 120 窗，mt 直出 |
| 时间token Transformer (tt1) | 自研小模型（无对口开源；torch TransformerEncoder） | 参考件 `v106_itransformer_v1.py` MODEL=time |
| TimesFM 零样本 | github.com/google-research/timesfm（官方） | W=min(8192,块内)≥288, h30, 官方锚逐位对齐 |
| TimesFM+LoRA | 官方 timesfm 仓库 finetune_demo.py（优先）或参考件 `v106_timesfm_lora_v1.py` | rank16/alpha32/1200步；评测 20,152 全量 |
| TimesFM 原生协变量 | 同上官方（past_only_covariates 接口） | 43 干净通道为主产物；val≥0.60 才跑 test |
| 最强线性 E1b (526维ridge) | sklearn Ridge + 参考件特征管线（自研特征，无开源） | val 选 α；特征因果右端对齐 τ |
| 机理 ridge 探针 | 参考件 `v106_mech_probe*.py`（若未上传找 Mac 要） | u=ΔPV·chord 恒等式 |
| TRL-MoE / LoopFormer(F2b) | **本项目原创架构**（论文贡献本体）——用参考件但须自行审查 | 见 §4 |

> 每条 baseline 的判定指标不变: 官方 20,152 锚、均值 Δy30 R²、RMSE 同口径。开源实现接入时以**同一评测函数**出数（`scripts/` 内任一脚本的评测段可作参考），并 push 你的适配代码。

### 5.2 参考跑序（Mac 探索期结论，供你与用户领任务时参考）

- **Phase A（冲 0.75 均值）**: `f2brefill_s0/s1/s2`（DATA=run4d）。预注册判据（锁死勿改）: ① 3种子均值≥0.75 且 val 同步涨 → 主行升级；② 0.73-0.75 → 双帧双报；③ val 跌 → 增益记 test 侧存疑。
- **Phase B（创新臂, 探索性）**: `f2h1`(HMIX) → `f2g3`(RESID=3) → `f2stack`(三合体) → `f2w2`(TWEIGHT=3)。判据（1号预注册）: f2w2 需陡坡段(top10%|mt|) RMSE 低于 f2b 且总 R²≥0.74；f2h1/f2stack ≥+0.01 才升级主张。
- **Phase C（补种子）**: `q28rb1/q28rb2` → `refeat1_s1/s2` → LoRA s1/s2（20,152 全量评测）。
- **Phase D**: tf52（43 通道；val≥0.60 才跑 test）。
- **Phase E（收数）**: fam_ens_sig 全成员双 CI；fuse3 刷新须披露。
- CUDA 下 3×KAN 训练预计 ~1.5h/个。

## 6. 协议铁律（违反=数字作废）

1. test 锚=官方 20,152，任何评测先 `assert anchors 相等`；**test 只评一次/行**（多次评估须全部留痕披露）。
2. 选型只用 val；归一化 train-only（用包内 mu/sd）；特征因果（统计右端对齐 τ）。
3. 校准（在线自适应）只用同块 `t ≤ τ−31` 的历史残差，min_hist=20。
4. 单跑数字一律报 `3种子 mean±std`（±std 是 ddof=0 口径须注明）；单跑差 <0.02 = 种子噪声级（跨种子方差 ±0.02-0.045 实测）。
5. 不事后踢种子/不改协议回应 test 结果/不换口径。判据预注册制：先写判据后跑数字。
6. 训练中断 → 从 ckpt 走 VALPRED 回收，产物标 `recovered:true`（单侧保守，可入均值须披露）。

## 7. 雷区清单（Mac 上实爆过 18 条，全部血泪）

1. MPS SDPA+float attn_mask+dropout>0 崩（CUDA 上消失，但 TRL 族保留 DO=0 口径）
2. OUTDIR 未引号被空格劈断（路径含空格时）
3. blkCI 分母 `.sum()` 缺 `axis=1` → CI 塌缩 10000×
4. 负载均衡损失 `float()` 无梯度哑雷（REALBAL 修复版才真均衡；历史"均衡"从未参与训练）
5. 自建前向生成的弹药=废（必须用与训练逐字同脚本的 VALPRED 包装器）
6. **`loop_*_npz` 的 pred 是 level 路径**: `mp=(pred−y)[:,None].mean(1)`，直接 `pred.mean(1)` 得 R²=−2147
7. 系统休眠→GPU 挂死（Windows 上同样会发生；建议训练脚本加每 epoch 落盘 ckpt + 断点续训，或机器设"永不睡眠"）
8. 假收工标记会连环误开下游闸门（链式队列一律用"标记+进程归零"双确认）
9. 环境开关变量定义必须在类构造之前
10. sed/python 改脚本 `#注释` 会吞同行代码（改完必 grep+py_compile）
11. 杀进程先核 PID 再杀；杀队列 bash 必须连子进程 python 一起杀
12. env 开关用 bash 队列脚本（zsh 不分词）
13. `str.replace` 补丁无匹配不报错（改完必 grep 验证）
14. 长生命周期后台哨兵的 cmdline 会污染 pgrep 模式匹配（自匹配钳锁 mpswait 1.5h 案例；模式写法用 `loopfo[r]mer` 括号法或 ucomm 校验）
15. fuse3 校准的合法守卫 = 同块 `t≤τ−31`（`fuse3_final.py:154`）
16. FT/温度宽表通道 raw 与 MA5 口径差 1-14%（正式包统一 raw 不滤波；run4d 已按此）
17. HICA=2×MV 完全共线、HICB 全零——通道消融先合并剔除
18. test 构造性不含 SV 阶跃窗（论文必须披露）；96.5% 目标方差在 blk36/43

## 8. 当前成绩单（Mac 探索版, 20,152 锚, 供对照）

DLinear 0.4383-0.4616 ≈ GRU 0.4880 ≈ TT 0.4875 < iT 0.5636 < TimesFM零样本 0.6424 < refeat1 0.6583 < 机理ridge 0.6730 < LoRA-TF 0.7161 < TRL512集成 0.7321 < **F2b三训练均值 0.7281±0.019**（最佳种子 0.7534）< E1b 线性 0.7385 < 集成 0.7449 < E8 0.7474 < **F2b集成+校准 0.7756** < 融合对照 0.7661/+校准 0.7843。
消融: 教师斜坡+残差框架 +0.054（最关键, 拆掉 0.6992 崩）/ MOL 机理token +0.014 / KAN头≈MLP头（kill-line 判决: KAN 非性能组件, 保留=机理自发现佐证 r=0.999）。
判死不再排: 循环精炼/MoE真路由/强熵正则/d512扩容/L256长上下文/通用非线性(LGBM<ridge)/加性物理注入。
信息墙: 因果协议下限 0.78±0.005（全厂仪表场未来值 0.988 但因果不可得——0.8 需新测量，写展望）。

## 9. 协作流程

- **Windows 侧**: **每完成一项立即 push（禁止攒批）**——单个 run 也单独 commit。格式 `run: <TAG> <mean_dy30_R2>`；代码修正用 `fix: <文件> <一句话>`。**不 push >100MB 文件**（npz 只留 `*_结果.json` + mp 向量压缩 npz，全轨迹 pt 不 push）。
- **Mac 侧（二棒）**: 每 ~15 分钟 pull；新结果 → 从原始 mp 逐位复算 R²/RMSE（不信 json）→ 对照预注册判据 → 在 `docs/audit/` 追加审计行并 push。
- 文件命名: 严格 `{TAG}_结果.json` / `{TAG}.npz` / `{TAG}.log`。
- 争议/协议问题: 双方都在 `docs/audit/` 写 Markdown 并 push，以预注册判据为准；任务分配问题直接问用户。
- **红线**: 不改 `data/`（发现数据问题开 Markdown 讨论）；不重定义判决口径；chronos-2-finetuned 禁用；test 单发。

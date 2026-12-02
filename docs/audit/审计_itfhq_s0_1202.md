# itfhq_s0 独立审计（V106 审计会话，2026-12-02 深夜）

**对象**：臂 `itfhq_s0`（test 均值Δy30 R² = 0.7723935820802228，主张超原单模型纪录 hgbt1v2_s0 0.7531 达 +0.0193）。
训练器副本 `/tmp/v106_itf_e3.py`（= 正典 `/Users/c/v106_github/scripts/v106_it_feat.py` + R729r 斜坡地板 + HQRY 逐 horizon 查询；本次 HQRY=2 / PATCHTOK=0 / FLOOR=1 / TEACH=0 / FEAT=1 / DATA=run5b / SEED=0）。
产物 `'/Users/c/Desktop/v106 new/v1切分/时序大模型_test_v1/itrfeat_itfhq_s0.npz'` + `_结果.json` + `/tmp/v106_itfhq_s0.log`；run commit `2d8d796`。
**定性**：重大结果臂 + 触发"超纪录另报"条款 → 全链审计（数字复算 / 泄漏 / 接线 / 协议 / 对照定位）。审计全程只读；核验脚本与输出存 `/tmp/v106_audit_itfhq/`。

---

## 总裁决：数字可信（无 FAIL 级问题；点估计新高成立，但块级证据 GRAY，须按预注册措辞红线收口）

四条独立理由：

1. **逐位重放闭合（不依赖任何日志或 json 自证）**：我用被审计代码路径 + 官方 checkpoint `itrfeat_itfhq_s0.pt`（state_dict 严格加载 PASS，43 键）+ run5b + 官方锚，在 mps 上重放整个 test 前向：`pred` 与产物 npz **array_equal 逐位相等（max|Δ|=0）**，R² 与 json **Δ=0**（cpu 后端重放 Δ=4.3e-04，属后端噪声，mps 重放归零）。产物确由该代码、该权重、该数据、该锚生成，无事后篡改空间。
2. **教师链闭合**：born `r729r_born.npz` 的 `pred_te/pred_va` 与 git 历史 `4991da9`（早于本臂 6 小时的独立实现 diag_ridge_r729r_mac.py 落盘）`r729r_mp.npz` **逐位相等（max|Δ|=0）**；`mt_te/mt_va/mt_tr` 与我从 run5b PV 在官方锚上现场重算**逐位相等**；教师 val/test R² 复算 = 0.7416205009 / 0.7492998561，与声称 0.7416205/0.7493 咬合；`pred_te == Xte@coef+intercept`（max|Δ|=1.7e-07，float32 存储舍入量级）；α=1（val 网格选出）。
3. **无泄漏路径**：全数据流逐段核查（详见 B 项），未发现任何 τ 时刻之后的信息进入预测；教师仅在 train 拟合（行级代码证据），val 只用于选 α 与早停/选型（预注册允许）。
4. **协议合规**：预注册先于点火且时序闭合（E-2 `05fb95a` 22:25:13 → itffloor 判死 22:30 → E-3 `f850606` 22:32:24 → itfhq 22:38 → run commit 22:39:41）；val 硬门 0.7416205 机械化（0.7589 过门）；test 单发；GRAY 判级如实（我复算 6 块配对 CI 跨零，与 run commit 一致）。

**裁决边界**：0.7724 > 0.7531 的点估计事实成立且复算咬合；但 vs born floor 的 Δ+0.0231 在 6 块配对自助下 CI [-0.0045, +0.0059] **跨零（GRAY）**，6 块中 3 块反向；且该增益是**逐锚重分布型**而非均值位移型（Δmp 均值仅 +0.000145 raw 单位，残差修正与真值相关 r=0.11，详见新发现 #2）。按 E-2 预注册判据 3 的措辞红线，本次"超纪录"只能走"另报"条款路径——run commit `2d8d796` 的措辞（"纪录主张待 s1/s2 正典种子+独立审计确认"）已符合该纪律，本审计即其独立审计环节。

---

## 五项必查逐条

### A. 逐位复算 — PASS
- 重算 `mp=(pred−pv[anchors][:,None]).mean(1)`：`mean_dy30_R2 = 0.7723935820802228`，与 json **逐位相等（|Δ|=0.000e+00）**；`delta_R2_h30`/`dy30_MAE`/`dy30_RMSE` 全部逐位相等。证据：`/tmp/v106_audit_itfhq/audit_A.out`。
- anchors：`np.array_equal(npz.anchors, 官方 20152) = True`；`block == run[A]` = True（6 块：7/8/20/36/39/43）；从 run5b 独立重建的 `anchors_of(2,288)` = 20,152 且与官方逐位相等；train/val 重建 108,586/23,793 与日志一致。

### B. 泄漏审计（最重要）— PASS（四条子项全过）
- **(i) tch 教师列 — PASS**：`TCH_TR/TCH_VA/TCH_TE` 全部来自 `r729r_born.npz` 的 `pred_tr/pred_va/pred_te`；`diag_r729r_full.py` L159 `Ridge(alpha=al).fit(Xz[:ntr], mt_tr)` 仅 train 拟合，L152 `zm,zs = X[:ntr]` train-only z-score，α 由 val 网格选出（预注册允许），`pred_te = r.predict(Xz[ntr+nva:])` 出样本；729 维特征全部由 shift/roll(因果累积窗)/ema(lfilter)/sliding_window（窗尾=τ）构成，无前视。教师段锚对齐：训练器 L38 `ATfull,AVfull,Afull=AT,AV,A` → 恒等映射，assert 咬合；`mt_te` 逐位复算相等即对齐的硬证明。
- **(ii) wcum/anchor_z/窗归一 — PASS**：`wcum` 是 h 的常数函数（`cumsum(H+1−h)/(H(H+1)/2)`，expab L384/L403 同款）；`anchor_z=x[:,-1,0]` 在 WN 前取出 = 全局 z 的 Z[τ]（当前时刻）；窗口 `idx=τ−119..τ` 全部 ≤τ，test 锚块内序号 ≥288 → 零 padding 分支永不触发；Z 标准化 mu/sd 为 run5b 包内 **train-only**（`build_run5b.py` L63-66：`split_i==0`, ddof=0）；FEAT 统计 `fm,fs_=Ftr.mean/std` train-only；特征窗尾=τ（`sliding_window_view(a,121)[alist−120]`）。
- **(iii) born npz pred_tr — PASS**：同 (i)，fit 只见 `Xz[:ntr]`/`mt_tr`；`pred_tr`（108,586 行，in-sample）只作 train 锚的教师输入，不携 val/test 目标信息；`pred_va/pred_te` 与 git 4991da9 逐位相等提供了独立于本次重建的第二重闭合。
- **(iv) HQRY 交叉注意力 — PASS**：`att,_=self.hattn(q,t,t)` 的 key/value = encoder 输出 token（仅窗 ≤τ 的信息，逐样本独立），query = 全局可学习 `hq` + `qteach(tch·wcum)`（教师 ≤τ 信息）；无跨样本注意力、无未来 token 参与。`hhead` 零初始化 → ep0 parity 我在**被审计的 HQRY=2 路径**上独立复测 = **7.96e-09 PASS**（`/tmp/v106_audit_itfhq/replay.out`）；逐字复跑既有探针 `/tmp/v106_floor_ep0check.py` = **6.14e-08 PASS**（`ep0probe.out`），与预注册记载 6.1e-08 一致。

### C. 机制对表 — PASS（与 expAB 正典语义等价）
- `/tmp/v106_itf_e3.py` L137-140 vs expab L307-318：`hq=Parameter(zeros)→normal_(std=0.02)`、`qteach=Linear(1,D)`、`hattn=MultiheadAttention(D,8,dropout=0.0,batch_first=True)`（显式 0，"基底默认 0.5 是雷"已修）、`hhead=Linear(D,1)` 零初始化——逐条一致。
- L161 vs expab L388：`q=q+self.qteach((tch[:,None]*wcum[None,:])[...,None].to(q.dtype))` 逐字一致（含 c-94 的尾维修正）；L162-163 vs expab L389-390 `att=h(q,t,t); corr=hhead(att).squeeze(-1)` 一致；解码 `锚z+tch·wcum+corr` vs expab L395 `path=anchor+tch·wcum+rscale*corr`（rscale=1.0）语义等价；anchor 定义同为 WN 前 `x[:,-1,0]`（expab L338）。差异仅两处且不消费：expab 将非 PV 通道置零而 e3 留 head 输出（WN 空间）——本臂只消费 channel 0（`o[:,:,0]*sd+mu`）。
- floor 接线：`wcum` 线性斜坡与 expab/LF729 同式；ep0=教师斜坡逐位由 B(iv) 双探针证明；**开关全关时 e3 与 floor 副本 init 权重逐位一致（34 键）且前向逐位一致**（`replay2.out`）——E-2 判死的 itffloor_s0 是本臂的有效 ctrl。
- checkpoint 侧证：torch 严格加载指出 `.pt` **恰好多出 9 个键**（hq/qteach×2/hattn×4/hhead×2），无 `pembed.*`（PATCHTOK=0），`fembed` 入维 330=55ch×6（TEACH=0，NFEAT 与预注册一致）；`hq/hhead/qteach` 权重非零（|max| 9.7e-03/7.7e-02/1.9e-01）= 机制真实激活并参与了训练。

### D. 协议核对 — PASS（附一项已确认的披露缺口）
- **test 单发**：日志轨迹 = 训练（15 ep，早停 PAT=6）→ `训练完成 … best_val_mean 0.7589` → 门检查（0.7589≥0.7416205 过，静默）→ **一次** `predict(A,…)` → json 一次 → `总耗时 359s`。代码中 test 只在 L219-225 被消费一次。对照臂 itffloor_s0 的判死出口（L217-218 `SystemExit(1)`）在 test predict 之前，其日志逐行核实 `判死不入test: best_val 0.739664 < 门 0.7416205`，且产物目录**无** itffloor 的 npz/json（仅训练期 .pt）——"判死未读 test"属实。
- **披露缺口确认（已知缺陷，如实记录）**：json `model` 串 = "iTransformer+**R729r斜坡地板+零初始化残差头**+C2特征token330维 (d512, lr0.0003, 仅PV, 窗归一)"——**缺 HQRY/PATCHTOK 开关标注**，与被审计代码现版 mods 行（L226，含 `HQRY逐horizon查询+教师条件化` 分支）不符。根因：e3 副本的 mods 行在本 run 之后（22:39）才修正，本次跑的是修正前的旧标签行（机制代码本身在 run 时已存在——B/C 项的 .pt 键与逐位重放为证）。run commit `2d8d796` 已自我披露"json model串缺HQRY开关标签(披露缺口, s1/s2已修)"。次级噪声：`note` 字段仍是正典文案（"C1核T̂=softplus…"、"vs run7wnM 0.5636"），与本臂无关。

### E. 对照定位 — PASS（机制差可解释）
- itffloor_s0（同基无 HQRY）val best **0.739664** < 门 0.7416205 → 机械判死、test 未读（日志+产物缺失双证）；itfhq_s0 val best **0.7589** 过门 → **Δval = +0.0192** 归因于 HQRY 读出机制。expAB 正典先例：LoopFormer ctrl 均值 0.7319 → expAB 均值 0.7460（逐种子 Δ +0.0187/+0.0141/+0.0095，`handoff_mac_1202/README_交接Mac创新线12-02.md` L11）——同族机制、同方向、同量级。
- test 侧独立复算：vs born floor（pred_te）ΔR² = **+0.023094**（commit 声称 +0.0231，咬合）；6 块配对自助（正典 `v106_fam_ens_sig.py` ci_blk 同款，rng 0，B=10000）Δmp CI = **[-0.004469, +0.005920] 跨零 → GRAY**，与 run commit 判级一致。 corr(mp_model, mp_teacher)=0.9832——模型仍以教师为主干、残差头做修正（残差路径 std=0.054，非平凡但非主导）。

---

## 新发现的雷（均为低危/文本级，不动摇裁决）

1. **预注册文本 bug：wcum"均值 1"表述错误**。E-2/E-3 预注册写 `wcum=线性归一斜坡(均值1)`；实际公式是 **h=H 端点归一**（wcum[30]=1，30 步均值 0.6778；expab L403 注释"h=H时=1"才是对的）。由此 E-2 预注册的"ep0 val = 0.7416（地板）"预期在斜坡解码语义下不成立：我复算 ep0 纯斜坡路径 val R² = **0.6721**（=教师 mp×0.6778）；0.7416205 仅在 h=H 单点解码（wcum 末端=1）下成立。"ep0=教师逐位"应理解为**路径逐位**（探针所验），而非 mp 逐位。方向保守（机械化门比预期文本更严），判据与数字不受影响，但后续引用"ep0=地板 0.7416"时须改口。
2. **增益的块级与机制结构都偏薄**：逐块 Δmp 3/6 反向（块7 −0.0113 / 块8 −0.0075 / 块43 −0.0039；块20 +0.0056 / 块36 +0.0052 / 块39 +0.0288）；按锚加权后全局 Δmp 仅 **+0.000145 raw 单位**——最大正贡献块 36（+0.00211）与最大块 43（10,248 锚，−0.00199）近乎抵消，块 39 逐锚 Δmp 最大（+0.0288）但仅 163 锚、加权贡献 +0.023%。也就是说 ΔR²+0.0231 **不来自 mp 均值位移，而来自逐锚重分布**：残差修正 d=mp−pred_te 与真值 mt 相关仅 r=0.112（corr(mp_model,mt)=0.8885 vs corr(mp_teacher,mt)=0.8754，SSE 降 2.31%）。这类增益对种子/块抽样的方差远比均值位移敏感，GRAY+措辞红线适用，s1/s2 方向一致性是必要收口。
3. **实际落点超出预注册预期区间**：E-3 预注册预期 val 0.744-0.752 / test 0.749-0.756；实际 val 0.7589（超上沿）、test 0.7724（超上限 +0.0164），亦为 R729r 残差探针预算（+0.004）的 ~6 倍。与审计_R729r探针_1202 措辞裁定 #3 自洽（+0.004 是 HGB/MLP 同特征向量消耗上界，非 attention 对原始序列的消耗上界），run commit 科学注已按此口径披露；但"墙位定价偏低"目前只有本臂一个 GRAY 证据，不宜升格为结论。
4. **副本标签滞后于点火**：mods 行在 run 后才修（22:39 > json 22:38），是 D 项披露缺口的根因。s1/s2 已修；建议今后副本"先修标签、py_compile、再点火"。
5. **floor 路径非 PV 通道不重接**（停留窗归一空间）：本臂只消费 channel 0，parity 探针已声明；未来若有臂消费多通道 mp 会立刻踩雷——建议在副本头部加显式 assert。
6. **确认无雷**：checkpoint 键集恰为骨架+HQRY 9 键（无 pembed、无教师特征列），机制开关状态与预注册臂定义逐项咬合；无任何"开关未声明的隐藏机制"。

---

## 审计方法与产物（全程只读）

- `/tmp/v106_audit_itfhq/audit_A.py|.out`：锚重建与官方逐位、json 四指标逐位复算、教师三段 mt/pred 逐位链、git 4991da9 教师向量对表、TCH 映射、wcum/斜坡语义、配对块级 CI（numpy）。
- `/tmp/v106_audit_itfhq/replay.py|.out`：checkpoint 严格加载、hq/hhead/qteach 非零性、HQRY=2 路径 ep0 parity（7.96e-09）、cpu 重放（Δ=4.3e-04）。
- `/tmp/v106_audit_itfhq/replay2.py|.out`：**mps 逐位重放（pred array_equal、R² Δ=0）**、全关开关 e3 vs floor init 权重+前向逐位一致。
- `/tmp/v106_audit_itfhq/ep0probe.out`：逐字复跑既有探针（6.14e-08 PASS）。
- torch 环境 `/Users/c/V106_venv/bin/python`（torch 2.15.0, mps）仅用于重放与 parity；未修改任何源文件/产物；git 仅读取（`git show 4991da9:results_baseline/r729r_mp.npz` 落在本审计目录）。
- 未做全训练复跑：mps 上 index_put/scatter 反传存在非确定性风险，复跑分歧将无法与"种子错误"区分，而逐位重放已闭合"代码↔权重↔产物↔json"证据链，边际价值不足。

—— 独立审计会话 2026-12-02

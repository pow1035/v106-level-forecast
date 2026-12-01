# D 路 · v3 生产脚本对抗审查报告

- 审查对象：`/tmp/v106_loopformer_v3.py`（396 行）
- 对照基准：`/tmp/v106_loopformer_v2.py`（383 行，A 路已审）
- 方法：全文逐字 diff（9 个 hunk，全部列出）+ CPU 可执行验证（`/tmp/v106_audit_final/D_work/t_hmix_resid3.py`，nice -n 10，python -I，把 v2/v3 类体逐字 exec 后做位级断言）+ 在跑实例检查
- 审查时间：2026-12-01 06:00–06:30；未 kill 任何进程、未改任何已存在文件

---

## 0. 全文 diff 清单（v2 → v3 全部改动，仅此 9 处）

| # | v2 行 | v3 行 | 内容 |
|---|---|---|---|
| 1 | 21 | 21 | env 行追加 `HMIX=int(os.environ.get('HMIX','0'))` |
| 2 | 191 | 191 | `__init__` 签名追加 `hmix=0` |
| 3 | — | 206–208 | `elif resid==3:` 新建 `rhead=nn.Linear(D,H)` + `gain=Sequential(Linear(D,32),GELU,Linear(32,1))` |
| 4 | — | 218–222 | `resid==3` 末层零初始化；`hmix==1` 新建 `Conv1d(1,1,5,padding=2)` 并零初始化 |
| 5 | 235–236 | 243–245 | resid 分支：`_rg=(1+0.5*tanh(gain(tp))) if resid==3 else rscale`；返回前包 `_hmixf(...)` |
| 6 | 254 | 263 | MoE 分支返回前包 `_hmixf(o)` |
| 7 | 273 | 282–286 | 默认分支返回前包 `_hmixf(o)`；新增 `_hmixf` 定义 |
| 8 | 285 | 298 | 模型实例化追加 `hmix=HMIX` |
| 9 | 288 | 301 | 脚本级零初始化 `elif RESID==1:` → `elif RESID in (1,3):` |

**锚构造 / train-only 归一化 / 特征窗 / 教师斜坡 / MOL token / 损失 / 指标 / 输出 npz 全部逐字未动**（上述 9 hunk 之外零改动）。

---

## 1. 逐项核查（任务 7 项）

### ① HMIX=1 视野混叠输出层 — **PASS（无未来泄漏）**

- **零初始化真零**：v3:221–222 `nn.init.zeros_(self.hmix.weight/bias)`。可执行验证 T1：`conv w abs max=0.0, bias=0.0`，HMIX=1 与 HMIX=0 同 seed 前向输出**逐位差 max=0.0** → ep0 严格等于基线行为。
- **核方向（重点猎取项）**：kernel=5, padding=2 → 输出点 t 读输入点 t−2..t+2，index 3/4 读"未来" horizon 步（可执行验证 T2：置 weight[0,0,4]=1 后 out[t]=in[t+2] 精确成立；中心 delta=恒等，padding 不变长度）。**但这不构成 P0**：`_hmixf`（v3:283–286）只作用于 `o[:,:,0:1]`——即模型自己同一前向里对 30 个未来步的**预测值**，全部是同一输入窗 ≤τ 的函数；conv 从未接触 X/Y/任何 τ 之后的观测量。数学上等价于对 H 维输出向量做一次 Toeplitz 线性重映射，训练/评估同一路径。对 mt 均值口径：先混叠后取均值，MTAUX 项（v3:339）也作用在混叠后的最终输出上，口径自洽、合法。
- **三处 forward 返回全覆盖**：v3:245（resid）/263（MoE）/282（默认），无遗漏返回路径；`hasattr(self,'hmix')`（v3:284）保证关时零开销旁路。
- **形状**：[B,H,1]→permute→[B,1,H]→conv→[B,1,30]→permute→[B,H,1]，验证通过。

### ② RESID=3 窗口自适应残差增益 — **PASS**

- **g≡1 起步**：v3:219 对 `gain[-1]`（确为 `Linear(32,1)`）零初始化 → tanh(0)=0 → `_rg=1+0.5*0=1.0`。可执行验证 T3：初始 g min/max **恰为 1.0/1.0**。
- **ep0=教师斜坡**：脚本级 v3:301–302 对 `RESID in (1,3)` 零初始化 `rhead` → 残差项 0。验证 T3：输出−(anchor+tch·wcum) **逐位差 0.0**，其余通道全 0。
- **g 只依赖 ≤τ 信息（重点猎取项）**：`tp=t.mean(1)`（v3:241）＝encoder 对输入窗 token+特征 token 的池化，特征窗右端=τ（v3:85 `sliding_window_view(a,121)[alist-120]`），教师列来自 train-only ridge（v3:165，/sd 用 train 统计）。**g 的输入不含任何 >τ 量，无泄漏**。
- **形状/训练路径**：`gain(tp)`=[B,1] 对 [B,H] 广播=每窗口标量旋钮 ✓。验证 T3b：训练 2 步梯度贯通、g 离开 1.0（[0.9949,1.0079]）、无 NaN。
- **load_state_dict**：验证 T4：RESID=3+HMIX=1 的 state_dict（30 keys，含 `hmix.*`/`gain.*`）strict 往返 OK。注意（P2）：只能加载同类构造的 checkpoint，不能把 v2 旧 checkpoint 载入 RESID=3 模型（keys 不匹配）——但各臂均从头训，流程不触此坑。

### ③ TWEIGHT=3 陡变加权损失 — **PASS**

- **符号（np.abs 修复后语义）**：v3:309 `_mts=np.abs(YT[:,:,0].mean(1)-XT[:,-1,0]).std()+1e-6`（train-only σ，np.abs 在取 std **之前**）；v3:333 `_mti=(Y[:,:,0].mean(1)-X[:,-1,0]).abs()`（tensor .abs()）。两侧公式同构（当前锚=X 最后一步、未来均值=Y 窗均值），均取绝对值，符号一致 ✓。
- **量纲/lr**：v3:335 `loss=(E.pow(2).mean(1)*_w).sum()/_w.sum()`——权重和归一的加权平均，总 loss 量级仍≈逐样本 MSE 均值，**lr 有效性不漂移** ✓。
- **只影响训练**：`val_score`（v3:313–319）与 test 指标（v3:378–389）均无 TWEIGHT 路径 ✓。加权用的 mt 来自 `Y`（标签）——训练期合法，非输入 ✓。
- **重要事实**：f2w2 臂实际跑在 **v2** 上（日志 warning 指向 v2:210），而 v3 的 TWEIGHT 代码与 v2 逐字相同（diff 零改动）→ TWEIGHT 臂结果归属于已审代码，v3 无增量风险。

### ④ 默认路径平位（HMIX=0/RESID∈{0,1,2}/TWEIGHT=0）— **PASS（逐位等价）**

- 代码证据：v3 三个新模块全部在条件分支内，且集中在 `__init__` **末尾**（v3:214–222，注释即声明此纪律）；默认路径首个 RNG 消费点是 v3:209 `self.embed=nn.Linear(L,D)`，位于新块**之前**。`nn.init.zeros_` 不耗 RNG。脚本级唯一其他改动是实例化多传 `hmix=HMIX`（v3:298，默认 0）。
- 可执行验证 T5/T5b：把 v2 类与 v3 类分别逐字 exec、同 seed 构造 RESID=0 与 RESID=1（线性）模型——**state_dict keys 相同、逐位差 max=0.0、前向输出逐位差 0.0**。RNG 流完全未被动。
- 附带确认：HMIX=1 时 conv 建在全部 backbone 模块**之后**（v3:220 vs 209–213）→ f2h1 的 backbone 初始化与 v2 同 seed 逐位同分布，跨脚本配对性保住。

### ⑤ 锚/归一化/因果管线 — **PASS（v2 逐字继承）**

- 全文 diff 仅上表 9 hunk，锚构造（v3:52–63，test `anchors_of(2,288)`）、train-only 归一化（v3:33–34, 108–109）、特征窗右端对齐（v3:67 `idx=anchor-(LOOK-1)..anchor`；v3:85 特征窗 [τ−120,τ]）、Y=Z[τ+1..τ+30]（v3:185）、教师斜坡（v3:238–240）、MOL token（v3:36–48）、判决口径指标（v3:378–389，mt=mean(PV[τ+1..τ+30])−PV(τ)，R²(mp,mt)）**零改动**。
- 在跑实例 preamble 与 f2w2 逐字一致：锚 train 108586 / **val 23793** / **test 20152**（官方锚吻合）、特征 312 维、TEACH ridge val 0.7283。
- 雷区③（#吞同行码）：9 个新 hunk 逐一目检，代码均在 `#` 之前，无吞码；文件正常编译运行中。
- 雷区④（blkCI axis=1）：v3 无 blkCI/分母聚合代码，不适用本脚本。

### ⑥ GUARD（MPS+DO>0 地雷）— **PASS-with-caveat（见发现 F2）**

- v2 与 v3 **均无**显式拒启守卫（两文件 grep `GUARD/NotImplemented/sys.exit/assert(DO)` 零命中）。结构性安全：`forward(x,mask=None,ft=None)` 的 mask 参数**从未被使用**（v3:226 定义、227–282 无引用；`self.enc(t)` 不传 attn_mask，v3:234/236）→ SDPA+float attn_mask+dropout>0 的触发条件不存在。f2w2 同设备同 DO 实证跑完 3+ epoch 无异常。
- **注意**：f2h1 进程 env 未设 `DO`（ps -E 确认）→ 走 v3:19 默认 `DO=0.1`。本晨链所有臂一致（q_final.sh/q31 均不设 DO）→ 链内可比；但与正典 F2b 头条（DO=0）**跨链不可比**。

### ⑦ f2h1 在跑实例健康 — **PASS（预兆健康；ep1 未落地）**

- 进程 `37070 /Users/c/V106_venv/bin/python -I /tmp/v106_loopformer_v3.py`，`-I` 在位、nice 生效（state RN/SN）。env 实测：`TAG=f2h1 RESID=1 KANH=1 HMIX=1 MOL=1 INTG=0 LOOPN=3 MOE=0 FEATSET=all126 TEACH=1 MTAUX=0.3 DEV=mps LR=3e-4 PAT=6 EPMAX=30 LOOK=120 WD=1e-4 DATA=/tmp/v106_run4_data.npz`——即 **F2b 骨干 + HMIX**，与队列设计一致。
- 日志（/tmp/v106_qm_1130.log）至 06:18 仍停在 06:00 的张量构建行：**ep1 尚未打印**（f2w2 参考 ep1=403s；f2h1 预计 ~06:07 落地，已滞后约 11 分钟）。进程确认在推进：CPU time 06:12→06:21 从 1:23→2:38 增长，非挂死；无其他 python 训练进程争用 MPS；无 Traceback/NaN。
- preamble 六项全部与 f2w2 逐字一致（见⑤）→ 预兆健康。ep1 数值判据（应 ≈0.70–0.73，参照 f2w2 ep1=0.7093、教师 0.7283）留待落地确认；`/tmp/v106_watch_h1.sh` 守望已在位。本报告不含任何未落地的 test 预测。

---

## 2. 发现表（按 severity）

| # | Severity | 发现 | 证据 | 影响 |
|---|---|---|---|---|
| F1 | — | **未发现 P0**：HMIX 无未来泄漏、RESID=3 的 g 无泄漏、零初始化均严格成立、默认路径逐位平位 | §1①②④ + 验证 T1–T5 | — |
| F2 | P2 | DO 未在 runner 固定，走默认 0.1；两代脚本均无 MPS+DO>0 守卫（靠 mask 参数未使用而结构性安全）。链内一致、与正典 DO=0 跨链不可比；若日后把 mask 接回 `self.enc` 且 DO>0，地雷复燃 | v3:19, v3:226/234; ps -E 无 `DO=` | 可比性口径 |
| F3 | P2 | f2g3/f2stack 用线性 rhead（队列未设 KANH），非 F2b-KAN 骨干 → 与 F2b 头条 0.7534 不可直接比；其合法基线是同 base 的 RESID=1-线性臂 | /tmp/v106_q_final.sh:18,21 | 消融归因口径 |
| F4 | P3 | TWEIGHT/WLOSS 开启时日志标签 `train_mse` 实为加权平均（仅显示语义，不影响训练） | v3:331,335,347 | 日志可读性 |
| F5 | P3 | v3:238 注释"教师z单位mt(未z-score)"已过时——RESID>0 时 v3:165 已 /sd（v2 继承，非 v3 引入） | v3:165,238 | 文档 |
| F6 | Note | RESID=3/HMIX 模型不能加载 v2 旧 checkpoint（keys 不匹配）；各臂从头训，流程不触发 | 验证 T4 | 备查 |

---

## 3. 裁定

- **HMIX 臂结果（f2h1 = F2b 骨干+HMIX=1）：可信** —— 零初始化恒等经位级验证、conv 混叠只作用于同前向共预测的 30 步输出（无 τ 后信息）、三返回点全覆盖、与 v2 backbone 同 seed 逐位同初始化。唯一开口项：ep1 落地数值须落在 ~0.70–0.73（进程已确认活跃推进，守望脚本在位；若 wild/NaN 再升级为 P0）。
- **RESID=3 臂（f2g3）：可信** —— g≡1 精确成立、g 输入仅 ≤τ 窗口信息、ep0=教师斜坡逐位为真、梯度/形状/state_dict 全通。归因时注意 F3（线性头基线口径）。
- **TWEIGHT 臂（f2w2）：可信** —— 已跑在 v2 上且 v3 该路径零改动；归一化保量纲、np.abs 两侧同构、评估不受影响；ep1–3 val 0.7027–0.7093 健康在带内。

**f2g3/f2stack 准许开跑：是**（无 P0）。附带条件：① f2stack 开跑前确认 f2h1 ep1 已健康落地（stack 含 HMIX）；② f2stack 三开关全开，归因只能靠 f2w2/f2h1/f2g3 三元差分，勿与 F2b 头条直比（F3）。

最小修复建议（供监督者决策，D 路未改脚本）：无需修 P0。若采纳 F2，可在 v3:19 后加一行提示级守卫：
`if DO>0 and DEV=='mps': print('WARN: MPS+DO>0 — 仅当 encoder 未接收 attn_mask 时安全',flush=True)`

---

### 附：可执行验证摘要（/tmp/v106_audit_final/D_work/t_hmix_resid3.py）

```
T1 conv w/b absmax=0.0；HMIX=1 vs =0 输出逐位差 0.0          → 零初始化恒等 ✓
T2 weight[.,.,4]=1 → out[t]=in[t+2] 精确；中心delta=恒等；padding 不变长 ✓
T3 gain[-1]=Linear(32,1) 全零；输出−教师斜坡逐位差 0.0；初始 g min/max=1.0/1.0 ✓
T3b 训练2步 loss=1.6844，g→[0.9949,1.0079]，无 NaN           → 梯度通 ✓
T4 RESID=3+HMIX=1 strict load_state_dict OK（30 keys）        ✓
T5/T5b v2 vs v3 默认路径与 RESID=1 路径 state_dict/前向逐位差 0.0 → RNG 平位 ✓
```

# 预注册 itfself + itfxval：无线性纯 ITF 双臂（2026-12-03，用户令"把线性拿掉再做创新"；先于点火锁死）

## 目标重申（用户 13:1x 指令）
把线性 ridge 从链路**彻底拿掉**，在纯网络链路上创新——突破只能来自这里。ridge 已证组件的两个架构
角色（残差分解的独立强先验 + 查询条件化信号）必须由**非线性网络组件**重建，而非检索（今日已证值空）。

## 臂 A `itfself_s0`：单网络自基线双头（首选，1 跑）
- 机制：encoder 后加 Δy30 均值头 dhead=Linear(D,1)（零初始化，全 token mean-pool 读入）。
  **stop-grad 分解强制专业化**：Δ̂ 头只被 L1=(Δ̂−mt_z)² 训练（学"可预报主体"，补 ridge 角色）；
  残差头 corr 在 **sg(Δ̂)·wcum** 路径上学增量（补残差角色）；查询条件化注入 sg(Δ̂)·wcum（补条件化角色）。
  链路 = 窗口→encoder→{Δ̂头, corr头}→输出，**无任何线性模型**（ridge 数组仍加载但 forward 不消费，
  VALGATE=0.7416205 保留=纯链系统级必须打赢它换掉的 ridge 自身 val）。
- 臂定义：e3 副本 /tmp/v106_itf_sb.py，exact-replace 6 处（env+__init__ dhead / forward dhat 计算 /
  floor 分支 tch→base 三用点 / train loop L1 / json 标签）；env SB=1 HQRY=2 FLOOR=1 其余逐字同 itfhq_s0。
- loss = MSE路径(30步均匀) + (Δ̂−mt)²（权重 1.0 固定，不 val 调）。
- ep0 = 平线锚点（Δ̂=0, corr=0）——本臂为替换架构，无对正典 parity 主张；SB=0 默认路径须与 e3 逐位一致
  （结构性：不建 dhead 不动 RNG）。
- 判据：best_val ≥ 0.7416205 才读 test；主判决 vs itfhq_s0 同种子配对 6 块 CI 三级；**Δ>−0.005 即视为
  "无线性纯链可达性"成立的信息**（用户目标位），Δ>0 → s1/s2 正典化。
- 风险预注册：①Δ̂ 头从零学起，早训练条件化噪声大（PAT=6 内不收敛则 val 门拦）；②同 encoder 双头可能
  分工失败（Δ̂ 与 corr 塌缩到同函数——stop-grad 已阻断梯度耦合，属结构性防护）；③均值头读 d512 池化
  token，容量可能低于 729 维 ridge——这正是实验要回答的问题。

## 臂 B `itfxval_s0`：交叉拟合深网络地板（臂 A 判决后点火）
- 机制：修复 itfdist 已定位的死因（in-sample 地板污染→残差目标归零）。k-fold 交叉拟合：train 锚分 3 fold，
  每 fold 模型（正典配置，fold 训练集=其余 2/3）预测自己 fold 的 train 锚 → **train 侧地板诚实**
  （ridge 地板能用正因平滑不记忆，深网络用交叉拟合获得同性质）；val/test 地板 = 3 fold 模型均值
  （全部 out-of-sample 诚实）。地板=npz 同格式（标量 Δy30 预测），学生=itfhq 正典重训。
- 成本：3 fold × ~6min + 学生 1 跑 ≈ 25min MPS。
- 判据：地板自身 val ≥ ridge 0.7416205（深地板必须先换掉线性地板）→ 学生 best_val ≥ 地板 val →
  test 单发 → vs itfhq_s0 配对 CI 三级；目标 = 纯网络链 ≥ 线性链。
- 风险预注册：①fold 模型（2/3 数据）弱于正典（地板 val 预期 0.74-0.76）；②蒸馏天花板论证
  （集成⊇单模型残差）可能压学生上限至 ≈深集成水平——本臂的科学价值恰在检验该论证在"无线性"条件下
  是否仍成立。

## 纪律
两臂各自 test 单发；判据锁死；正方向 s1/s2、2/2 同向 commit；坏结果 subagent 归因。

## 臂 A 判决追加（14:2x）：`itfself_s0` val 门判死 + 归因分解（信息缺口定位）
best_val 0.7002（ep6）< 0.7416205 系统级门 → test 未读（预算保住）。全 val 分解（探针 v1 传 tch=None
走错分支的 −0.23 作废，权威数=训练 val_score）：**dhead 标量 Δy30 预测 val R²=0.7000**（距 ridge
−0.0416），corr 头在系统均值上净贡献 +0.0002。**定谳：纯链缺口 = 长记忆信息（ridge 的 729 维特征含
8192min 级记忆，encoder 感受野 120min），非架构缺陷**——corr 在 ridge 基线 +0.023 / 自基线 +0.000 的
锐利对照证明 encoder 信息已全额倒给 dhead。**纯链路径 = 输入侧注入长记忆**：phtok 相位 token
（跨周期采样 τ−kP）正当位，Stage 2（交叉拟合深地板）次之。dhead 0.7000 本身 = "单网络 120min 感受野
可逼近 ridge"的实证，为 phtok 注入后翻越 0.7416 提供了直接依据。

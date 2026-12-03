# 预注册 itfphtok + itfregtok（2026-12-03，用户令"同级别创新"；先于点火锁死）

## 背景：创新量级对标（Transformer创新点汇总.md）
移植标准：①不撞 20+ 死臂；②纯链兼容（无线性模型）；③有本会话诊断证据支撑；④CI 消融定价。

## 臂 5 `itfphtok`：PhaseFormer 式跨周期相位 token（主抄，tokenizer 层）
- **机制**：不做 patch、不喂陈旧密窗（LOOK=720 已死）——按周期 P 在**同相位历史位置**稀疏采样：
  token_phase = Linear([pv_z(τ−P), pv_z(τ−2P), pv_z(τ−3P), pv_z(τ)−pv_z(τ−P)])（4 维→D，LN），
  单个相位 token 加入 encoder（token 6→7，最小稀释面）。相位斜率项编码"本周期内动力学位置"。
- **证据支撑**：本会话相位饥饿诊断（分块主周期中位 1490min/P25-75=539-5711，S=120 覆盖 0% 块）；
  canonical 中相位特征边际≈0 恰因 ridge 长特征已携带——纯链无此奢侈品，相位 token 是纯链的新信息源。
- **配置**：P ∈ {720, 1440} 两臂（itfphtok720_s0 / itfphtok1440_s0，val 选优 → 只有胜者读 test 单发；
  失败者 test 不读）。跨 run 零填充语义同 make_w（位置 <run 起点置 0）。
- **ep0 parity 修正**：本臂为**加性信息臂，无 parity 主张**（新 token 作为 attention key 即使零值也重归一
  softmax 扰动基座输出；canonical 的特征 token 同为无 parity 的加性输入）。pembed 常规 init。
- **实现**：e3 副本 /tmp/v106_itf_ph.py：数据侧采样块 + __init__ pembed(PHTOK 维) + forward 拼接 3 处 exact patch。
- **判据**：val 门 ≥0.7416205；主判决 vs 基座（itfself_s0 若已正典，否则 itfhq_s0）同种子配对 CI 三级；
  Δ>0 → s1/s2。**消融义务（用户令"创新要有贡献"）**：胜者须跑 no-phtok 配对（即基座自身，已有）+
  phtok 拆除抽查（若基座升级则重定价）。
- **风险预注册**：①token 6→7 稀释（ch9 死因）——单 token 最小面，若 Δ<0 按设计负结果封卷；
  ②周期选择 P 固定两档（不做 P 网格，防 val 过拟合；P=1440 对年轻 run 深零填充）；
  ③纯链内相位信息可能仍不足（itfphase 标量探针边际≈0 的非线性版翻案机会）。

## 臂 6 `itfregtok`：寄存器 token（次抄，注意力分配层）
- **机制**：2 个可学习寄存器 token（init normal 0.02）拼接进 encoder 输入（token 6→8），为注意力提供
  全局信息"泄压"位，降低通道 token 互扰（ViT register/ROSE 先例）。
- **实现**：e3 副本 /tmp/v106_itf_rg.py，2 处 exact patch（__init__ 参数 + forward 拼接）。
- **判据**：同上（vs 基座配对 CI）。风险：稀释（ch9 同款）——若 Δ<0 封卷。

## 纪律
两臂各自 test 单发（phtok 双配置中仅 val 胜者读）；预注册先于点火；正方向 s1/s2、2/2 同向 commit；
全部在纯链程序内（基座=itfself 或其后继），不回线性链。

## 追加 v2 家族注册（14:4x，先于 v1 数字；副本 /tmp/v106_itf_ph2.py，SMOKE 已过）
**生效条件：v1 胜者（P∈{720,1440}）val < 0.7416205 门**（v1 若过门则 v2 家族仅在正典化消融语境下考虑）。
v2 旋钮（全部 val-only 选型，任何配置过 0.7416205 门才花该配置的 test 读数）：
- **PHK**：偏移点数 k=1..PHK（v1=3；v2 候选 {6, 10}——更深记忆）
- **PHCH**：相位采样通道 {PV, PFT=PV+FT_1040, PFTT=PV+FT+TIC}（出料流量/温度的跨周期相位）
- **PHSKIP**：dhead 直连相位原始特征（标量头保证吃到长记忆——直接攻 itfself 定位的"信息倒不全"缺口）
- **P2 双周期 token**：两档周期并存（2 token）
- **val 迭代预算声明**：v1+v2 全部配置的 val 探索不限次（val 免费），test 读数只在**首个过 0.7416205 门
  的配置**花一次；若 v2 全族仍不过门，则纯链结论如实记录（0.70+相位增益 vs 0.7416），Stage 2 交叉拟合
  深地板（itfxval，fold 教师=当时最优纯链形态）接管。
- 已知装饰性瑕疵：ph/ph2 副本 print 文本"特征4维"为陈旧文案，实际维度 PHtr.shape[1] 驱动（无功能影响）。

## 追加判决（14:5x）：`itfrefine2_s0` 机制激活 PASS、设计负——精化轴机制级封卷
hhead2 范数 **0.594 ≫ 0.01 硬门**（refine1 的 3.4e-5 → 结构化 init 完全治愈梯度饥饿，抗饥饿通法实证）；
val 0.7552 < 正典 0.7589，test 单发 **0.7651**，vs itfhq_s0 配对 **Δ=−0.0073** CI[−0.0168,+0.0122] → DEAD。
归因：round-2 与 round-1 读同源 encoder token，30 查询的修正空间已被第一轮吃完（与 TIA 同构）。读出精化轴从"未测试"升级为"机制级测试过、负"。seeds 不烧。phtok 选型自动接力中。

# 预注册 itftc: 变量 token 内部时序编码（2026-12-02，点火前锁死）

> 用户指令"对 Transformer 内部架构必须做出有贡献的创新"的直接响应。副本 /tmp/v106_itf_tc.py（4 处 exact patch，py_compile 过；dwconv 零初始化 → ep0=SOTA 逐位恒等，构造性保证无需运行时 parity）。

## 机制（encoder 内部/嵌入层，本会话第 4 个架构创新）
iTransformer 的变量 token 由单个 `Linear(LOOK→D)` 压平 120 步序列——**时间结构（斜坡/阶跃/振荡局部模式）在进 encoder 前被摧毁**，这是反转架构的已记载结构缺陷。修法：深度可分离 1D 卷积分支（k=7，逐通道 groups=C，零填充，零初始化）与线性投影**并联**作用于（窗归一化后的）窗口序列：`x ← x + dwconv(x)`。无新 token（patch 轴死因不同源）、无 attn_mask（MPS 安全）、因果干净（零填充非真实未来值）。

## 臂定义
`itftc_s0`: itfhq 配置逐字 + `TEMPCONV=1 KC=7`，SEED=0，DO=0.1。

## 判据（数字落地前锁死）
1. val 硬门机械化（≥0.7416205）。
2. 主判据: vs itfhq_s0（0.7724）同帧配对块级 CI 三级判级。
3. **激活核查（必做）**: dwconv.weight 范数 >0（零初始化起步，若停在 0 = 分支未学习，臂降级"未测试"并给复活前置——参照 bias 门教训：信号量级放大）。
4. 升级条款: GRAY/PASS 且激活 → s1 复跑 2/2 同向才 commit 正结果；DEAD 且激活 → 设计死封卷；DEAD 且未激活 → 未测试归档。
5. test 单发: 终点一次。

## 产物
`itrfeat_itftc_s0_结果.json` + npz + /tmp/v106_itftc_convnorm.json。

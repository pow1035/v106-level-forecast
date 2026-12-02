# 预注册 itfsnap: 训练内快照集成（2026-12-03，点火前锁死）

> 家族先例: SNAPK/f1dsw（LoopFormer 上 +0.006）；ITF 从未跑过。副本 /tmp/v106_itf_snap.py（e3 副本派生）。

## 机制（训练侧方法创新，第 7 臂）
同一训练保存最后 K=6 个 epoch 的模型快照（内存态，不落盘），推理时对 K 个快照各做 test 前向后取均值 mp——**单次聚合 test 读数**（val 硬门照旧对 best_val 生效；快照选择不碰 test）。

## 臂定义
`itfsnap_s0`: itfhq 配置逐字 + SNAPSHOT=6，SEED=0。

## 判据
1. val 门机械化（≥0.7416205）。
2. 主判据: 快照均值 mp vs itfhq_s0 配对块级 CI 三级判级。
3. 附加披露: 快照均值 vs 该 run 的 best-ckpt 单点（同一次训练内的配对，零种子混杂）。
4. 正向 → 与 6 种子集成叠加进 fuse6 池；负 → 方法封卷。
5. test 单发: 聚合向量一次。

## 产物
`itrfeat_itfsnap_s0_结果.json`（含快照均值与 best 单点双数字）

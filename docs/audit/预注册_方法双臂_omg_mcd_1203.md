# 预注册: 方法创新双臂 OMG ω(τ) 损失加权 + MC-Dropout TTA（2026-12-03，点火前锁死）

## 臂 1: `itfomg_s0` — ElasTST ω(τ) 对数视野加权损失（训练侧）
- 文献锚: 协同板 C5-P0（ElasTST NeurIPS24）；f1w 在 LoopFormer 上已证 H5 +0.036（ITF 上从未跑过）。副本 /tmp/v106_itf_omg.py（3 处 exact patch，py_compile+SMOKE 过，机制标签已核）。
- 机制: 30 步 PV 损失乘 `1+OMG·(w_h−1)`，w_h = clamp(ln(30/h), 0.1) 归一均值 1，OMG=1.0——对短视野（对均值目标最难的步）加权。
- itfhq 配置逐字 + OMG=1.0，SEED=0；val 门机械化；判据 = vs itfhq_s0 配对块 CI 三级 + 总 R² 不塌（f1w 先例：H30 有 −0.010 取舍）。

## 臂 2: `itfhq_s0` MC-Dropout TTA（推理侧）
- 机制: 已训好的正典 ckpt 推理时保持 dropout 开启（DO=0.1），K=32 次随机前向取均值——经典 MC 积分贝叶斯近似，零训练成本，部署章节方法贡献。副本 /tmp/v106_itf_mcd.py（testpred 模板派生，py_compile 过）。
- 判据: vs itfhq_s0 确定性前向（0.7698/0.7724 均值口径）配对块 CI；分级同三级；正→纳入部署配方（与集成可叠加）。
- 披露: TTA 是新预测向量 = 一次新 test 读数；基线数字复用已读值。

## 纪律
两臂各一次 test 读数；判据先于数字；结果入 results_itf.tsv。

# 预注册: FREQ 频域 token（最后一个未扫轴）— 12/05

## 动机
设计空间地图最后标注的未探角落（stop hook 点名）。频域线的文献参照: FITS(rFFT 复数域线性)、
CycleNet(周期向量已判 RCF 轴关闭)。本臂=频域**token 化**: PV 窗 rFFT 幅度谱(去 DC 前 30 频点)→
第 7 个 token 进 encoder。+1 token 是 PATCHTOK(+19 大负 −0.0261)教训下的最温和探针。
频域与自相关 0.986 的准周期呼应——周期信息 RCF 相位式没吃到, 频域 token 换一种喂法。

## 判级
- env: `FREQ=1 FREQK=30 SSB=1 SSBPART=both FLOOR=1 HQRY=2 SEED=0`, vs SSB s0 0.7806 同种子配对。
- ≥+0.004 → 频域轴存活; 带内 → 频域信息被时域 token 冗余; 负 → 频域轴封卷, 设计空间地图全闭环。
- 预算: 1 次 test 读数（/goal 授权链, stop hook 点名发射）。

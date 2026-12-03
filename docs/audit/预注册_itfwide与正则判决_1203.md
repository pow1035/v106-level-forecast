# 预注册 itfwide（wide-and-deep 输出端线性宽路径）+ 正则族判决（2026-12-03，先于点火锁死）

## 一、正则化决策臂判决（wd3 / do15，均已收工）
- **itfself_wd3**（weight decay 1e-3，SB 基座）：best_val **0.703925** < 门 0.7416205，门死，test 未读。对裸 self 0.7002 仅 +0.0037 = 重训噪声带（±0.02）内。
- **itfself_do15**（dropout 0.15，SB 基座）：best_val **0.700151** < 门，门死，test 未读。对裸 self ±0.000，纯噪声。
- **判决：正则化假设第一档证伪，WD/DO 族封卷。** 证据结构：裸网 0.7002 < 自身输入特征线性读出 0.7236（缺口 +0.023），WD 加深、DO 加深都收不回 → 缺口**不是**正则/优化调度问题。

## 二、证据综合 → 通路诊断（本会话全部判决的完整推理）
| 证据 | 数字 | 含义 |
|---|---|---|
| 裸网（纯链自基线，SB）val | 0.7002 | 端到端训练后总分 |
| 裸网自身输入特征线性读出（F330 linear） | 0.7236 | 网络低于自己特征能线性达到的 +0.023 |
| 55ch 长窗统计线性读出（ridge 基线） | 0.7416 | 网络没见过的信息还值 +0.041 |
| 5 次长窗注入（token 6→7/8、LOOK720、P720/P1440） | 全负 | **经 encoder attention 瓶颈注入 = 稀释** |
| 输出端加性路径（anchor+wcum+残差头，canonical） | 0.7672 test | **输出端加性路径 = 唯一被证明的活路（+0.06）** |
| WD/DO 双臂 | ±噪声 | 缺口不可由正则回收 |
| SWA/snapshot/MC-dropout | 旧线封卷 | 权重平均族无购买（短训练无平坦区） |

**推理链**：网络欠线性信号是**信息通路问题**——330 维统计特征被压进 6-token attention 瓶颈后，线性可提取成分被混合破坏（与 ICLR26 时序注意力低秩理论一致：attention 对线性成分欠服务）；注入路线 5 连败同因（信息过瓶颈必稀释）。唯一实证的插入点是**输出端加性路径**。

## 三、臂 9 `itfwide`：wide-and-deep 输出端线性宽路径（主臂，通路创新）
- **机制**：在 per-horizon 残差读出处并排一条**联合训练的线性宽路径** `corr += wskip(ft)`，`wskip=nn.Linear(NFEAT,30)` **零初始化**。与 deep 路径（encoder+逐 horizon 查询交叉注意力）同 optimizer、同 loss 端到端反传。**这是网络内部一层，不是外部拟合模型**——满足"架构里全是 transform 学到的东西"约束（对比：canonical 的 ridge ramp 是外部拟合后冻结的）。
- **攻击面**：绕过 attention 瓶颈为线性可提取信号建立直连梯度通路；回收实测 +0.023 缺口，并直取 ridge 级 +0.041 中网络从未见过的长窗部分（WEXT 配置）。
- **配置分解（归因设计）**：
  - **a 臂 `itfwide_s0`**（WEXT=0）：wskip 输入=现有 330 维统计特征。归因 = 输出端 skip 对缺口的回收量。
  - **b 臂 `itfwide_wext_s0`**（WEXT=1）：追加长窗统计特征（W∈{240,480}×55通道×[mean,slope,std]=+330 维→660），宽路径与特征 token 共享扩展特征。归因 = 长窗信息经直连通路的增量（b−a）。
  - 两臂均 VALONLY；val 选优；只有过 0.7416205 门的配置花 test 读数（单发）。**预期 ≥0.02（噪声带之上）**：a 臂上限 +0.023，b 臂上限 +0.041。
- **实现**：/tmp/v106_itf_wd.py（sb 副本）：①build_feats 追加 WEXT 长窗统计（与原特征同语义：原始单位、因果窗、负索引回卷同款）；②__init__ wskip 零初始化；③forward hq 分支 `corr=corr+self.wskip(ft)`；④val 预测保存（门死臂配对 CI 用）。SMOKE 双配置全绿（330/660 维确认，端到端训练→val→门→test 全路径）。
- **判据**：主判决 = vs 裸 self（0.7002）同种子配对 CI（val 预测块级）；门 0.7416205；正方向且过门 → test 单发 + s1/s2（2/2 同向才 commit 正典化）。
- **风险预注册**：①wskip 与特征 token/encoder 冗余——若 Δ≈0 则"瓶颈稀释"诊断被证伪，通路轴记录负结果；②WEXT 长窗与 330 特征共线——Adam+WD 下线性层共线稳健（ridge 类行为）；③负索引回卷（序列头 t<W−1 的锚）为原 330 特征既有语义，非本臂引入，披露不新修；④零初始化梯度直连（wskip 梯度不经过任何未训练上游）——无梯度饥饿风险（与 refine2 hhead2 事故的本质区别，hattn2 当时读的是未训练上游）。

## 四、代码审计披露（mr.py 点火前 bug 批次，全部修复后 SMOKE 全绿才放行）
1. **5 处调用点参数超载**（forward/predict 签名加 mo_id 后调用点未同步）：train 循环、predict 内部、val_score、valpred、test 共 5 处 → 全改 keyword `mo_id=`/`mo=`。
2. **s30 路由特征漏 `,0`**：`Z[slice].std()` 跨 5 通道整体 std 而非 PV 通道 → 修正。SMOKE 簇大小随之变化 [595,643,17,745]→[643,711,165,481]（最小簇 8.25%>2% 安全线 ✓）。
3. **门只挂 FLOOR**：SB 模式无条件读 test 风险 → PATCH-C 门对全部非 SMOKE 模式生效；另加 PATCH-B val 预测保存（门死臂配对 CI 数据基础，itfself 系此前缺失）。
4. **流程 bug（自我审查）**：此前 mr.py "SMOKE passed" 只核对了打印行，训练段从未跑通——**流程修正：SMOKE 必须完整跑完训练→val→（门）→test 全路径并核对最终 json**。

## 五、排序与在跑
在跑链（b1gcrsrzf）：itfmoe_reg_s0（mr.py 修复后 full，门把守）→ itfhq_d768 ×3 种子。链毕自动接：itfwide_s0（VALONLY）→ itfwide_wext_s0（VALONLY）→ 判决。预注册先于点火。

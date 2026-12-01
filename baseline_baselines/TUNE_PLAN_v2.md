# V106 baseline 调参网格报备（v2 规则, 2026-12-01）

> 规则来源: Mac 审计站转发「baseline 调参规则 v2」, 用户已拍板。
> 流程: 网格先报备（本文档）→ tune seed0 只看 val → 冻结最优配置 → 4 种子 → test 各评一次。
> 禁止看 test 调参: tune 运行代码级跳过 test 评测 (`skip_test=True`, json 无 test 字段)。

## 统一改动（所有深度模型）
- lradj: **fixed**（禁 type1 每 epoch 折半——7ch iT val 轨迹已证 ep9 起死训）
- patience: 4→**6**; epmax 30 不变; bf16 autocast 不变
- 架构 = TSLib 官方原样; 输入 = 7 通道不变; 全局 z-score(train mu/sd) 不变
- json 新增 config 块: lr / lradj / d_model / loss_mode / norm / amp / grid_key / tune_provenance

## 网格（每模型 tune seed0 一次, val 选优冻结）

| 模型 | 网格 | 备注 |
|---|---|---|
| DLinear | lr 1e-3 固定, moving_avg 25 | Mac 已知好参, 仅去 type1 |
| LSTM | lr {1e-3, 3e-4} × hidden {128, 256} | torch nn.LSTM 2 层 |
| PatchTST | d_model {16, 64} × lr {1e-4, 3e-4}, e3, patch16/stride8, d_ff=128, heads 4/8 | 官方 ETT 架构 |
| iTransformer | (d512, d_ff512, lr 3e-4) vs (d128, d_ff128, lr 3e-4) | Mac 配置 vs TSLib ETT 配置 |
| Transformer | lr {1e-4, 3e-4} | 官方 ETTh 配置不动 (d512/ff2048/e2) |
| Informer | lr {1e-4, 3e-4} | 同上 |
| Ridge | 无网格（确定性闭式解, alpha 已在 val 选过） | 保持 |

共 15 个 tune run（seed0, val-only, ckpt 落 results/tune/）。
冻结后: seed0 复用 tune ckpt 只评 test（同一次训练, test 只评这一次）+ seeds 1-3 全新训练评 test。

## 预期管理（Mac 站备注, 如实转达）
- iT 7ch 预期 0.53-0.56（不到 Mac 23ch 的 0.5636 是通道数差异, 双报注明）
- LSTM 调后散布 ±0.02-0.04（正常, Mac 深度家族实测; 现在小散布=早停假象）
- PatchTST 调后预期 0.45+（现在 0.3982 = d16 太小 + 调度死）
- 已排除勿再试: LOOK 256/512; DLinear 除窗 std

## 与旧默认配置跑的关系
v2 规则前已完成的 16 个 run（type1 折半 + 官方默认 lr）保留为「default-config 参考行」,
正式表以「7ch tuned」行为准。两行并排, 配置差异已在 json config 块记录。

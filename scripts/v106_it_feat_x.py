# 尝试臂脚本 (基于 refeat1 定稿基线 v106_it_feat.py 逐字复制, 差异仅: ARM 环境变量选择的特征扩展)
# ARM=base(定稿复刻) | mscale(统计加密13统计/通道,273维) | svev(SV事件+dev持续,130维) | teach(TEACH=1,蒸馏token)
#        | fhead(特征token直读头: 绕过attention的线性读出通路,零init残差式,即"岭回归成为ITF头的一个特例")
#        | fraw(原生729维直读: Linear(NFEAT→H)直接读ft, 绕过fembed 512瓶颈=岭回归完整函数类入ITF) | fpost(attention后特征token读出, encoder混合信息获得出口) | dAux(Δ辅助损失)
# 纪律: 单变量归因, 3种子, 预注册 Δ>=+0.01 vs refeat1 0.6482
# fhead臂预注册: 同特征对照=e1b+r5b 3种子均值0.6840, 门=Δ>=+0.01 (头改动的单变量归因); 战略标记=R1569岭回归0.7507 (只报告差距,非本刀门)
# fraw臂预注册: vs 基线0.6840 门Δ>=+0.01; 兴趣点=与v2(fembed路径读出,0.7069±0.0032)谁更强→瓶颈2是否为真 【已裁决: 否决, 0.7075/0.6974 低于v2同种子】
# fpost臂预注册: vs v2 0.7069 门Δ>=+0.01 (贪心: 叠加在当前塔顶上) 【已裁决: 未过门, 均值0.7110 Δ=+0.0041, 披露行留档】
# dAux臂预注册: vs v2 0.7069 门Δ>=+0.01; ★披露: 损失函数改动(偏离Mac正典纯PV-path-MSE), 单变量=训练目标对准判据(岭回归0.7507的训练条件), β=DAUX_BETA默认1为设计常数 【已裁决: 否决, 三种子-0.006/-0.022/-0.015 全负】
# newtok臂预注册: vs v2 0.7069 门Δ>=+0.01; 单变量=run5b新13通道从78维统计摘要升格为完整120min变量token(ft不动); 依据: 诊断diag_表征线性天花板(v2表征线性上限仅0.286→深度通路才是主体→给attention直接看新通道原始曲线)
# gatt臂预注册: vs v2 0.7069 门Δ>=+0.01; 附加验收=训后探针attention必须活着(至少一层logits std>0.01且跨样本std>0.001); 依据: diag_attention_probe(v2的q/k被wd驱动到精确0=均匀驻点死亡; softmax死亡不可逆, 余弦式按构造免疫: q/k L2归一化后范数恒1, wd压力经τ指向远离均匀) 【已裁决: 双门FAIL, 死亡复现(权重被归零矩阵), 三形态定谳=交互贡献≤0】
# csanc臂预注册: vs v2 0.7069 门Δ>=+0.01; 单变量=线性锚的训练方式(SGD共训→交替闭式重解); 设计缺陷依据: 同一729特征同一漂移目标, 独立闭式解=0.747-0.7507 vs fraw联合SGD版≈0.70 — 差的0.04是SGD共训(非平稳目标互追)偷走的, 线性分量永远到不了凸最优 【已裁决: 三种子0.50-0.56横盘阵亡, 且暴露更深层bug——见gza】
# gza臂预注册: vs v2 0.7069 门Δ>=+0.01; 单变量=锚的加法不再乘窗口sd_w(全局z直加); 设计缺陷依据: 窗口sd逐样本剧变(0.05~0.5), ×sd_w把线性可解的岭回归目标变成被1/sdw随机放大的非线性目标→fraw从构造上不可能表达岭回归解; 残差锚本不该拖入窗口z语义(×sd_w是绝对液位重接的约定, 残差无窗口量纲)
# noattn臂预注册(12-02晚·归因刀, gza2塔顶0.7670之上): 非增益门=归因判据 — 均值|Δ|<0.005→当前attention在干净锚基座贡献≈0(深度+0.016全来自token内FFN, encoder创新需另起炉灶); Δ≤-0.005→当前attention有真实贡献(复活头寸=|Δ|), 创新方向=增强而非替换; 单变量=self_attn→恒等(输出全零, FFN全保留, token零交换)
# revqk臂预注册(12-02晚·复活刀): vs gza2 0.7670 门Δ>=+0.005; 附加验收=训后探针attention活着(logits std>0.05且q范数>1); 单变量=attention全部参数weight_decay=0(死亡机制=q/k被wd单向压至精确0→softmax(0)=均匀驻点不可逃, gatt死亡复现在案)
# mstok臂预注册(12-02晚·时序表征刀): vs gza2 0.7670 门Δ>=+0.005且≥2/3种子为正; 单变量=变量token分词器加多尺度深度卷积 bank(k∈{3,7,15,31}×G8→GELU→时间池化→零init线性→512); 依据=noattn归因刀(混合≈0, 深度+0.016全在token内FFN→瓶颈=每通道单把Linear(120→512)静态投影, 时窗局部形态无归纳偏置; PatchTST同型论据); 零init残差=起点≡基线逐位, conv bank创建于共享模块之后(RNG配对) 【已裁决: FAIL +0.0001, 池化统计与锚冗余】
# spattn臂预注册(12-02晚·稀疏注意力刀, 用户指定方向): vs gza2 0.7670 门Δ>=+0.005且≥2/3正; 双要素包=softmax→entmax15(α=1.5, 精确0=逐样本通道剔除; Crisp/AST先例但variate token上无人做) + q/k投影wd豁免(探针实证: wd压死q/k权重矩阵→偏置主导→方向恒定→均匀, 不豁免必死; v/out保留wd防revqk式过拟合); 附加验收=训后探针attention必须稀疏且活着(熵<均匀, 有精确0, 跨样本std>0.01)
# hyft臂预注册(12-02晚·混合注意力刀=特征记忆交叉检索): vs gza2 0.7670 门Δ>=+0.005且≥2/3正; 设计=var token为query对fembed(ft)内容8组K/V做cross-attention检索(零init输出投影=起点≡基线; NeurIPS2024 "Are Self-Attentions Effective?" 论据: self-attention弱而cross-attention有价值); 攻击空白: 729维机理特征目前只被fhead/fraw线性使用, 深度栈从未非线性看过它; 附加验收=检索权重跨样本std>0.01
# rffa臂预注册(12-02晚·闭式锚非线性升级刀): vs gza2 0.7670 门Δ>=+0.005且≥2/3正; 单变量=闭式锚解空间[729→729+256RFF](随机傅里叶特征固定映射, 种子相关不训练, σ带宽4候选val闭式解自动选定); 依据: SGD容量三刀全灭(mstok/nel3/nlr3=饱和是SGD不可及的非线性), 闭式路径每次精确交付→把RBF核岭回归装进ITF(Deep hybrid neural-kernel networks同构; RFF-KRR ICML2017保证); 锚仍requires_grad=False+每epoch交替重解(五bug教训全适用)【已裁决: FAIL −0.0119, 核非线性无泛化价值】
# r5f臂预注册(12-02深夜·信息杠杆刀): vs gza2 0.7670 门Δ>=+0.005且≥2/3正; 单变量=run5b全部55ch(去重vs run1宇宙21ch)×6统计入ft→闭式锚解空间扩容(~729→933), 温度通道首次进入特征宇宙;
# 依据: 尸检后确认缺口=信息缺口, 而温度通道(oracle 0.8232宇宙的核心成分)就在本地run5b_data.npz中, r5b只用了13条新通道, 其余从未被使用; 锚闭式解直接消化新维度(无SGD陷阱), 交替重解照旧
# gra臂预注册(12-02晚·门控残差注意力, 用户硬约束"必须有attention"): 非劣性门 Δ>=-0.003 vs gza2; 设计=原标准MHA保留+逐层×逐头零init门乘attention输出(起点≡无注意力行为; 门梯度<dL/dout,attn>恒非零→有用才开, ReZero/LayerScale原理); 门豁免wd(防压死), attention本体保留wd(防过拟合, revqk教训); 训后读门值=attention是否挣到存在证据; 战略=让attention以诚实受控形式留在正典【已裁决: 非劣PASS −0.0016, 门≈0.002关闭】
# pcattn臂预注册(12-02深夜·PV中心化物理拓扑注意力, 用户指令"改attention"): 双门=非劣Δ>=-0.003 / 增益Δ>=+0.005且≥2/3正 vs gza2;
# 设计=拓扑对齐读出通路: head只读PV token→旧活attention有害机制假设=解释通道互相污染(它们内容不经head直接影响输出);
# 拓扑: PV行→全允许(目标聚合一切解释源) | 其他变量行→{自己,PV,特征token}(物理因果: 流量阀位→液位, 液位→操作反馈) | 特征token行→仅自己(已有fhead独立读出);
# 配套防过拟合: attention权重dropout=0.4 + q/k wd豁免保活 + v/out保留wd(revqk/spattn教训); 附加验收=探针attention活着且拓扑服从(mask外权重=0)
# 对照 run7wnM (0.5636): 同5通道生输入, 唯一差异=附加特征token (ridge已证特征含0.624)
# 产物: OUT/itrfeat_{TAG}_* ; FEAT统计=train-only z-score; 冠军配方(3e-4/tgt/WN/LOOK=120)
import json,time,os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
ND='/Users/c/Desktop/v106 new'; OUT=os.environ.get('OUTDIR',f'{ND}/v1切分/时序大模型_test_v1')
HOR=30; SMOKE=os.environ.get('SMOKE')=='1'; LOOK=int(os.environ.get('LOOK','120'))  # 12-02深夜参数化: 温度等慢变量或需长窗
EVAL=os.environ.get('EVAL')=='1'  # 12-03 ckpt回收模式(12-02 23:44休眠事故补s2): 跳过训练, 直接load {OUT}/itrfeat_{TAG}.pt 后走与未中断run逐字相同的评测段; 权重完备在state_dict+特征管线确定性→评测逐位一致; 产物标 recovered:true (HANDOFF规则6披露)
PROBE=os.environ.get('PROBE')=='1'  # 12-03 attention附加验收探针: load ckpt后在VAL锚前512个上取证(绝不碰test), 输出: 拓扑服从(mask外权重精确0)/活着(logits与跨样本std)/熵/行质量分布; hook内按模块自身权重重算attention并与模块输出互验(err≈0=重构忠实)
EVALVAL=os.environ.get('EVALVAL')=='1'  # 12-03: ckpt→train+val 前向转储(HGB塔残差定价用; 只碰train/val, test单发不违; 与loopformer VALPRED同语义但双侧)
LR=float(os.environ.get('LR','3e-4')); PAT=int(os.environ.get('PAT','6')); EPMAX=int(os.environ.get('EPMAX','40'))
D_MODEL=int(os.environ.get('D_MODEL','512')); TAG=os.environ.get('TAG','feat1'); WD=float(os.environ.get('WD','1e-4'))
EL=int(os.environ.get('EL','2')); DO=float(os.environ.get('DO','0.1')); SEED=int(os.environ.get('SEED','0'))
FF=int(os.environ.get('FF','512'))  # 12-02修复: FF env此前未解析且未传入构建, nff1k筛查静默无效(bitwise=noattn基线)
PHYS=os.environ.get('PHYS')=='1'; FEAT=os.environ.get('FEAT','1')=='1'
ARM=os.environ.get('ARM','base')
if SMOKE: OUT=os.environ.get('OUTDIR','/tmp')  # Windows移植: SMOKE烟测产物落OUTDIR(原硬编码/tmp在Windows=C:\tmp且未必存在)
TGT=os.environ.get('TGT','2203_LIC_1019B.PV')
CHS_=os.environ.get('CH')
CH=([TGT]+[c.strip() for c in CHS_.split(',')]) if CHS_ else [TGT,'2203_LIC_1019B.SV','2203_FT_1040.PV','2203_TIC_1285.PV','2203_FIC_1009.PV']
f=np.load(os.environ.get('DATA','/tmp/v106_run1_data.npz'))
cols=list(f['cols'])
split=f['split_i']; run=f['run']; aok=f['aok']; pv=f[TGT]
st={c:{'mean':float(m),'std':float(s)} for c,m,s in zip(cols,f['mu'],f['sd'])}
Z=np.stack([(f[c]-st[c]['mean'])/st[c]['std'] for c in CH],axis=1).astype(np.float32)
mu,sd=st[TGT]['mean'],st[TGT]['std']
starts={k:int(np.where(run==k)[0][0]) for k in sorted(set(run))}
def anchors_of(sp,wmin):
    idx=np.where(aok&(split==sp))[0]
    return np.array([i for i in idx if min(8192,i-starts[run[i]]+1)>=wmin],dtype=np.int64)
AT=anchors_of(0,0); AV=anchors_of(1,0); A=anchors_of(2,288)
print(f'锚点 train {len(AT)} / val {len(AV)} / test {len(A)}',flush=True)
if SMOKE:
    rng0=np.random.default_rng(0); AT=rng0.choice(AT,2000,replace=False); AV=AV[:400]; A=A[:300]
def make_w(alist):
    idx=np.arange(LOOK)[None,:]+np.asarray(alist,dtype=np.int64)[:,None]-(LOOK-1)
    bs=np.array([starts[run[i]] for i in alist],dtype=np.int64)[:,None]
    ok=idx>=bs
    Xw=Z[np.clip(idx,0,None)].astype(np.float32); Xw[~ok]=0.0
    return Xw,ok
def _winmat(a,alist):  # 12-03回绕修复(审计l240-B): alist-LOOK<0 的锚(仅全局最早LOOK个train锚)原实现负索引回绕读序列末端=test期数据(train←test污染方向); 正确语义=与make_w同款前端零填充; LOOK=120实测仅1行/LOOK=240为121行, 影响≤0.005σ, 修复消除该通道
    ii=np.asarray(alist)-LOOK
    W=sliding_window_view(a,LOOK+1)[np.clip(ii,0,None)].astype(np.float32)
    bad=np.where(ii<0)[0]
    for j in bad:
        i=int(alist[j]); wj=np.zeros(LOOK+1,dtype=np.float32); wj[LOOK+1-(i+1):]=a[:i+1]
        W[j]=wj
    return W
def build_feats(alist):  # 126维: 21通道×[last,d15,d30,d60,m30,s30] 原始单位
    fs=[]
    for c in cols:
        a=f[c].astype(np.float32)
        w=_winmat(a,alist)
        last=w[:,-1]
        fs += [last,(w[:,-1]-w[:,-16])/15,(w[:,-1]-w[:,-31])/30,(w[:,-1]-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
        del w
    return np.stack(fs,axis=1)
t0=time.time()
Ftr=build_feats(AT); Fva=build_feats(AV); Fte=build_feats(A)
def _ext_mscale(alist):  # 每通道追加 7 统计: d5,d10,m120,s120,p10,p90,reg30 (物理值, 同 Mac 式)
    fs=[]
    t=np.arange(31,dtype=np.float64); tc=(t-t.mean()); den=(tc*tc).sum()
    for c in cols:
        a=f[c].astype(np.float32)
        w=_winmat(a,alist)
        last=w[:,-1]
        sl=w[:,-31:]; ym=sl.mean(1,keepdims=True)
        fs += [(last-w[:,-6])/5,(last-w[:,-11])/10,w.mean(1),w.std(1),
               np.percentile(w[:,-31:],10,axis=1),np.percentile(w[:,-31:],90,axis=1),
               (sl-ym)@tc/den]
        del w
    return np.stack(fs,axis=1).astype(np.float32)
def _ext_svev(alist):  # 4 全局列: 距上次SV改变分钟数, 30min内SV改动次数, |dev|>0.5连续分钟数, 当前|dev|
    svs=f['2203_LIC_1019B.SV'].astype(np.float64)
    ch=np.concatenate([[0],(np.abs(np.diff(svs))>1e-9).astype(np.int64)])
    ii=np.arange(len(svs)); lastch=np.maximum.accumulate(np.where(ch>0,ii,0))
    cs=np.concatenate([[0],np.cumsum(ch)])
    devv=np.abs(f['2203_LIC_1019B.DEV'].astype(np.float64))
    big=(devv>0.5).astype(np.int64)
    pers=np.empty(len(ii),dtype=np.float64)
    c=0
    for i in range(len(ii)):
        c = c+1 if big[i] else 0
        pers[i]=c
    n30=cs[np.asarray(alist)]-cs[np.maximum(np.asarray(alist)-30,0)]
    return np.stack([lastch[np.asarray(alist)].astype(np.float64)-np.asarray(alist),
                     n30.astype(np.float64), pers[np.asarray(alist)], devv[np.asarray(alist)]],1).astype(np.float32)
ARMLIST=ARM.split('+')
FHEAD='fhead' in ARMLIST
if FHEAD:
    assert FEAT, 'fhead 需要 FEAT=1 (特征token必须存在), 否则直读头静默退化'
    print('ARM=fhead: ★特征token直读头 (fembed→线性读出→PV通道, 绕过attention; 零init=起点严格等于基线模型)',flush=True)
FRAW='fraw' in ARMLIST
if FRAW:
    assert FEAT, 'fraw 需要特征token'
    print('ARM=fraw: ★原生729维直读头 (Linear(NFEAT→H)读ft本体, 绕过fembed 512瓶颈; 零init残差, 只乘窗口sd不加mu)',flush=True)
FPOST='fpost' in ARMLIST
if FPOST:
    assert FEAT, 'fpost 需要特征token'
    print('ARM=fpost: ★attention后特征token读出 (encoder混合信息直通输出; 零init残差, 只乘窗口sd不加mu)',flush=True)
DAUX='dAux' in ARMLIST
DAUX_BETA=float(os.environ.get('DAUX_BETA','1'))
TWEIGHT=int(os.environ.get('TWEIGHT','0'))  # ★H10(12-03): 训练损失按未来|Δy30|幅值加权(TW次幂,均值归一) — 样本加权轴(mac f1w同款机制, H5实测+0.036; ITF从未测); 判据无关(只在train损失), 无泄漏
if TWEIGHT>0:
    print(f'ARM=TWEIGHT{ TWEIGHT }: ★训练损失按|mt|^TWEIGHT逐样本加权(陡变样本权重大, 幅值压平对抗; f1w/f2w2同款机制)',flush=True)
if DAUX:
    print(f'ARM=dAux: ★Δ辅助损失 loss += {DAUX_BETA}*E[:,:,0].mean(1)² (30步均值Δ=判据mp的全局z形式直接进训练目标; 复刻岭回归训练条件; 披露=损失改动)',flush=True)
GATT='gatt' in ARMLIST
if GATT:
    print('ARM=gatt: ★余弦注意力 — L2归一化q/k + 可学习逐头温度(死亡免疫: q/k范数恒1不受wd收缩, wd经τ指向远离均匀)',flush=True)
GZA='gza' in ARMLIST
if GZA:
    print('ARM=gza: ★全局z锚 — 锚的加法不再乘窗口sd_w(残差无窗口量纲); 修复: ×sd_w曾把线性可解目标变成被1/sdw随机放大的非线性目标',flush=True)
CSANC='csanc' in ARMLIST
CSANC_RESOLVE_EVERY=int(os.environ.get('CSANC_RESOLVE_EVERY','1'))  # 每K个epoch重解一次; 0=仅初始解+冻结(稳定残差目标)
if CSANC:
    assert 'fraw' in ARMLIST, 'csanc 需要 fraw 提供原生线性锚(Linear(NFEAT→H))'
    print(f'ARM=csanc: ★交替闭式锚 — 初始闭式解+每{CSANC_RESOLVE_EVERY or "∞(冻结)"}epoch对当前深度残差重解(岭回归式), SGD只训深度栈',flush=True)
NOATTN='noattn' in ARMLIST
NOWD='nowdattn' in ARMLIST
if NOATTN:
    assert not GATT, 'noattn 与 gatt 互斥(替换对象都是self_attn)'
    print('ARM=noattn: ★归因刀 — self_attn→恒等(输出全零, FFN全保留, token间零交换); 测当前attention在干净锚基座上的真实贡献',flush=True)
if NOWD:
    assert not NOATTN, 'nowdattn 需要真实attention在场'
    print('ARM=nowdattn: ★复活刀 — attention全部参数wd=0; 依据: q/k被wd单向压至精确0=均匀驻点死亡(gatt死亡复现在案), 摘除压力看交互是否自发挣值',flush=True)
MSTOK='mstok' in ARMLIST
if MSTOK:
    print('ARM=mstok: ★时序表征刀 — 变量token加多尺度深度卷积bank(3/7/15/31×8滤波→GELU→时间均值池化→零init线性→512), 通道内局部形态归纳偏置; 零init残差=起点≡基线',flush=True)
MSTOK2='mstok2' in ARMLIST
if MSTOK2:
    assert not MSTOK, 'mstok2 与 mstok 互斥'
    print('ARM=mstok2: ★时序表征刀v2 — 不池化: 逐尺度conv(3/7/15/31×G8)→GELU→保持120步时间分辨率→共享Linear(120→512)零init→G求和; v1池化版与锚统计冗余(+0.0001), v2保留相位/瞬态等锚表达不了的精确时序结构',flush=True)
SPATTN='spattn' in ARMLIST
if SPATTN:
    assert not (GATT or NOATTN or NOWD), 'spattn 与 gatt/noattn/nowdattn 互斥'
    print('ARM=spattn: ★稀疏注意力刀 — softmax→entmax15(α=1.5, 精确0=逐样本通道剔除) + q/k投影wd豁免(v/out保留wd); 依据: Crisp/AST稀疏注意力先例+q/k死亡机理探针',flush=True)
HYFT='hyft' in ARMLIST
if HYFT:
    assert FEAT, 'hyft 需要特征token'
    print('ARM=hyft: ★混合注意力刀 — var token对特征token内容8组K/V交叉检索(零init输出投影=起点≡基线); 依据: NeurIPS2024 self-attention弱/cross-attention有价值 + 729维特征从未被深度路径非线性使用',flush=True)
HYFT2='hyft2' in ARMLIST
if HYFT2:
    assert FEAT and not HYFT, 'hyft2 需要 feat 且与 hyft 互斥'
    print('ARM=hyft2: ★混合注意力刀v2(尸检修复) — 检索分支+标量门全量wd豁免(防冷启动碾压), 门零init在外(x+g·F(x)); v1死产根因=零init矩阵窒息上游+耦合Adam-wd归一化恒速碾压',flush=True)
MSTOK3='mstok3' in ARMLIST
if MSTOK3:
    assert not (MSTOK or MSTOK2), 'mstok3 与 mstok/mstok2 互斥'
    print('ARM=mstok3: ★时序表征刀v3(尸检修复) — 不池化conv+分支体+门全量wd豁免(防冷启动碾压); v1/v2 conv被绞杀(1.67→0.001)裁决作废',flush=True)
RFFA='rffa' in ARMLIST
RDIM=int(os.environ.get('RDIM','256'))
if RFFA:
    assert 'csanc' in ARMLIST and 'fraw' in ARMLIST, 'rffa 需要 csanc+fraw (闭式锚升级为RFF核近似)'
    print(f'ARM=rffa: ★闭式锚非线性升级 — 解空间729→{729+RDIM}(固定RFF映射cos/sin×{RDIM//2}, σ带宽val自动选定), 等价RBF核岭回归进ITF, 交替闭式重解照旧',flush=True)
GRA='gra' in ARMLIST
if GRA:
    assert not (GATT or NOATTN or NOWD or SPATTN), 'gra 与其他attention替换臂互斥'
    print('ARM=gra: ★门控残差注意力 — 原MHA保留+逐层×逐头零init门(起点≡无注意力, 有用才开); 门豁免wd; 非劣性门Δ>=-0.003',flush=True)
PCATTN='pcattn' in ARMLIST
if PCATTN:
    assert not (GATT or NOATTN or NOWD or SPATTN or GRA), 'pcattn 与其他attention臂互斥'
    assert FEAT, 'pcattn 需要特征token (拓扑mask第C列=ft; FEAT=0时越界 IndexError, 审计pcattn-A守卫)'
    print('ARM=pcattn: ★PV中心化物理拓扑注意力 — PV行看全部/其他变量行看{自己,PV,ft}/ft行自环; attn-dropout0.4; q/k免wd',flush=True)
PCATTN2='pcattn2' in ARMLIST
if PCATTN2:
    assert not (GATT or NOATTN or NOWD or SPATTN or GRA or PCATTN), 'pcattn2 与其他attention臂互斥'
    assert FEAT, 'pcattn2 需要特征token'
    print('ARM=pcattn2: ★PV中心拓扑注意力v2(12-03, pcattn审计设计的干净证伪刀) — gra门在外形态: PVCAttn输出×零init逐头门g(起点逐位≡noattn, 拓扑只是可生长的函数类形状) + q/k/v全免wd(冷启动: 门开路前v_proj梯度=0, 耦合Adam会恒速碾压=尸检机制) + adrop降0.1(与基线MHA同档); 附加验收=门值+PV行质量分布(拓扑是否挣到存在证据); 预期管理: noattn/gra证据下现实最优=非劣档, 判据价值=拓扑形态能否零伤害入典',flush=True)
HMIX='hmix' in ARMLIST
if HMIX:
    print('ARM=hmix: ★视野混叠输出层(H9刀, encoder输出侧创新) — PV通道30步输出加零init Conv1d(k=5)残差: 起点逐位≡基线, 视野互借强度(逐horizon画像实测双峰一谷: H2峰0.85/H7-9谷0.675/H19-22次峰0.72, 单一Linear(512→30)未建模视野结构); 合同: conv线性→(I+K)·(base+anchor)仍是ft线性函数→csanc闭式重解合同不破; 文献锚=Mac v3 HMIX(D路审查无泄漏)+ElasTST ω(τ)+MSC-OT视野漂移',flush=True)
SIGQK='sigqk' in ARMLIST
if SIGQK:
    assert not (GATT or NOATTN or NOWD or SPATTN or GRA or PCATTN), 'sigqk 与其他attention臂互斥'
    print('ARM=sigqk: ★范数约束注意力(论文级创新刀) — q/k逐头L2重参数化+可学习逐头增益γ: ||q_h||≡γq, wd物理上无法把q/k压到死亡驻点softmax(0)=均匀(死亡探针证据: wd单向收缩→精确0), 也无需wd豁免(revqk证据: 摘wd活但有害-0.017); 正解=约束而非摘除; γ落在普通wd组(真值主张: 约束使wd无害于范数, γ若→0=attention诚实关门如gra门控); 论文锚: σReparam(ICML2023, 2303.06296)+QK-norm(EMNLP2020, Henry)+ViT-22B QK-norm',flush=True)
if 'mscale' in ARMLIST:
    print(f'ARM=mscale: 统计加密 6→13/通道',flush=True)
    Ftr=np.concatenate([Ftr,_ext_mscale(AT)],1); Fva=np.concatenate([Fva,_ext_mscale(AV)],1); Fte=np.concatenate([Fte,_ext_mscale(A)],1)
if 'svev' in ARMLIST:
    print(f'ARM=svev: +4 SV事件/dev持续列',flush=True)
    Ftr=np.concatenate([Ftr,_ext_svev(AT)],1); Fva=np.concatenate([Fva,_ext_svev(AV)],1); Fte=np.concatenate([Fte,_ext_svev(A)],1)
if 'e1b' in ARMLIST:
    print(f'ARM=e1b: +E1b ~526维机理特征 (run3宽包, Mac 0.7385 同构)',flush=True)
    import os as _os
    D3=np.load(_os.environ['DATA3'], allow_pickle=True)
    c3=[str(c) for c in D3['cols']]
    pv3=D3[c3[0]].astype(np.float64)
    e_mv=D3['2203_LIC_1019B.MV'].astype(np.float64)
    e_sv=D3['2203_LIC_1019B.SV'].astype(np.float64)
    e_hica=D3['2203_HIC_1019A.MV'].astype(np.float64)
    e_dev=D3['2203_LIC_1019B.DEV'].astype(np.float64)
    e_ft=D3['2203_FT_1040.PV'].astype(np.float64)
    e_fi=D3['2203_FIC_1009.PV'].astype(np.float64)
    Dd_=2.3; h_=np.clip(pv3,0.5,100)/100*Dd_
    e_ch=2*np.sqrt(np.clip(h_*(Dd_-h_),1e-6,None))
    e_dp=np.diff(pv3,prepend=pv3[0])
    e_u=e_dp*np.concatenate([[e_ch[0]],e_ch[:-1]])
    def e_shift(a,k): return a.copy() if k==0 else np.concatenate([np.full(k,a[0]),a[:-k]])
    def e_roll(a,k):
        c=np.cumsum(np.concatenate([[0.0],a])); ii=np.arange(len(a))
        o=np.empty(len(a)); fu=ii>=k-1
        o[fu]=(c[ii[fu]+1]-c[ii[fu]+1-k])/k
        o[~fu]=c[ii[~fu]+1]/(ii[~fu]+1)/k
        return o
    from scipy.signal import lfilter as _lf
    def e_ema(a,k):
        a_=1.0/k
        return _lf([a_],[1,-(1-a_)],a)
    E1B={}
    def _ext_e1b(alist):
        key=len(alist)
        if 'F' not in E1B:
            Xm=np.stack([D3[c].astype(np.float64) for c in c3],1)
            F0=np.stack([g for j in range(len(c3)) for g in [Xm[:,j],e_shift(Xm[:,j],5),e_shift(Xm[:,j],15),e_shift(Xm[:,j],30),e_shift(Xm[:,j],60),e_roll(Xm[:,j],15),e_roll(Xm[:,j],30),e_roll(Xm[:,j],60),(Xm[:,j]-e_shift(Xm[:,j],15))/15,(Xm[:,j]-e_shift(Xm[:,j],30))/30]],1)
            ps=[e_shift(e_u,1),e_shift(e_u,2),e_shift(e_u,3),e_shift(e_u,5),e_shift(e_u,10),e_roll(e_u,15),e_roll(e_u,30),e_roll(e_u,60),(e_shift(e_u,1)-e_shift(e_u,30))/30,e_roll(e_dp,30)]
            for v in (e_mv,e_hica):
                ps+=[e_shift(v,1),e_shift(v,15),e_shift(v,30),e_shift(v,60),e_roll(v,30),(e_shift(v,1)-e_shift(v,30))/30]
            ps+=[e_shift(e_dev,1),e_roll(e_dev,5),e_roll(e_dev,15),e_roll(e_dev,30),(e_shift(e_dev,1)-e_shift(e_dev,15))/15,(e_shift(e_dev,1)-e_shift(e_dev,30))/30]
            G=np.stack(ps,1)
            e_sat=np.clip(e_mv,0.0,100.0)/100.0
            E1x=[]
            for v in (pv3,e_dev,e_u,e_mv):
                E1x+=[e_roll(v,120),e_roll(v,240),(v-e_shift(v,60))/60,(v-e_shift(v,120))/120]
            for v in (pv3,e_dev,e_u):
                E1x+=[e_ema(v,10),e_ema(v,30),e_ema(v,60),e_ema(v,120)]
            E1x+=[e_sat,e_roll(e_sat,15),e_roll(e_sat,60),e_u*e_sat,e_u*(1-e_sat),e_dev*e_sat,
                  e_dev*np.abs(e_dev)/10,e_u*np.abs(e_u)/10,e_roll(np.abs(e_dev),15),e_roll(np.abs(e_u),30),e_dev*e_dev/10]
            X1=np.concatenate([F0,G,np.stack(E1x,1)],1)
            E2x=[]
            for v in (pv3,e_dev,e_u,e_mv):
                E2x+=[e_roll(v,360),e_roll(v,720),(v-e_shift(v,240))/240]
            for v in (pv3,e_dev,e_u):
                E2x+=[e_ema(v,5),e_ema(v,90),e_ema(v,240)]
            E2x+=[e_ema(e_sv,30),e_roll(e_sv,60),e_roll(e_sv,240),e_roll(e_sv,720),
                  e_ema(e_ft,30),e_roll(e_ft,240),
                  e_ema(e_fi,30),e_roll(e_fi,60),
                  e_dev*e_roll(e_dev,30),e_u*e_dev,e_sat*e_dev,e_roll(e_u,5),e_roll(e_u,90),e_roll(e_u,180),
                  e_roll(e_dev*e_sat,30),e_roll(e_u*e_sat,60),(e_sat-e_roll(e_sat,60))/60]
            E1B['F']=np.concatenate([X1,np.stack(E2x,1)],1)
            print(f'E1b特征总维数 {E1B["F"].shape[1]}',flush=True)
        return E1B['F'][np.asarray(alist)].astype(np.float32)
    Ftr=np.concatenate([Ftr,_ext_e1b(AT)],1); Fva=np.concatenate([Fva,_ext_e1b(AV)],1); Fte=np.concatenate([Fte,_ext_e1b(A)],1)
if 'r5b' in ARMLIST:
    print('ARM=r5b: +run5b 新通道×6统计 (55ch宇宙增量)',flush=True)
    _D5b=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'run5b_data.npz'), allow_pickle=True)
    _c5=[str(c) for c in _D5b['cols']]
    _D3h=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'v106_run3_data.npz'), allow_pickle=True)
    _have=set(str(c) for c in _D3h['cols'])
    _newc=[c for c in _c5 if c not in _have]
    print(f'  新通道 {len(_newc)}: {_newc}',flush=True)
    def _ext_r5b(alist):
        fs=[]
        for c in _newc:
            a=_D5b[c].astype(np.float32)
            w=_winmat(a,np.asarray(alist))
            last=w[:,-1]
            fs+=[last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
            del w
        return np.stack(fs,axis=1).astype(np.float32)
    Ftr=np.concatenate([Ftr,_ext_r5b(AT)],1); Fva=np.concatenate([Fva,_ext_r5b(AV)],1); Fte=np.concatenate([Fte,_ext_r5b(A)],1)
if 'r5f' in ARMLIST:  # ★信息杠杆刀: run5b中既不在run1宇宙也不在r5b已加13ch的通道×6统计入ft (即run3宇宙内的温度等通道), PV逐位断言保索引对齐
    _D5f=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'run5b_data.npz'), allow_pickle=True)
    _c5f=[str(c) for c in _D5f['cols']]
    assert np.array_equal(_D5f[TGT].astype(np.float64), pv.astype(np.float64)), 'run5f: run5b PV 与 run1 不逐位一致, 拒绝(索引对齐前提)'
    _D3f=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'v106_run3_data.npz'), allow_pickle=True)
    _have3f=set(str(c) for c in _D3f['cols'])
    _newf=[c for c in _c5f if c not in set(cols) and c not in _have3f]  # 去重: 排除run1宇宙与r5b已加的run3外13ch
    print(f'ARM=r5f: ★run5全宇宙统计 — 新增{len(_newf)}通道×6统计入ft (温度通道首次进入)',flush=True)
    print(f'  r5f通道: {_newf}',flush=True)
    def _ext_r5f(alist):
        fs=[]
        for c in _newf:
            a=_D5f[c].astype(np.float32)
            w=_winmat(a,np.asarray(alist))
            last=w[:,-1]
            fs+=[last,(last-w[:,-16])/15,(last-w[:,-31])/30,(last-w[:,-61])/60,w[:,-31:].mean(1),w[:,-31:].std(1)]
            del w
        return np.stack(fs,axis=1).astype(np.float32)
    Ftr=np.concatenate([Ftr,_ext_r5f(AT)],1); Fva=np.concatenate([Fva,_ext_r5f(AV)],1); Fte=np.concatenate([Fte,_ext_r5f(A)],1)
if 'newtok' in ARMLIST:  # ★升格变量token: run5b新13通道进完整120min变量token(不再只是78统计), 深度路径信息口粮扩容; PV必须逐位一致才允许
    _D5n=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'run5b_data.npz'), allow_pickle=True)
    _c5=[str(c) for c in _D5n['cols']]
    _D3n=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'v106_run3_data.npz'), allow_pickle=True)
    _have=set(str(c) for c in _D3n['cols'])  # ★口径=run3宇宙(42ch), 与r5b统计块同口径=13条新通道; 12-02纠偏: 首版误用run1宇宙(21ch)→34条(混入run3衍生列/MV真值, 泄漏风险+慢15倍), 判据作废重跑
    _newtok=[c for c in _c5 if c not in _have and c not in set(cols)]
    assert np.array_equal(_D5n[TGT].astype(np.float64), pv.astype(np.float64)), 'run5b PV 与 run1 不逐位一致, 拒绝升格'
    _trmask=(split==0); _znew=[]
    for c in _newtok:
        _a=_D5n[c].astype(np.float64); _m=_a[_trmask].mean(); _s=_a[_trmask].std()+1e-6  # train-only统计(新通道npz无存档mu/sd)
        _znew.append((_a-_m)/_s)
    Z=np.concatenate([Z, np.stack(_znew,1).astype(np.float32)],1)
    CH=CH+_newtok
    print(f'ARM=newtok: ★升格{len(_newtok)}条新通道为完整变量token → {Z.shape[1]}通道变量token (ft的78统计保留不动)',flush=True)
    print(f'  升格通道: {_newtok}',flush=True)
if 'tp' in ARMLIST:  # ★T2温度富构造刀(12-03): 与v106_tphys_probe.py逐式同款四族(严格因果右端τ), 由TPLOAD选择子集; z-score走294行全局train-only(与塔协议一致); 定价=val闭式探针(results_baseline/tphys_定价探针.json), 预注册门=Δ>=+0.005且>=2/3正(vs gza2配对)
    _TPLOAD=[t.strip() for t in os.environ.get('TPLOAD','G1,G2,G3,G4').split(',') if t.strip()]
    _Dtp=np.load(os.path.join(os.path.dirname(os.environ.get('DATA','/tmp/v106_run1_data.npz')),'run5b_data.npz'), allow_pickle=True)
    _ctt=[str(c) for c in _Dtp['cols'] if ('TT_' in str(c) or 'TIC_' in str(c)) and '.MV' not in str(c)]
    print(f'ARM=tp: ★温度富构造 {len(_TPLOAD)}族 x 温度簇{len(_ctt)}ch: {_TPLOAD}',flush=True)
    def _tp_win(a,alist):
        a=np.asarray(a,dtype=np.float32)
        ii=np.asarray(alist)-LOOK
        W=sliding_window_view(a,LOOK+1)[np.clip(ii,0,None)].astype(np.float32)
        for j in np.where(ii<0)[0]:
            i=int(alist[j]); wj=np.zeros(LOOK+1,dtype=np.float32); wj[LOOK+1-(i+1):]=a[:i+1]; W[j]=wj
        return W
    def _tp_fams(alist,cache={}):
        key=tuple(alist[:50])+ (len(alist),)
        if key in cache: return cache[key]
        last=[];wins={}
        for c in _ctt:
            a=_Dtp[c].astype(np.float32); W=_tp_win(a,alist); wins[c]=W; last.append(W[:,-1])
        last=np.stack(last,1).astype(np.float64); n=len(_ctt)
        out={}
        if 'G1' in _TPLOAD:
            fs=[last[:,i]-last[:,j] for i in range(n) for j in range(i+1,n)]
            out['G1']=np.stack(fs,1)
        if 'G2' in _TPLOAD:
            fs=[]
            for c in _ctt:
                W=wins[c]
                d5=(W[:,-1]-W[:,-6])/5; d15=(W[:,-1]-W[:,-16])/15; d30=(W[:,-1]-W[:,-31])/30
                d60=(W[:,-1]-W[:,-61])/60; d120=(W[:,-1]-W[:,-121])/120
                fs.append(np.stack([d5,d15,d30,d60,d120,d5-d30],1))
            out['G2']=np.concatenate(fs,1)
        if 'G3' in _TPLOAD:
            fs=[]
            for c in _ctt:
                W=wins[c]
                fs.append(np.stack([W[:,-61:].mean(1),W[:,-121:].mean(1),W.mean(1)],1))
            out['G3']=np.concatenate(fs,1)
        if 'G4' in _TPLOAD:
            Wf=_tp_win(_Dtp['2203_FT_1040.PV'].astype(np.float32),alist)
            Wd=_tp_win(_Dtp['2203_LIC_1019B.DEV'].astype(np.float32),alist)
            fl=Wf[:,-1].astype(np.float64); dl=Wd[:,-1].astype(np.float64)
            out['G4']=np.concatenate([last*fl[:,None],last*dl[:,None]],1)
        res=np.concatenate([out[k] for k in ('G1','G2','G3','G4') if k in out],1).astype(np.float32)
        cache[key]=res
        return res
    Ftr=np.concatenate([Ftr,_tp_fams(AT)],1); Fva=np.concatenate([Fva,_tp_fams(AV)],1); Fte=np.concatenate([Fte,_tp_fams(A)],1)
    print(f'tp: 温度富构造并入 → 特征 {Ftr.shape[1]} 维',flush=True)
fm,fs_=Ftr.mean(0),Ftr.std(0)+1e-6
Ftr=((Ftr-fm)/fs_).astype(np.float32); Fva=((Fva-fm)/fs_).astype(np.float32); Fte=((Fte-fm)/fs_).astype(np.float32)
TEACH=os.environ.get('TEACH')=='1'
if TEACH:
    # ★教师-学生残差架构: 机理ridge教师预测作为附加特征token (stacking语义,教师val选α,学生只在train训练)
    from sklearn.linear_model import Ridge as _Ridge
    Dd_=2.3; h_=np.clip(pv,0.5,100)/100*Dd_
    ch_=2*np.sqrt(np.clip(h_*(Dd_-h_),1e-6,None))
    dp_=np.diff(pv,prepend=pv[0]); u_=dp_*np.concatenate([[ch_[0]],ch_[:-1]])
    mv_=f['2203_LIC_1019B.MV'].astype(np.float64); hi_=f['2203_HIC_1019A.MV'].astype(np.float64)
    dv_=f['2203_LIC_1019B.DEV'].astype(np.float64)
    def sh_(a,k): return np.concatenate([np.full(k,a[0]),a[:-k]]) if k>0 else a
    def rl_(a,k):
        c_=np.cumsum(np.concatenate([[0.0],a])); ii_=np.arange(len(a)); o_=np.empty_like(a)
        fu_=ii_>=k-1; o_[fu_]=c_[ii_[fu_]+1]-c_[ii_[fu_]+1-k]; o_[~fu_]=c_[ii_[~fu_]+1]/(ii_[~fu_]+1); return o_/k
    def _grp(alist):
        ps=[sh_(u_,1)[alist],sh_(u_,2)[alist],sh_(u_,3)[alist],sh_(u_,5)[alist],sh_(u_,10)[alist],rl_(u_,15)[alist],rl_(u_,30)[alist],rl_(u_,60)[alist],(sh_(u_,1)-sh_(u_,30))[alist]/30,rl_(dp_,30)[alist]]
        for v_ in (mv_,hi_):
            ps+=[sh_(v_,1)[alist],sh_(v_,15)[alist],sh_(v_,30)[alist],sh_(v_,60)[alist],rl_(v_,30)[alist],(sh_(v_,1)-sh_(v_,30))[alist]/30]
        ps+=[sh_(dv_,1)[alist],rl_(dv_,5)[alist],rl_(dv_,15)[alist],rl_(dv_,30)[alist],(sh_(dv_,1)-sh_(dv_,15))[alist]/15,(sh_(dv_,1)-sh_(dv_,30))[alist]/30]
        return np.stack(ps,1)
    def _tgt(alist):
        ia=np.asarray(alist)[:,None]+np.arange(1,HOR+1)[None,:]
        return (pv[ia]-pv[np.asarray(alist)][:,None]).mean(1)
    Gtr,Gva,Gte=_grp(AT),_grp(AV),_grp(A)
    gm,gs=Gtr.mean(0),Gtr.std(0)+1e-12
    Fz=np.concatenate([Ftr,Fva,Fte],0); Gz=np.concatenate([(Gtr-gm)/gs,(Gva-gm)/gs,(Gte-gm)/gs],0)
    Xall=np.concatenate([Fz,Gz],1); mtr,mva=_tgt(AT),_tgt(AV)
    tb_=(-9,None,None)
    for al_ in (1,3,10,30):
        r_=_Ridge(alpha=al_).fit(Xall[:len(AT)],mtr)
        p_=r_.predict(Xall[len(AT):len(AT)+len(AV)])
        tv_=float(1-((p_-mva)**2).sum()/((mva-mva.mean())**2).sum())
        if tv_>tb_[0]: tb_=(tv_,r_,al_)
    tval,tridge,tal=tb_
    tep=tridge.predict(Xall)
    Ftr=np.concatenate([Ftr,tep[:len(AT)][:,None].astype(np.float32)],1)
    Fva=np.concatenate([Fva,tep[len(AT):len(AT)+len(AV)][:,None].astype(np.float32)],1)
    Fte=np.concatenate([Fte,tep[len(AT)+len(AV):][:,None].astype(np.float32)],1)
    print(f'TEACH教师ridge: alpha={tal} val={tval:.4f} → 特征维度{Ftr.shape[1]}',flush=True)

NFEAT=Ftr.shape[1]
print(f'特征 {NFEAT} 维 建好 {time.time()-t0:.0f}s',flush=True)
if 'dumpft' in ARMLIST:  # 特征管线转储(12-03, 定价探针用): 与塔逐位同管线→探针在此之上做增量定价(val only, 不碰test); torch导入前退出=纯CPU
    np.savez_compressed(os.path.join(OUT,f'ftdump_{TAG}.npz'),Ftr=Ftr,Fva=Fva,Fte=Fte,AT=AT,AV=AV,A=A)
    print(f'dumpft: 特征转储 {Ftr.shape}/{Fva.shape}/{Fte.shape} → {os.path.join(OUT,f"ftdump_{TAG}.npz")}',flush=True)
    import sys as _s2; _s2.exit(0)
if RFFA:  # ★闭式锚非线性升级: 固定RFF映射(种子相关) + σ带宽4候选val闭式解选定(与csanc同构: 985→30多输出, val=meanΔy30 R²); RFFW/RFFB存numpy全局, csanc_solve与ITF buffer共用同一映射
    _rff=np.random.default_rng(SEED+777)
    _sub=Ftr[np.random.default_rng(0).choice(len(Ftr),2000,replace=False)].astype(np.float64)
    _n2=(_sub**2).sum(1)
    _d2=_n2[:,None]+_n2[None,:]-2.0*(_sub@_sub.T)  # 审计修复: 广播式逐差[2000,2000,729]需21.7GiB必炸; 用||x-y||²=‖x‖²+‖y‖²-2x·yᵀ
    np.maximum(_d2,0.0,out=_d2)
    _med=float(np.median(_d2[np.triu_indices(len(_sub),1)])); del _d2,_sub,_n2
    RFFM=RDIM//2
    _tsel=np.stack([Z[i+1:i+1+HOR,0] for i in AT]).astype(np.float64)   # [N,30] 未来30步全局z (与csanc目标同构)
    _tval=np.stack([Z[i+1:i+1+HOR,0] for i in AV]).astype(np.float64)
    _yv=pv[AV]
    _best=(-9,None,None,None)
    for _c in (0.25,0.5,1.0,2.0):
        _sg=_c*(_med**0.5)  # σ=c×典型特征距离
        _w=_rff.normal(0.0,1.0/_sg,(RFFM,NFEAT)); _b=_rff.uniform(0.0,2*np.pi,RFFM)
        def _rz(Xn,_w=_w,_b=_b):
            return np.concatenate([np.cos(Xn@_w.T+_b),np.sin(Xn@_w.T+_b)],1)/(RFFM**0.5)
        _Xa=np.concatenate([Ftr.astype(np.float64),_rz(Ftr)],1)
        _Xm=_Xa.mean(0); _Xc=_Xa-_Xm; del _Xa
        _W=np.linalg.solve(_Xc.T@_Xc+1.0*np.eye(_Xc.shape[1]),_Xc.T@(_tsel-_tsel.mean(0))); del _Xc
        _plv=(np.concatenate([Fva.astype(np.float64),_rz(Fva)],1)@_W+(_tsel.mean(0)-_Xm@_W))*sd+mu
        _a=(_plv-_yv[:,None]).mean(1); _b2=(_tval*sd+mu-_yv[:,None]).mean(1)
        _vl=float(1-((_a-_b2)**2).sum()/(((_b2-_b2.mean())**2).sum()))
        print(f'  rffa σ=c{ _c }×√med: val R²={_vl:.4f}',flush=True)
        if _vl>_best[0]: _best=(_vl,_w,_b,_c)
    RFFVL,RFFW,RFFB,RFFC=_best
    def rff_aug(Xn):
        return np.concatenate([np.cos(Xn@RFFW.T+RFFB),np.sin(Xn@RFFW.T+RFFB)],1)/(RFFM**0.5)
    RFFtr=rff_aug(Ftr).astype(np.float32); RFFva=rff_aug(Fva).astype(np.float32); RFFte=rff_aug(Fte).astype(np.float32)
    print(f'rffa: 选定σ=c{RFFC}×√med(val R²={RFFVL:.4f}), 解空间{NFEAT+RDIM}维',flush=True)
def windows(alist):
    X,ok=make_w(alist)
    Y=np.stack([Z[i+1:i+1+HOR] for i in alist])
    return X,ok,Y.astype(np.float32)
import torch, torch.nn as nn
torch.manual_seed(SEED); np.random.seed(SEED)
DEV=os.environ.get('DEV') or ('mps' if (not SMOKE and torch.backends.mps.is_available()) else ('cuda' if torch.cuda.is_available() else 'cpu'))  # Windows移植: DEV=cuda 环境变量生效 (Mac未设DEV时行为不变)
print('device',DEV,flush=True)
class ITF(nn.Module):
    def __init__(self,C,L,H,F,D=512,EL=2,HD=8,FF=512,DO=0.1,phys=False,useF=True,fhead=False,fraw=False,fpost=False,mstok=False,mstok2=False,hyft=False,rffa=False,rdim=0,mstok3=False,hyft2=False,hmix=False):
        super().__init__()
        self.mstok=mstok; self.mstok2=mstok2; self.hyft=hyft; self.rffa=rffa; self.mstok3=mstok3; self.hyft2=hyft2; self.L=L
        self.hmix=hmix
        self.C=C; self.H=H; self.phys=phys; self.useF=useF
        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D); self.ln=nn.LayerNorm(D); self.lnf=nn.LayerNorm(D)
        if phys:  # C1机理残差解耦头: 闭环核 T̂可学习(初值16.5=开环92.4/(1+K)), α可学习(初值1=init即机理基线)
            self.rawT=nn.Parameter(torch.tensor([16.5])); self.alpha=nn.Parameter(torch.tensor([1.0]))
        layer=nn.TransformerEncoderLayer(D,HD,dim_feedforward=FF,dropout=DO,batch_first=True,activation='gelu',norm_first=True)
        self.enc=nn.TransformerEncoder(layer,EL); self.head=nn.Linear(D,H)
        self.fhead=fhead; self.fraw=fraw; self.fpost=fpost
        if fhead:  # ★直读头: Linear(D,H)作用在attention前的特征token上, wd=1e-4天然正则≈岭回归形式; 零init保证t=0时前向与基线逐位一致
            # 审查修复(12-02): 创建位置必须在全部共享模块之后——否则本模块构造消耗RNG, 同SEED下enc/head初始化与基线臂不配对;
            # 放在末尾则共享模块init逐位相同, fhead_lin自身随机数被零init覆盖, 跨臂配对成立
            self.fhead_lin=nn.Linear(D,H)
            nn.init.zeros_(self.fhead_lin.weight); nn.init.zeros_(self.fhead_lin.bias)
        if fraw:  # ★原生直读: 直接读z-scored的ft, 不经fembed/LN压缩; 函数类=岭回归全维线性映射; 同样创建于全部共享模块之后(RNG配对规则)
            if rffa:  # ★闭式锚非线性升级: 解空间=[ft, RFF(ft)] 固定映射buffer(与csanc_solve同一RFFW/RFFB), register_buffer不消耗RNG
                self.fraw_lin=nn.Linear(F+rdim,H)
                self.register_buffer('rff_w',torch.from_numpy(RFFW.astype(np.float32)))
                self.register_buffer('rff_b',torch.from_numpy(RFFB.astype(np.float32)))
                self.rff_M=rdim//2
            else:
                self.fraw_lin=nn.Linear(F,H)
            nn.init.zeros_(self.fraw_lin.weight); nn.init.zeros_(self.fraw_lin.bias)
        if fpost:  # ★attention后读出: encoder混合后的特征token直通输出; 零init残差
            self.fpost_lin=nn.Linear(D,H)
            nn.init.zeros_(self.fpost_lin.weight); nn.init.zeros_(self.fpost_lin.bias)
        if mstok:  # ★多尺度卷积通道分词器(12-02晚): 每通道120步窗→k∈{3,7,15,31}深度卷积×G8滤波→GELU→时间均值池化→[B,C,4G]→线性→D;
            # 创建于全部共享模块之后(RNG配对规则); 末层零init=起点≡基线逐位(残差语义); conv层自身梯度经零线性首步为0, 线性先行一步后conv跟进(标准零init残差瓶颈)
            _G=8; self.ms_ks=(3,7,15,31)
            self.ms_convs=nn.ModuleList([nn.Conv1d(1,_G,k,padding=k//2) for k in self.ms_ks])
            self.ms_out=nn.Linear(len(self.ms_ks)*_G,D)
            nn.init.zeros_(self.ms_out.weight); nn.init.zeros_(self.ms_out.bias)
        if mstok2:  # ★v2不池化(12-02晚): 逐尺度conv→GELU→[B*C,G,L]→逐G展平进共享Linear(L→D)→G与尺度求和→token残差; 保留时间分辨率
            _G=8; self.ms2_ks=(3,7,15,31)
            self.ms2_convs=nn.ModuleList([nn.Conv1d(1,_G,k,padding=k//2) for k in self.ms2_ks])
            self.ms2_proj=nn.Linear(L,D)
            nn.init.zeros_(self.ms2_proj.weight); nn.init.zeros_(self.ms2_proj.bias)
        if hyft:  # ★混合注意力=特征记忆交叉检索(12-02晚): q=var token(ln后), k/v=fembed(ft)内容8组线性投影; 输出投影零init=起点≡基线;
            # 创建于共享模块之后(RNG配对); 8组=729维特征分8个内容组, 检索权重[query,组]逐样本自适应=深度路径首次非线性接触机理特征
            self.hy_G=8; self.ln_hy=nn.LayerNorm(D)
            self.hy_q=nn.Linear(D,D); self.hy_k=nn.Linear(D,self.hy_G*D); self.hy_v=nn.Linear(D,self.hy_G*D)
            self.hy_o=nn.Linear(D,D)
            nn.init.zeros_(self.hy_o.weight); nn.init.zeros_(self.hy_o.bias)
        if hyft2:  # ★v2尸检修复(12-02晚): 门在外模式——hy_o随机init(不再零init窒息上游), 标量门hy_g零init, out=g·hy_o(u);
            # g梯度<dL/dt,hy_o(u)>≠0恒真→g先开路→上游解窒息; g豁免wd; 起点等价: g=0→输出0≡基线
            self.hy_G=8; self.ln_hy=nn.LayerNorm(D)
            self.hy_q=nn.Linear(D,D); self.hy_k=nn.Linear(D,self.hy_G*D); self.hy_v=nn.Linear(D,self.hy_G*D)
            self.hy_o=nn.Linear(D,D)
            self.hy_g=nn.Parameter(torch.zeros(1))
        if mstok3:  # ★v3尸检修复: conv随机init+线性随机init+标量门ms_g零init在外(同hyft2模式); 不池化保时间分辨率
            _G=8; self.ms3_ks=(3,7,15,31)
            self.ms3_convs=nn.ModuleList([nn.Conv1d(1,_G,k,padding=k//2) for k in self.ms3_ks])
            self.ms3_out=nn.Linear(L,D)
            self.ms3_g=nn.Parameter(torch.zeros(1))
        if hmix:  # ★H9(12-03): 视野混叠零init深度卷积, 创建于全部共享模块之后(RNG配对); 残差语义: out=out+(K·out), K零init→起点≡基线
            self.hm_conv=nn.Conv1d(1,1,5,padding=2)
            nn.init.zeros_(self.hm_conv.weight); nn.init.zeros_(self.hm_conv.bias)
    def forward(self,x,mask=None,ft=None):
        dev=x[:,-1,0]-x[:,-1,1]                          # 全局z单位偏差(机理核输入, WN前取出)
        mu_=x.mean(1); sd_=x.std(1,unbiased=False)
        x=(x-mu_[:,None,:])/(sd_[:,None,:]+1e-5)
        t=self.ln(self.embed(x.permute(0,2,1)))          # [B,C,D] 变量token
        if self.mstok:  # ★多尺度卷积残差: [B*C,1,L]逐尺度conv→GELU→时间池化→[B,C,4G]→零init线性→token残差 (通道内时间形态)
            xw=x.permute(0,2,1).reshape(-1,1,x.shape[1])
            _ms=[nn.functional.gelu(cv(xw)).mean(-1) for cv in self.ms_convs]  # torch2.6: Tensor无.gelu方法(仅函数版), 用nn.functional
            t=t+self.ms_out(torch.cat(_ms,-1).view(x.shape[0],x.shape[2],-1))
        if self.mstok2:  # ★v2不池化: conv→GELU→[B*C,G,L]→[G*B*C,L]→共享零init Linear(L→D)→[B*C,G,D]→G求和→[B,C,D]; 时间分辨率全保留
            xw=x.permute(0,2,1).reshape(-1,1,self.L)
            _feats=[]
            for cv in self.ms2_convs:
                h=nn.functional.gelu(cv(xw))                       # [B*C,G,L]
                h=h.permute(1,0,2).reshape(-1,self.L)              # [G*B*C,L]
                _feats.append(self.ms2_proj(h).view(-1,x.shape[0]*x.shape[2],self.ms2_proj.out_features))  # [G,B*C,D]
            t=t+torch.stack(_feats,0).sum((0,1)).view(x.shape[0],x.shape[2],-1)  # 审计修复: 必须对(尺度,G)两维求和, 原sum(0)留下[G,B*C,D]再view(B,C,D)元素数不匹配必崩
        if self.hyft and self.useF:  # ★混合注意力=特征记忆交叉检索: q=var token(ln后), k/v=fembed(ft)内容8组; 检索权重[样本,通道,组]自适应; 零init输出=起点≡基线逐位
            tfv=self.lnf(self.fembed(ft))
            qh=self.hy_q(self.ln_hy(t))                                  # [B,C,D]
            kh=self.hy_k(tfv).view(x.shape[0],self.hy_G,-1)              # [B,G,D]
            vh=self.hy_v(tfv).view(x.shape[0],self.hy_G,-1)              # [B,G,D]
            ag=torch.softmax(qh@kh.transpose(1,2)/(t.shape[-1]**0.5),-1) # [B,C,G]
            t=t+self.hy_o(ag@vh)
        if self.mstok3:  # ★v3门在外: conv→GELU→[G*B*C,L]→随机init Linear(L→D)→门控求和→token残差
            xw=x.permute(0,2,1).reshape(-1,1,self.L)
            _feats=[]
            for cv in self.ms3_convs:
                h=nn.functional.gelu(cv(xw))
                h=h.permute(1,0,2).reshape(-1,self.L)
                _feats.append(self.ms3_out(h).view(-1,x.shape[0]*x.shape[2],self.ms3_out.out_features))
            t=t+self.ms3_g*torch.stack(_feats,0).sum((0,1)).view(x.shape[0],x.shape[2],-1)
        if self.hyft2 and self.useF:  # ★v2门在外: 检索分支随机init, 标量门零init
            tfv=self.lnf(self.fembed(ft))
            qh=self.hy_q(self.ln_hy(t))
            kh=self.hy_k(tfv).view(x.shape[0],self.hy_G,-1)
            vh=self.hy_v(tfv).view(x.shape[0],self.hy_G,-1)
            ag=torch.softmax(qh@kh.transpose(1,2)/(t.shape[-1]**0.5),-1)
            t=t+self.hy_g*self.hy_o(ag@vh)
        if self.useF:
            tf=self.lnf(self.fembed(ft)).unsqueeze(1)    # [B,1,D] 结构化特征token
            t=torch.cat([t,tf],1)
        of=self.fhead_lin(tf.squeeze(1)) if (self.fhead and self.useF) else None  # ★直读出[B,H],取attention前的tf(纯特征线性通路)
        if self.fraw and self.useF:
            fti=ft
            if self.rffa:  # ★RFF增广: [cos(ft·w+b), sin(ft·w+b)]/√M 与numpy rff_aug逐式一致(公式合同: 次序cos前sin后, 同一√M归一)
                fti=torch.cat([ft,torch.cat([torch.cos(ft@self.rff_w.T+self.rff_b),torch.sin(ft@self.rff_w.T+self.rff_b)],-1)/(self.rff_M**0.5)],-1)
            of2=self.fraw_lin(fti)   # ★原生直读出[B,H],读ft本体(不经fembed); rffa时读增广ft=核化锚
        else:
            of2=None
        t=self.enc(t)
        op=self.fpost_lin(t[:,self.C:].squeeze(1)) if (self.fpost and self.useF) else None  # ★attention后特征token读出
        o=self.head(t[:,:self.C]).permute(0,2,1)         # 只读回C个变量token
        o=o*sd_[:,None,:]+mu_[:,None,:]                  # ★重接窗口z均值/方差=全局z空间(11/29破案修复,与IT冠军同语义)
        if of is not None:                               # ★直读出并入PV通道: 残差语义——变量token通路已携带液位(重接mu), 直读头只补窗口z读出, 只乘窗口sd换算, 绝不再加mu
            o[:,:,0]=o[:,:,0]+(of if GZA else of*sd_[:,0:1])              # 12-02修复: 原实现多加mu_[:,0:1]→零init下仍泄漏mu_w(起点=基线+液位偏置); 删mu后零init才真正等价基线
        if of2 is not None:
            o[:,:,0]=o[:,:,0]+(of2 if GZA else of2*sd_[:,0:1])            # gza: 全局z直加→fraw最优解=精确岭回归函数; 否则×sd_w把目标变成1/sdw随机放大的非线性函数(线性锚从构造上到不了)
        if op is not None:
            o[:,:,0]=o[:,:,0]+(op if GZA else op*sd_[:,0:1])              # 残差语义同上
        if self.phys:                                    # Δy_phys(h)=dev·(e^{-h/T̂}−1), 网络学残差 (dev与o同在全局z空间,语义合法)
            h=torch.arange(1,self.H+1,device=o.device,dtype=o.dtype)
            T=torch.nn.functional.softplus(self.rawT)
            o[:,:,0]=o[:,:,0]+self.alpha*dev[:,None]*(torch.exp(-h/T)[None,:]-1)
        if self.hmix:  # ★H9: 视野混叠残差(作用于PV通道30步完整输出, 含锚/头/物理项之后; 零init=起点≡基线; conv线性→闭式锚合同不破); out-of-place(autograd版本合同: conv backward需要未改写输入)
            hm_adj=self.hm_conv(o[:,:,0].unsqueeze(1)).squeeze(1)
            o=o+torch.cat([hm_adj.unsqueeze(2), torch.zeros_like(o[:,:,1:])],2)
        return o
def predict(alist,model,Fm,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for k in range(0,len(alist),bs):
            X,ok=make_w(alist[k:k+bs])
            out.append(model(torch.from_numpy(X).to(DEV),torch.from_numpy(ok).to(DEV),torch.from_numpy(Fm[k:k+bs]).to(DEV)).cpu().numpy())
    return np.concatenate(out)
if EVAL:  # 回收模式不建训练张量(评测只需模型+Fte), 省内存与建窗时间; csanc_solve/train循环同被跳过(见下)
    XT=MT=YT=None; XV=MV=YV=None
    print('EVAL回收模式: 跳过训练张量构建',flush=True)
else:
    XT,MT,YT=windows(AT); XV,MV,YV=windows(AV)
if TWEIGHT>0 and not EVAL:
    # ★审计修复(12-03, verdict=1): 首版丢-X T[:,-1,0]→按|未来液位z|³加权(与|Δy30| spearman=-0.185反向, 陡变被降权); 逐字对齐Mac参考件 handoff_mac_1202/scripts/v106_loopformer_abtree.py L496-499: _mti=|Y均值−X窗末液位|, _w=1+TW·_mti/std(有界线性, 非无界立方)
    _mti=np.abs(YT[:,:,0].mean(1)-XT[:,-1,0]).astype(np.float32)
    TW_W=(1.0+TWEIGHT*_mti/max(float(_mti.std()),1e-12)).astype(np.float32)
    from scipy.stats import spearmanr as _sp
    _rho=float(_sp(TW_W,_mti).statistic)
    assert _rho>0.99, f'TWEIGHT合同断言失败: spearman(W,|Δy30|)={_rho} (权重轴必须=陡变幅值)'
    print(f'TWEIGHT: 权重-|Δy30| spearman={_rho:.3f}, w∈[{TW_W.min():.2f},{TW_W.max():.2f}] (Mac同式有界线性)',flush=True)
if not EVAL: print(f'张量 train {XT.shape} 建好 {time.time()-t0:.0f}s',flush=True)
model=ITF(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,EL=EL,FF=FF,DO=DO,phys=PHYS,useF=FEAT,fhead=FHEAD,fraw=FRAW,fpost=FPOST,mstok=MSTOK,mstok2=MSTOK2,hyft=HYFT,rffa=RFFA,rdim=(RDIM if RFFA else 0),mstok3=MSTOK3,hyft2=HYFT2,hmix=HMIX).to(DEV)
if GATT:  # ★刀G(12-02探针驱动): 点积attention的q/k被wd驱动到精确0→softmax(0)=均匀驻点, 梯度无法逃离=死亡螺旋; 余弦式免疫
    import torch.nn.functional as _F
    NH=8
    class CosineAttn(nn.Module):
        def __init__(self,Dm,NH):
            super().__init__()
            self.q_proj=nn.Linear(Dm,Dm); self.k_proj=nn.Linear(Dm,Dm); self.v_proj=nn.Linear(Dm,Dm); self.out_proj=nn.Linear(Dm,Dm)
            self.neg_log_tau=nn.Parameter(torch.zeros(NH))  # logits=cos·exp(-nlt); τ=exp(nlt) init=1; nlt受wd→0中性(不像q/k范数被单向推向死亡)
            self.batch_first=True  # torch TransformerEncoder/EncoderLayer 探测属性全集(源码transformer.py L362-892): 见下
            self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None  # bias=None→fast-path检查链短路, 走慢路径直调forward(签名已兼容)
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=0.0
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            B,T,_=query.shape
            q=self.q_proj(query).view(B,T,NH,-1).transpose(1,2)
            k=self.k_proj(key).view(B,T,NH,-1).transpose(1,2)
            q=_F.normalize(q,dim=-1); k=_F.normalize(k,dim=-1)   # ★范数恒1: wd只能改方向改不了死亡
            a=torch.softmax((q@k.transpose(-2,-1))*torch.exp(-self.neg_log_tau)[None,:,None,None],-1)
            v=self.v_proj(value).view(B,T,NH,-1).transpose(1,2)
            o=(a@v).transpose(1,2).contiguous().reshape(B,T,-1)
            return self.out_proj(o), None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=CosineAttn(D_MODEL,8).to(DEV)
    print(f'gatt: 已替换{len(model.enc.layers)}层self_attn为CosineAttn (q/k/v/out各{D_MODEL}×{D_MODEL}+逐头τ)',flush=True)
if NOATTN:  # ★归因刀: 恒等self_attn=输出全零(_sa_block对输出过dropout1, 返回query本体会把dropout噪声注入残差流→必须zeros_like才是干净no-op);
    # 属性全集=fast-path探测链合同(transformer.py L934调用签名, 同CosineAttn教训); 创建于共享模块之后(RNG配对规则), 无参数不消耗RNG
    class _IdentAttn(nn.Module):
        def __init__(self,Dm,NH):
            super().__init__()
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=0.0; self.batch_first=True
            self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            return torch.zeros_like(query),None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=_IdentAttn(D_MODEL,8).to(DEV)
    print(f'noattn: 已替换{len(model.enc.layers)}层self_attn为恒等映射(zeros_like输出, token零交换)',flush=True)
def _entmax15(x,dim=-1,iters=30):
    # α=1.5 Tsallis entmax: p_i=[(x_i-τ)_+]²/9, τ由二分求Σp=1; τ detach(包络定理)梯度经x流动; 可输出精确0=稀疏通道剔除; x全零时=均匀(死亡驻点同softmax, 故必须配q/k wd豁免)
    xmax=x.max(dim=dim,keepdim=True).values
    lo=xmax-4.0  # 单坐标质量上界: (4)²/9≈1.78>1 → f(lo)>0
    hi=xmax      # f(hi)=-1<0
    for _ in range(iters):
        mid=(lo+hi)/2
        p=((x-mid).clamp_min(0))**2/9.0
        f=p.sum(dim=dim,keepdim=True)-1
        lo=torch.where(f>0,mid,lo); hi=torch.where(f>0,hi,mid)
    tau=((lo+hi)/2).detach()
    p=((x-tau).clamp_min(0))**2/9.0
    return p/p.sum(dim=dim,keepdim=True).clamp_min(1e-12)
if SPATTN:  # ★稀疏注意力: entmax15替换softmax; q/k投影单独模块(wd豁免可控), v/out保留wd(过拟合防御); 属性全集=fast-path探测链合同(同CosineAttn教训); 创建于共享模块之后
    class EntmaxAttn(nn.Module):
        def __init__(self,Dm,NH):
            super().__init__()
            self.q_proj=nn.Linear(Dm,Dm); self.k_proj=nn.Linear(Dm,Dm); self.v_proj=nn.Linear(Dm,Dm); self.out_proj=nn.Linear(Dm,Dm)
            self.NH=NH; self.dh=Dm//NH
            self.batch_first=True; self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=0.0
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            B,T,_=query.shape
            q=self.q_proj(query).view(B,T,self.NH,self.dh).transpose(1,2)
            k=self.k_proj(key).view(B,T,self.NH,self.dh).transpose(1,2)
            v=self.v_proj(value).view(B,T,self.NH,self.dh).transpose(1,2)
            a=_entmax15(q@k.transpose(-2,-1)/(self.dh**0.5))
            o=(a@v).transpose(1,2).contiguous().reshape(B,T,-1)
            return self.out_proj(o),None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=EntmaxAttn(D_MODEL,8).to(DEV)
    print(f'spattn: 已替换{len(model.enc.layers)}层self_attn为EntmaxAttn(α=1.5)',flush=True)
if GRA:  # ★门控残差注意力: 包装原MHA, 输出乘零init逐头门; 门参数零init不消耗RNG; fast-path属性透传自原MHA(合同)
    NH_=model.enc.layers[0].self_attn.num_heads
    class GatedAttn(nn.Module):
        def __init__(self,mha,nh):
            super().__init__()
            self.mha=mha; self.gate=nn.Parameter(torch.zeros(nh))  # 零init=起点attention分支关闭(≡noattn前向)
            self.embed_dim=mha.embed_dim; self.num_heads=nh; self.dropout=mha.dropout; self.batch_first=mha.batch_first
            self._qkv_same_embed_dim=mha._qkv_same_embed_dim; self.in_proj_weight=mha.in_proj_weight
            self.in_proj_bias=None; self.out_proj=mha.out_proj  # ★审计修复: 必须声明None禁用fast路径, 否则原生attention绕过wrapper.forward与门控(gate恒无效bug); 底层mha自身bias不受影响, 仅探测链读到None
        def merge_masks(self,attn_mask,key_padding_mask,query):  # encoder级路径透传; torch2.6 MHA.merge_masks签名=(attn_mask,key_padding_mask,query), 无is_causal
            return self.mha.merge_masks(attn_mask,key_padding_mask,query)
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            o,_=self.mha(query,key,value,need_weights=need_weights,key_padding_mask=key_padding_mask,attn_mask=attn_mask,is_causal=is_causal)
            B,T,D=o.shape
            o=(o.view(B,T,self.num_heads,-1)*self.gate.view(1,1,-1,1)).reshape(B,T,D)  # 逐头门控输出(门[heads]→[1,1,H,1]对齐head维; 审计修复: 直接乘[8]会广播到dim3=64)
            return o,None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=GatedAttn(model.enc.layers[_li].self_attn,NH_).to(DEV)
    print(f'gra: 已包装{len(model.enc.layers)}层self_attn为零init门控(逐头门{NH_}×{len(model.enc.layers)}=2*{NH_}参数, wd豁免)',flush=True)
if PCATTN:  # ★PV中心化物理拓扑注意力: 拓扑mask+attn权重dropout0.4; q/k wd豁免(经SPATTN同款_qkp机制); 属性合同=CosineAttn全集+in_proj_bias=None禁fast path(gra教训)
    _C_=len(CH)
    class PVCAttn(nn.Module):
        def __init__(self,Dm,NH,C):
            super().__init__()
            self.q_proj=nn.Linear(Dm,Dm); self.k_proj=nn.Linear(Dm,Dm); self.v_proj=nn.Linear(Dm,Dm); self.out_proj=nn.Linear(Dm,Dm)
            self.NH=NH; self.dh=Dm//NH; self.C=C
            self.adrop=nn.Dropout(0.4)  # attention权重dropout(训练期), 防活attention过拟合(revqk/spattn教训)
            self.batch_first=True; self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=0.0
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            B,T,_=query.shape
            q=self.q_proj(query).view(B,T,self.NH,self.dh).transpose(1,2)
            k=self.k_proj(key).view(B,T,self.NH,self.dh).transpose(1,2)
            v=self.v_proj(value).view(B,T,self.NH,self.dh).transpose(1,2)
            lg=q@k.transpose(-2,-1)/(self.dh**0.5)
            m=torch.zeros(T,T,device=lg.device,dtype=torch.bool)
            m[0,:]=True                                  # PV行: 聚合全部(目标读一切解释源)
            m[1:self.C,0]=True; m[1:self.C,self.C]=True  # 其他变量行: {PV, 特征token(last)}
            m[torch.arange(T),torch.arange(T)]=True      # 全部行: 自环
            lg=lg.masked_fill(~m,-1e9)
            a=torch.softmax(lg,-1)
            a=self.adrop(a)
            o=(a@v).transpose(1,2).contiguous().reshape(B,T,-1)
            return self.out_proj(o),None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=PVCAttn(D_MODEL,8,_C_).to(DEV)
    print(f'pcattn: 已替换{len(model.enc.layers)}层self_attn为PVCAttn(PV中心拓扑+attn-dropout0.4)',flush=True)
if PCATTN2:  # ★v2(12-03): gra门在外+PVCAttn; 创建于共享模块之后(RNG配对); 门零init不消耗RNG; fast-path合同同PVCAttn
    _C2_=len(CH)
    class PVCAttnV2(nn.Module):
        def __init__(self,Dm,NH,C):
            super().__init__()
            self.q_proj=nn.Linear(Dm,Dm); self.k_proj=nn.Linear(Dm,Dm); self.v_proj=nn.Linear(Dm,Dm); self.out_proj=nn.Linear(Dm,Dm)
            self.NH=NH; self.dh=Dm//NH; self.C=C
            self.gate=nn.Parameter(torch.zeros(NH))  # 零init逐头门: 起点attention分支关闭(≡noattn前向), 门梯度<dL/dout,attn>恒非零→有用才开
            self.adrop=nn.Dropout(0.1)  # v2: 与基线MHA同档(pcattn的0.4教训)
            self.batch_first=True; self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=0.1
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            B,T,_=query.shape
            q=self.q_proj(query).view(B,T,self.NH,self.dh).transpose(1,2)
            k=self.k_proj(key).view(B,T,self.NH,self.dh).transpose(1,2)
            v=self.v_proj(value).view(B,T,self.NH,self.dh).transpose(1,2)
            lg=q@k.transpose(-2,-1)/(self.dh**0.5)
            m=torch.zeros(T,T,device=lg.device,dtype=torch.bool)
            m[0,:]=True; m[1:self.C,0]=True; m[1:self.C,self.C]=True
            m[torch.arange(T),torch.arange(T)]=True
            lg=lg.masked_fill(~m,-1e9)
            a=torch.softmax(lg,-1)
            a=self.adrop(a)
            o=(a@v).transpose(1,2).contiguous().reshape(B,T,-1)
            o=(o.view(B,T,self.NH,-1)*self.gate.view(1,1,-1,1)).reshape(B,T,-1)  # 逐头门控(gra同式)
            return self.out_proj(o),None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=PVCAttnV2(D_MODEL,8,_C2_).to(DEV)
    print(f'pcattn2: 已替换{len(model.enc.layers)}层self_attn为PVCAttnV2(门在外+拓扑+adrop0.1)',flush=True)
if SIGQK:  # ★范数约束注意力(12-03): q/k逐头L2重参数化+可学习逐头增益γ; 创建于共享模块之后(RNG配对规则); fast-path属性合同=CosineAttn全集+in_proj_bias=None禁fast path(gra教训); adrop=DO与基线MHA同档(单变量纪律, pcattn的0.4教训); wd全保留(约束使wd无害=本刀真值主张)
    import torch.nn.functional as _F
    class NormQKAttn(nn.Module):
        def __init__(self,Dm,NH,do):
            super().__init__()
            self.q_proj=nn.Linear(Dm,Dm); self.k_proj=nn.Linear(Dm,Dm); self.v_proj=nn.Linear(Dm,Dm); self.out_proj=nn.Linear(Dm,Dm)
            self.NH=NH; self.dh=Dm//NH
            self.gq=nn.Parameter(torch.ones(NH)); self.gk=nn.Parameter(torch.ones(NH))  # 逐头增益 init=1: logits=γqγk·cos/√dh, γ可生长可关门
            self.adrop=nn.Dropout(do)  # 与基线MHA的attention权重dropout同档
            self.batch_first=True; self._qkv_same_embed_dim=True; self.in_proj_weight=None; self.in_proj_bias=None
            self.embed_dim=Dm; self.num_heads=NH; self.dropout=do
        def forward(self,query,key,value,need_weights=False,key_padding_mask=None,attn_mask=None,average_weights=True,is_causal=False):
            B,T,_=query.shape
            q=self.q_proj(query).view(B,T,self.NH,self.dh).transpose(1,2)
            k=self.k_proj(key).view(B,T,self.NH,self.dh).transpose(1,2)
            q=self.gq[None,:,None,None]*_F.normalize(q,dim=-1)   # ★范数恒=γ: wd改方向不改范数, 死亡驻点softmax(0)不可达
            k=self.gk[None,:,None,None]*_F.normalize(k,dim=-1)
            v=self.v_proj(value).view(B,T,self.NH,self.dh).transpose(1,2)
            a=torch.softmax(q@k.transpose(-2,-1)/(self.dh**0.5),-1)
            a=self.adrop(a)
            o=(a@v).transpose(1,2).contiguous().reshape(B,T,-1)
            return self.out_proj(o),None
    for _li in range(len(model.enc.layers)):
        model.enc.layers[_li].self_attn=NormQKAttn(D_MODEL,8,DO).to(DEV)
    print(f'sigqk: 已替换{len(model.enc.layers)}层self_attn为NormQKAttn(逐头L2+γ, wd全保留)',flush=True)
if CSANC:
    for _p in model.fraw_lin.parameters(): _p.requires_grad_(False)  # 审查BLOCKER-1修复: 锚摘出optimizer后grad无主, backward无界累积+全局clip计入陈旧范数→深度梯度被单调掐死; requires_grad=False后clip干净
_attnp=[]  # NOWD: attention全参数wd豁免; SPATTN: 仅q/k豁免(死亡防御), v/out保留wd(过拟合防御, revqk教训)
for _ly in model.enc.layers: _attnp+=list(_ly.self_attn.parameters())
_qkp=[]
for _ly in model.enc.layers:
    if hasattr(_ly.self_attn,'q_proj'):
        _qkp+=list(_ly.self_attn.q_proj.parameters())+list(_ly.self_attn.k_proj.parameters())
_wd0=[]
if NOWD: _wd0+=_attnp
if SPATTN or PCATTN: _wd0+=_qkp  # q/k免wd保活(spattn/pcattn), v/out保留wd(过拟合防御)
if PCATTN2: _wd0+=_attnp  # v2: self_attn全参数(含gate与out_proj)免wd(冷启动: 门开路前q/k/v/out_proj.weight梯度=0, 不豁免必被Adam恒速碾压=尸检机制; 审计pcattn2-⑤核验在位)
if GRA: _wd0+=[p for n,p in model.named_parameters() if '.gate' in n]  # 仅门豁免wd; attention本体保留wd(过拟合防御)
# ★尸检二次修复(12-02晚): 标量门豁免不够——g开路前分支体梯度精确为0, 耦合Adam把wd梯度归一化成每步~lr恒速碾压→分支体在冷启动窗口被灭(hyft2_s0实测hy_o.weight→0)。
# 根治=分支体+门全部wd豁免: grad=0时Adam完全不更新→分支体冻结在init等门开, 门开后真实梯度流动。此机制也解释最初q/k→精确0死亡(同型wd归一化碾压)。
if HYFT2:
    _wd0+=[p for n,p in model.named_parameters() if n.startswith('hy_')]  # 检索分支体+门全免wd
if MSTOK3:
    _wd0+=[p for n,p in model.named_parameters() if n.startswith('ms3_') or n=='ln_hy']  # 时序分支体+门全免wd
if HMIX:
    _wd0+=[p for n,p in model.named_parameters() if n.startswith('hm_conv')]  # H9零init分支体全免wd(尸检规则: grad=0时Adam-wd恒速碾压会灭掉未开路分支)
_grp1=[p for n,p in model.named_parameters() if not ('fraw_lin' in n and CSANC) and not any(p is _a for _a in _wd0)]
if _wd0:
    opt=torch.optim.Adam([{'params':_grp1,'weight_decay':WD},{'params':_wd0,'weight_decay':0.0}],lr=LR)
    print(f'wd豁免组{len(_wd0)}张量 / wd={WD}组{len(_grp1)}张量',flush=True)
elif CSANC:
    opt=torch.optim.Adam(_grp1,lr=LR,weight_decay=WD)
else:
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)
EPOCHS=1 if SMOKE else EPMAX; BS=256
best=-1e9; bad=0
def val_score():
    o=predict(AV,model,Fva,1024)
    plv=o[:,:,0]*sd+mu
    truth=np.stack([pv[i+1:i+1+HOR] for i in AV]); y=pv[AV]
    pdl=plv-y[:,None]; tdl=truth-y[:,None]
    a,b=pdl.mean(1),tdl.mean(1)
    s=((b-b.mean())**2).sum()
    return float(1-((a-b)**2).sum()/s)
def csanc_solve():
    # 交替闭式锚: 置零锚→前向取当前深度基路径→对窗口z残差做岭回归闭式解→写回fraw_lin (SGD从此不碰锚)
    # 12-02复审修复: 基路径前向必须在eval模式——train模式dropout污染闭式解目标(每epoch不同噪声样本)
    W0=model.fraw_lin.weight.data.clone(); b0=model.fraw_lin.bias.data.clone()
    model.fraw_lin.weight.data.zero_(); model.fraw_lin.bias.data.zero_()
    was_training=model.training
    model.eval()
    outs=[]
    with torch.no_grad():
        for k in range(0,len(AT),1024):
            X=torch.from_numpy(XT[k:k+1024]).to(DEV); M=torch.from_numpy(MT[k:k+1024]).to(DEV); Fb=torch.from_numpy(Ftr[k:k+1024]).to(DEV)
            outs.append(model(X,M,Fb)[:,:,0].cpu().numpy())
    if was_training: model.train()
    model.fraw_lin.weight.data.copy_(W0); model.fraw_lin.bias.data.copy_(b0)
    base=np.concatenate(outs,0)
    if GZA:
        T=(YT[:,:,0].astype(np.float64)-base.astype(np.float64))  # 全局z直加锚: 闭式解=对损失的精确求解(无加权)
    else:
        sdw=XT[:,:,0].astype(np.float64).std(1)+1e-6
        T=(YT[:,:,0].astype(np.float64)-base.astype(np.float64))/sdw[:,None]
    if RFFA:
        X=np.concatenate([Ftr.astype(np.float64),RFFtr.astype(np.float64)],1)  # ★rffa: 闭式解空间增广(与forward的buffer映射逐式一致)
    else:
        X=Ftr.astype(np.float64)
    Xm=X.mean(0); Tm=T.mean(0); Xc=X-Xm; Tc=T-Tm
    A=Xc.T@Xc+1.0*np.eye(X.shape[1])  # 审查BLOCKER-2修复: 去掉/N≡alpha=1口径; rffa修复: eye维度必须随增广解空间(X.shape[1])而非NFEAT
    W=np.linalg.solve(A,Xc.T@Tc)
    bias=Tm-Xm@W
    with torch.no_grad():
        model.fraw_lin.weight.copy_(torch.from_numpy(W.T.astype(np.float32)))
        model.fraw_lin.bias.copy_(torch.from_numpy(bias.astype(np.float32)))
if CSANC and not EVAL:
    csanc_solve()  # 初始解: 模型起点=闭式线性最优+未训练深度栈 (EVAL时权重来自ckpt, 重解会覆盖→必须跳过)
for ep in (range(EPOCHS) if not EVAL else ()):  # EVAL: 0轮训练, 直接落到下方load_state_dict+评测段
    te=time.time(); tl=0.0
    perm=np.random.permutation(len(AT))
    for k in range(0,len(perm),BS):
        sel=perm[k:k+BS]
        X=torch.from_numpy(XT[sel]).to(DEV); Y=torch.from_numpy(YT[sel]).to(DEV)
        M=torch.from_numpy(MT[sel]).to(DEV); Fb=torch.from_numpy(Ftr[sel]).to(DEV)
        E=model(X,M,Fb)-Y
        loss=E[:,:,0].pow(2).mean()
        if TWEIGHT>0:
            _wb=torch.from_numpy(TW_W[sel]).to(DEV); _wb=_wb/_wb.mean()  # 逐batch均值归一(Mac同款÷sum语义)
            loss=(E[:,:,0].pow(2)*_wb[:,None]).mean()  # ★H10: 逐样本幅值加权(有界线性)
        if DAUX: loss=loss+DAUX_BETA*E[:,:,0].mean(1).pow(2).mean()  # ★dAux: horizon均值残差²=Δ估计的MSE(当前液位在mean差中相消), 判据量直接进目标
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tl+=float(loss.detach())*len(sel)
    if CSANC and CSANC_RESOLVE_EVERY>0 and (ep+1)%CSANC_RESOLVE_EVERY==0: csanc_solve()  # epoch末先重解锚, val与checkpoint都反映已解状态
    v=val_score()
    mark=''
    if v>best: best=v; bad=0; torch.save(model.state_dict(),f'{OUT}/itrfeat_{TAG}.pt'); mark=' ★'
    else: bad+=1
    print(f'ep{ep+1} train_mse {tl/len(AT):.4f} val_meanΔR2 {v:.4f}{mark} ({time.time()-te:.0f}s)',flush=True)
    if bad>=PAT: print('早停',flush=True); break
assert os.path.exists(f'{OUT}/itrfeat_{TAG}.pt'), f'ckpt不存在: {OUT}/itrfeat_{TAG}.pt (EVAL回收要求已保存的best-val ckpt)'
model.load_state_dict(torch.load(f'{OUT}/itrfeat_{TAG}.pt',map_location=DEV))
print(f'EVAL回收完成 {time.time()-t0:.0f}s (ckpt加载, 未训练)' if EVAL else f'训练完成 {time.time()-t0:.0f}s best_val_mean {best:.4f}',flush=True)
if PROBE:  # ★附加验收(只在VAL锚上, 不碰test): PVCAttn活着+拓扑服从; 与EVAL同款回收式load, 无训练
    model.eval()  # ★探针取证必须eval模式: train模式adrop(0.4)+encoder dropout污染前向→hook重构对不上(recon_err首跑0.3-0.65实爆)
    _NS=512; _sel=AV[:_NS]
    _store=[]
    for _li,_ly in enumerate(model.enc.layers):
        _sa=_ly.self_attn
        def _mk_hook(_sa,_store,_li):
            def _h(_mod,_inp,_out):
                _q,_k,_v=_inp[0],_inp[1],_inp[2]
                _B,_T,_=_q.shape
                _qq=_mod.q_proj(_q).view(_B,_T,_mod.NH,_mod.dh).transpose(1,2)
                _kk=_mod.k_proj(_k).view(_B,_T,_mod.NH,_mod.dh).transpose(1,2)
                _lg=_qq@_kk.transpose(-2,-1)/(_mod.dh**0.5)
                _m=torch.zeros(_T,_T,device=_lg.device,dtype=torch.bool)
                _m[0,:]=True; _m[1:_mod.C,0]=True; _m[1:_mod.C,_mod.C]=True
                _m[torch.arange(_T),torch.arange(_T)]=True
                _a=torch.softmax(_lg.masked_fill(~_m,-1e9),-1)
                _vv=_mod.v_proj(_v).view(_B,_T,_mod.NH,_mod.dh).transpose(1,2)
                _o=(_a@_vv).transpose(1,2).contiguous().reshape(_B,_T,-1)
                _err=float((_mod.out_proj(_o)-_out[0]).abs().max())
                _store.append(dict(layer=_li,lg=_lg.cpu().numpy(),a=_a.cpu().numpy(),mask=_m.cpu().numpy(),err=_err))
            return _h
        _sa.register_forward_hook(_mk_hook(_sa,_store,_li))
    _zz=[]
    with torch.no_grad():
        for _k in range(0,len(_sel),512):
            _X,_ok=make_w(_sel[_k:_k+512])
            _zz.append(model(torch.from_numpy(_X).to(DEV),torch.from_numpy(_ok).to(DEV),torch.from_numpy(Fva[_k:_k+512]).to(DEV)).cpu().numpy())
    _st=[]
    for _s in _store:
        _a,_m,_lg=_s['a'],_s['mask'],_s['lg']
        _viol=float(np.abs(_a*(~_m)).max())
        _allowed=_a[:,:,_m]  # [B,H,允许位] (掩码只作用最后两维)
        _row0=_a[:,:,0,:].mean((0,1))  # [T] PV行平均质量分布(跨样本×跨头)
        _rowent=float(-(_allowed*np.log(_allowed+1e-12)).sum(-1,keepdims=True).mean())  # 逐行熵对批×头×行取均值
        _pv0=_a[:,:,0,:]
        _pvent=float(-( _pv0*np.log(_pv0+1e-12)).sum(-1).mean()/np.log(_a.shape[-1]))  # PV行熵/log(允许键数T)=1为均匀
        _unif=1.0
        _st.append(dict(layer=_s['layer'],recon_err=_s['err'],mask_violation=_viol,
            logits_std=float(_lg[:,:,_m].std()),attn_cross_sample_std=float(_a.std()),
            norm_entropy=round(_rowent/_unif,4),pv_row_entropy=round(_pvent,4),uniform=1.0,
            pv_row_mass=dict(var=float(_row0[:_C_].sum()), ft=float(_row0[_C_]) if _C_>1 else 0)))
    _alive=all(s['logits_std']>0.01 and s['attn_cross_sample_std']>0.001 for s in _st)
    _obey=all(s['mask_violation']==0.0 and s['recon_err']<1e-4 for s in _st)
    _pr={'TAG':TAG,'seed':SEED,'verdict_alive':_alive,'verdict_topology_obeyed':_obey,'layers':_st,'n_val_samples':len(_sel)}
    json.dump(_pr,open(f'{OUT}/itrfeat_{TAG}_探针.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
    print('PCATTN探针:',json.dumps(_pr,ensure_ascii=False),flush=True)
    import sys as _sys; _sys.exit(0)  # 探针模式到此为止, 不进test评测段
if EVALVAL:  # ★塔残差定价弹药: ckpt→train+val 全量前向; test永不触碰
    ovt=predict(AT,model,Ftr,1024)
    ovv=predict(AV,model,Fva,1024)
    np.savez_compressed(os.path.join(OUT,f'{TAG}_valpred.npz') if os.path.isabs(OUT) else f'{OUT}/itrfeat_{TAG}_valpred.npz',
        predtr=(ovt[:,:,0]*sd+mu).astype(np.float32), anchors_tr=AT,
        predva=(ovv[:,:,0]*sd+mu).astype(np.float32), anchors_va=AV)
    print(f'EVALVAL: train {ovt.shape} + val {ovv.shape} 前向转储 → itrfeat_{TAG}_valpred.npz',flush=True)
    import sys as _s3; _s3.exit(0)
o=predict(A,model,Fte,1024)
pred_lv=o[:,:,0]*sd+mu
truth=np.stack([pv[i+1:i+1+HOR] for i in A]); y=pv[A]
pdl=pred_lv-y[:,None]; tdl=truth-y[:,None]
mp,mt=pdl.mean(1),tdl.mean(1)
r2mean=float(1-((mp-mt)**2).sum()/((mt-mt.mean())**2).sum())
r2h30=float(1-((pdl[:,29]-tdl[:,29])**2).sum()/((tdl[:,29]-tdl[:,29].mean())**2).sum())
mods=('C1机理残差头+' if PHYS else '')+('C2特征token' if FEAT else '')+(f'{NFEAT}维' if FEAT else '')
mods=mods.rstrip('+') if mods else '纯冠军架构'
res={'model':f'iTransformer+{mods} (d{D_MODEL}, lr{LR}, 仅PV, 窗归一, ARM={ARM})','note':'vs run7wnM 0.5636; C1核T̂=softplus可学习初值16.5(闭环=开环92.4/5.6)','n':len(A),
 'mean_dy30_R2':r2mean,'delta_R2_h30':r2h30,'dy30_MAE':float(np.abs(mp-mt).mean()),'dy30_RMSE':float(np.sqrt(((mp-mt)**2).mean())),
 'train_min':round(time.time()-t0,1)}
if EVAL: res['recovered']=True  # HANDOFF规则6: 训练中断从ckpt回收须披露(单侧保守, 入均值须带披露)
np.savez_compressed(f'{OUT}/itrfeat_{TAG}.npz',pred=pred_lv,anchors=A,block=run[A].astype(np.int32))
json.dump(res,open(f'{OUT}/itrfeat_{TAG}_结果.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)  # Windows移植: utf-8 (GBK默认编码遇 '̂' 崩)
print(json.dumps(res,ensure_ascii=False),flush=True)
print(f'总耗时 {time.time()-t0:.0f}s',flush=True)

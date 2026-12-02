#!/usr/bin/env python
# ABTree 补丁: expAB(逐horizon条件化查询×patch轴) × hgbt1v2(树λ门斜坡) 架构级组合
# 作用域=副本 v106_loopformer_abtree.py; 移植v2纯化三件套: 列索引ft[-1]/fembed禁入/F-1维度
fn='/tmp/v106_newresearch/expab/v106_loopformer_abtree.py'
src=open(fn).read(); n0=len(src)

# 1) env
a="PATCH_TOK=int(os.environ.get('PATCH_TOK','0')); PATCHL=int(os.environ.get('PATCHL','12')); PSTRIDE=int(os.environ.get('PSTRIDE','6')); HQINIT=int(os.environ.get('HQINIT','0'))"
assert src.count(a)==1, f'env {src.count(a)}'
src=src.replace(a,a+"; HGBT=int(os.environ.get('HGBT','0')); HGBT_CACHE=os.environ.get('HGBT_CACHE','/tmp/v106_newresearch/slope_run/hgb_teacher.npz')")

# 2) __init__ 签名
b="patch_tok=0,patch_l=12,patch_stride=6,hqinit=0):"
assert src.count(b)==1, f'sig {src.count(b)}'
src=src.replace(b,"patch_tok=0,patch_l=12,patch_stride=6,hqinit=0,hgbt=0):")

# 3) attrs
c="self.patch_tok=patch_tok; self.pl=patch_l; self.ps=patch_stride"
assert src.count(c)==1, f'attrs {src.count(c)}'
src=src.replace(c,c+"; self.hgbt=hgbt")

# 4) λ模块
d="        self.embed=nn.Linear(L,D); self.fembed=nn.Linear(F,D) if useF else None"
assert src.count(d)==1, f'mod {src.count(d)}'
src=src.replace(d,d+"""
        if hgbt==1:  # ABTree: 树第二教师λ门(v2纯化:仅斜坡单通道,零初始化免WD)
            self.lam=nn.Parameter(torch.tensor(0.0))""")

# 5) fembed泄漏封死
e="""        if self.useF:
            tf=self.lnf(self.fembed(ft)).unsqueeze(1)"""
assert src.count(e)==1, f'fembed {src.count(e)}'
src=src.replace(e,"""        if self.useF:
            tf=self.lnf(self.fembed(ft[:, :-1] if self.hgbt==1 else ft)).unsqueeze(1)  # v2: 树列禁入fembed(仅λ门斜坡通道)""")

# 6) tch merge (树列在ft末尾-1)
f="            tch=ft[:,-2-self.n_tail] if self.kap else ft[:,-1-self.n_tail]  # 教师列; n_tail=教师之后的列数(κ/calib/tp/spec)"
assert src.count(f)==1, f'tch {src.count(f)}'
src=src.replace(f,f+"""
            if self.hgbt==1: tch=tch+self.lam*ft[:,-1]  # v2: 树残差列(列尾-1)λ门混合""")

# 7) 缓存装载 (TEACH块后, NFEAT重算前)
g="NFEAT=Ftr.shape[1]  # TEACH后重算(修复loopformer插入点在NFEAT之后的时序bug; v2: KAPPAκ列在此前已拼入)"
assert src.count(g)==1, f'cache {src.count(g)}'
src=src.replace(g,"""if HGBT==1:
    assert TEACH, 'HGBT需要TEACH=1(教师列在场)'
    mh=np.load(HGBT_CACHE); _rh=mh['roworder']
    _ph=-np.ones(len(pv),np.int64); _ph[_rh]=np.arange(len(_rh))
    _cH=np.concatenate([_ph[AT],_ph[AV],_ph[A]])
    assert (_cH>=0).all(), 'HGBT缓存行序不匹配'
    _hcol=(mh['hgb_resid'][_cH]/sd)[:,None].astype(np.float32)  # z单位(同教师列tep/sd约定)
    Ftr=np.concatenate([Ftr,_hcol[:len(AT)]],1); Fva=np.concatenate([Fva,_hcol[len(AT):len(AT)+len(AV)]],1); Fte=np.concatenate([Fte,_hcol[len(AT)+len(AV):]],1)
    print(f'HGBT第二教师列(ABTree): seed={int(mh["seed"])} 残差列落盘 → NFEAT={Ftr.shape[1]}',flush=True)
"""+g)

# 8) 实例化: F-1 + n_tail+1 + kwarg
h="model=ICDD(len(CH),LOOK,HOR,NFEAT,D=D_MODEL,"
assert src.count(h)==1, f'inst {src.count(h)}'
src=src.replace(h,"model=ICDD(len(CH),LOOK,HOR,NFEAT-(1 if HGBT==1 else 0),D=D_MODEL,")
i="+(8 if SPEC_TOK==1 else 0),diff_tok=DIFF_TOK"
assert src.count(i)==1, f'ntail {src.count(i)}'
src=src.replace(i,"+(8 if SPEC_TOK==1 else 0)+(1 if HGBT==1 else 0),diff_tok=DIFF_TOK")
j="hqinit=HQINIT).to(DEV)"
assert src.count(j)==1, f'kwarg {src.count(j)}'
src=src.replace(j,"hqinit=HQINIT,hgbt=HGBT).to(DEV)")

# 9) optimizer λ免WD
k="opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WD)"
assert src.count(k)==1, f'opt {src.count(k)}'
src=src.replace(k,"""if HGBT==1:
    _mid={id(p) for n,p in model.named_parameters() if n.startswith(('lam',))}
    opt=torch.optim.Adam([{'params':[p for p in model.parameters() if id(p) not in _mid],'weight_decay':WD},{'params':[p for p in model.parameters() if id(p) in _mid],'weight_decay':0.0}],lr=LR)  # λ免WD(WD死锁免疫)
else:
"""+k)

# 10) json标签
l="if RESID==2: _sws+=', RESID=2(MLP残差头)'"
assert src.count(l)==1, f'sws {src.count(l)}'
src=src.replace(l,l+"\nif HGBT==1: _sws+=', HGBT=1v2-ABTree(树列禁入fembed,λ门斜坡单通道)'")

open(fn,'w').write(src)
print('patched ABTree, delta chars:',len(src)-n0)

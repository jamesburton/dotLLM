import os, glob, numpy as np
d='trace'; V=248320
special=set(np.fromfile(d+'/special.i32',dtype=np.int32).tolist())
labs=sorted(os.path.basename(p)[:-10] for p in glob.glob(d+'/*.draft.tsv'))
data={l:(np.fromfile(f'{d}/{l}.seq.i32',dtype=np.int32),np.loadtxt(f'{d}/{l}.draft.tsv',dtype=np.int64,ndmin=2)) for l in labs}
ROUND=36.8; HEAD=2.43; K=2
def net(N, excl=()):
    Ls=set(range(N)) if N else None
    base_tok=new_tok=rounds=0; per={}
    for l,(seq,rows) in data.items():
        if l in excl: continue
        bt=nt=r=0
        # group rows into rounds by commitLen
        i=0
        while i<len(rows):
            c=rows[i][0]; grp=[]
            while i<len(rows) and rows[i][0]==c: grp.append(rows[i]); i+=1
            ctx=set(seq[:c].tolist())
            acc=sum(g[3] for g in grp)
            j=len(grp)
            for idx,g in enumerate(grp):
                t=g[2]
                if not (Ls is None or t in Ls or t in special or t in ctx): j=idx; break
                ctx.add(t)
            bt+=1+acc; nt+=1+min(acc,j); r+=1
        base_tok+=bt; new_tok+=nt; rounds+=r; per[l]=nt/bt
    sub_ms = HEAD*N/V + 0.05 if N else HEAD
    new_round = ROUND - K*(HEAD-sub_ms)
    speed = (new_tok/new_round)/(base_tok/ROUND)
    return speed, new_tok/base_tok, per
for N in (16384,32768,65536,98304,131072,163840):
    s,t,per=net(N); s2,t2,_=net(N,('chinese',))
    print(f'{N:6d}: predicted MTP tok/s x{s:.3f} (tokens kept {t:.3f}); without chinese x{s2:.3f} | worst workload tokens kept {min(per.values()):.3f} ({min(per,key=per.get)})')

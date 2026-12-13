import os, glob, numpy as np
d='trace'; V=248320
special=set(np.fromfile(d+'/special.i32',dtype=np.int32).tolist())
rng=np.random.default_rng(1234)
labs=sorted(os.path.basename(p)[:-10] for p in glob.glob(d+'/*.draft.tsv'))
data={l:(np.fromfile(f'{d}/{l}.seq.i32',dtype=np.int32),np.loadtxt(f'{d}/{l}.draft.tsv',dtype=np.int64,ndmin=2)) for l in labs}
def rate(N, ctx_on, rand=False, excl=()):
    L = rng.choice(V,N,replace=False) if rand else np.arange(N)
    Ls=set(L.tolist()); n=o=a=lost=0
    for l,(seq,rows) in data.items():
        if l in excl: continue
        for commit,step,t,acc in rows:
            inl = t in Ls or t in special or (ctx_on and t in set(seq[:commit].tolist()))
            n+=1; a+=acc
            if not inl: o+=1; lost+=acc
    return 100*o/n, 100*lost/a
print('static-only random16k (control, no ctx):', rate(16384,False,True))
print('static-only low16k (no ctx):', rate(16384,False))
for N in (16384,32768,49152,65536,98304,131072):
    print(N, 'all', ['%.1f/%.1f'%rate(N,True)], 'no-chinese', ['%.1f/%.1f'%rate(N,True,excl=('chinese',))])

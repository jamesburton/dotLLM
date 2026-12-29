import sys,struct,numpy as np
def load(p):
    b=open(p,'rb').read(); nctx,nv,nch=struct.unpack('<3i',b[8:20]); off=20+4*nctx*nch
    first=nctx//2; ns=nctx-1-first; slots=2*((nv+1)//2)+4
    rows=np.frombuffer(b,np.uint16,offset=off).reshape(nch,ns,slots)
    sc=rows[:,:,:4].copy().view(np.float32)  # scale,min
    return nctx,nv,nch,rows,sc
a,b=sys.argv[1],sys.argv[2]; lim=int(sys.argv[3]) if len(sys.argv)>3 else 10**9
A=load(a); B=load(b); nv=A[1]
kl=[];top=[]
for c in range(A[2]):
    for i in range(min(A[3].shape[1],lim)):
        la=A[4][c,i,0]*A[3][c,i,4:4+nv].astype(np.float64)+A[4][c,i,1]
        lb=B[4][c,i,0]*B[3][c,i,4:4+nv].astype(np.float64)+B[4][c,i,1]
        m=la>-16; pa=np.exp(la[m]); lse=np.log(np.exp(lb).sum())
        kl.append((pa*(la[m]-(lb[m]-lse))).sum()); top.append(np.argmax(la)==np.argmax(lb))
print('n',len(kl),'mean KL',np.mean(kl),'max',np.max(kl),'top1',np.mean(top))

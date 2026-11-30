import itertools
import math
from collections import defaultdict
import cv2
import numpy as np


P_MERGE,MAXK,LEN,ANG=0.5,6,8,60


def strokes_of(segs,nlab,clab,nc,deg,rep):
    odd=np.zeros(nc,int)
    for s in segs:
        if s['ends']:
            odd[clab[s['ys'][0],s['xs'][0]]]+=s['ends']
    for i in range(1,len(deg)):
        if rep[i]==i and deg[i]%2:
            y,x=np.argwhere(nlab==i)[0]
            odd[clab[y,x]]+=1
    return int(sum(max(1,(odd[c]+1)//2) for c in range(1,nc)))


def cand(sk,sw,dt):
    from . import pixel as WP
    nd,segs,nlab,slab=WP.skel_graph(sk,sw); rep,deg=WP.merge_bridges(nd,segs,dt,sw)
    nc,clab=cv2.connectedComponents(sk.astype(np.uint8),connectivity=8)
    v0=strokes_of(segs,nlab,clab,nc,deg,rep)
    swc=min(float(sw),14.0)
    cen={}
    for i in set(rep[1:]):
        if i:
            pts=np.concatenate([np.argwhere(nlab==j) for j in range(1,len(rep)) if rep[j]==i])
            cen[i]=pts.mean(0)[::-1]
    inc=defaultdict(list)
    for k,s in enumerate(segs):
        for n in set(s['nodes']):
            inc[rep[n]].append(k)
    def leave(k,c):
        s=segs[k]; p=np.column_stack([s['xs'],s['ys']]).astype(float); d=np.hypot(*(p-c).T)
        q=p[d<=3*swc]
        if len(q)==0: return None
        v=(q-c).mean(0); n=np.hypot(*v)
        return v/n if n>1e-6 else None
    C=[]
    for k,s in sorted(enumerate(segs),key=lambda t:t[1]['px']):
        if s['ends']!=0 or len(s['nodes'])!=2: continue
        a,b=rep[s['nodes'][0]],rep[s['nodes'][1]]
        if a==b or deg[a]!=3 or deg[b]!=3 or s['px']>LEN*swc: continue
        ax=cen[a]-cen[b]; L=np.hypot(*ax)
        if L<1e-6: continue
        ax=ax/L; ok=True
        for nd_,sg in ((a,1),(b,-1)):
            oth=[j for j in inc[nd_] if j!=k]
            if len(oth)!=2: ok=False; break
            for j in oth:
                t=leave(j,cen[nd_])
                if t is None or float(t@(ax*sg))<math.cos(math.radians(ANG)): ok=False
        if ok: C.append((a,b))
    used=set(); M=[]
    for a,b in C:
        if a not in used and b not in used:
            used|={a,b}; M.append((a,b))
    M=M[:MAXK]
    def val(sub):
        r=list(rep); d=list(deg)
        for a,b in sub:
            d[a]=d[a]+d[b]-2; d[b]=0
            r=[a if x==b else x for x in r]
        return strokes_of(segs,nlab,clab,nc,d,r)
    dist=defaultdict(float)
    for m in range(len(M)+1):
        for sub in itertools.combinations(M,m):
            dist[val(sub)]+=P_MERGE**m*(1-P_MERGE)**(len(M)-m)
    return v0,len(M),{int(k):float(v) for k,v in dist.items()},val(M)


def one(job):
    no,pos,path=job
    from . import pixel as WP
    from .local_crops import _load448
    g=np.asarray(_load448(path)); m=WP.cell_mask(g)
    if m.sum()<20: return None
    sk=WP.thin(m)
    if not sk.any(): return None
    dt=WP._dt(m); sw=WP.stroke_width(m,sk); sk=WP.prune(sk,sw,spur=WP.STROKE_SPUR)
    v0,k,d,h=cand(sk,sw,dt)
    return dict(编号=no,pos=pos,v0=v0,k=k,软=d,硬=h)

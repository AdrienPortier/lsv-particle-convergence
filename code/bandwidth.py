"""Error of the leverage function for N=4*10^4 paths and several bandwidths eps=eps0*N^(-1/5) (capped Bergomi model)"""
import json, os, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
import analyse as an
from particle import density, main
E0=(0.025,0.05,0.1,0.2,0.4,0.8)
def job(a): main("capped",a[1],40000,32,a[0],200)
def err(lam,e0):
    V,V1,V2,nr,_,_=an.refcurve("capped"); D=an.load(f"../data/capped_lam{lam}_N40000_e{e0}_nh200_s*.json"); C=np.array([c for d in D for c in d["curves"]])[:,1:]; tj=np.arange(1,11)/10; nh=200; xs=an.xs
    x,p=density(100,1.0); W=[]
    for j in range(1,10):
        q=p[10*(j+1)-1]; F=np.cumsum(q); lo,hi=np.interp([.01,.99],F,x); w=np.interp(xs,x,q)*((xs>=lo)&(xs<=hi)); W.append(w/w.sum()/9)
    W=np.array(W); R=np.array([[np.interp(t-1/nh,tj-1/nr,V[:,i]) for i in range(len(xs))] for t in tj[1:]])
    with np.errstate(all="ignore"): U=1/C[:,:,0]
    U=np.where(np.isfinite(U),U,R); m=np.sqrt(((U.mean(0)/R-1)**2*W).sum()); return 100*np.sqrt(((U/R-1)**2*W).sum((1,2)).mean()),100*m
if __name__=="__main__":
    todo=[(e,l) for l in (1.0,-1.0) for e in E0 if not os.path.exists(f"../data/capped_lam{l}_N40000_e{e}_nh200_s0.json")]
    with ProcessPoolExecutor(6) as ex: list(ex.map(job,todo))
    for l in (1.0,-1.0): print(l," ".join("(%.4f,%.3f)"%(e*40000**-.2,err(l,e)[0]) for e in E0)," systematic part"," ".join("%.2f"%err(l,e)[1] for e in E0))

"""Tables and figures of the article from the files of ../data"""
import json, glob, os, sys, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from particle import density
load=lambda pat:[json.load(open(f)) for f in sorted(glob.glob(pat))]
LAMS=("1.0","0.08","-1.0"); xs=np.linspace(-.6,.45,106)
def refcurve(mod):
    D=load(f"../data/{mod}_lam1.0_N{640000 if mod=='rough' else 2560000}_e0.1_nh*_s*.json"); C=np.array([c for d in D for c in d["curves"]]); nh=D[0]["nh"]; v=np.array([a for d in D for a in d["vals"]])
    V=lambda C:C[:,:,2].sum(0)/np.maximum(C[:,:,1].sum(0),1e-300)
    return V(C),V(C[::2]),V(C[1::2]),nh,v,D[0]["N"]
def main(mods=("bergomi","capped","rough")):
    x,p=density(100,1.0); S={}
    for mod in mods:
        Vr,V1,V2,nr,vr,Nr=refcurve(mod); tj=np.arange(1,11)/10; W=[]
        for j in range(1,10):                        # dates 0.2,...,1, between the 1% and 99% quantiles of the market
            q=p[10*(j+1)-1]; F=np.cumsum(q); lo,hi=np.interp([.01,.99],F,x); w=np.interp(xs,x,q)*((xs>=lo)&(xs<=hi)); W.append(w/w.sum()/9)
        W=np.array(W); at=lambda V,nh:np.array([[np.interp(t-1/nh,tj-1/nr,V[:,i]) for i in range(len(xs))] for t in tj[1:]])
        noise=np.sqrt((W*(V1[1:]/V2[1:]-1)**2).sum())/2
        print(f"{mod}: reference N={Nr}, {len(vr)} runs, noise of V {100*noise:.2f}%; fwd {vr[:,7].mean():.5f} ({vr[:,7].std()/len(vr)**.5:.5f}) up-out {vr[:,8].mean():.5f} ({vr[:,8].std()/len(vr)**.5:.5f}); iv rmse {np.round(1e4*np.sqrt(((vr[:,:7]-np.array(load(f'../data/{mod}_lam1.0_N{Nr}_e0.1_*.json')[0]['iv']))**2).mean(0)),1)}")
        for lam in LAMS:
            E=[];Ns=[]
            for N in (10000,40000,160000,640000):
                D=load(f"../data/{mod}_lam{lam}_N{N}_e0.2_nh*_s*.json")
                if not D: continue
                C=np.array([c for d in D for c in d["curves"]])[:,1:]; v=np.array([a for d in D for a in d["vals"]]); iv=np.array(D[0]["iv"]); nh=D[0]["nh"]; R=at(Vr,nh)
                with np.errstate(all="ignore"): V=1/C[:,:,0]
                bad=~np.isfinite(V)&(W[None]>0); V=np.where(np.isfinite(V),V,R); e=np.sqrt(((V/R-1)**2*W).sum((1,2)).mean()); m=np.sqrt(((V.mean(0)/R-1)**2*W).sum())
                E.append(e); Ns.append(N); tm=np.median([t for d in D for t in d["time"]]); r=1e4*np.sqrt(((v[:,:7]-iv)**2).mean(0)); b=1e4*(v[:,:7]-iv).mean(0)
                f=[1e4*np.sqrt(((v[:,c]-vr[:,c].mean())**2).mean()) for c in (7,8)]
                S[mod,lam,N]=dict(err=e,bias=m,iv=r.tolist(),ivb=b.tolist(),fwd=f[0],up=f[1],time=tm,runs=len(v),nh=nh)
                print(f"  lam {lam:>6} N {N:>7} nh {nh} runs {len(v):>2} empty {bad.sum()} | V err {100*e:5.2f}% bias {100*m:5.2f}% | iv rmse",np.round(r,1),"bias",np.round(b[[0,3,6]],1),f"| fwd {f[0]:.1f} up {f[1]:.1f} bp | time {tm:.2f}")
            if len(E)>1: print("     slope %.3f"%np.polyfit(np.log(Ns),np.log(E),1)[0])
    return S
if __name__=="__main__": main(tuple(sys.argv[1:]) or ("bergomi","capped","rough"))

"""LaTeX tables and pgfplots coordinates of the article, computed from ../data. Usage: python figures.py out.json"""
import sys, json, numpy as np
import analyse as an
from analyse import refcurve, load, xs
import bandwidth as bw
NS=(10000,40000,160000,640000); LAB=("1.0","0.08","-1.0"); COL={"1.0":r"\us, $\lambda=1$","0.08":r"\us, $\lambda=0.08$","-1.0":r"\soa"}
TEXN={10000:r"10^4",40000:r"4\times10^4",160000:r"1.6\times10^5",640000:r"6.4\times10^5"}
pts=lambda X,Y,f="(%.4g,%.4g)":" ".join(f%(a,b) for a,b in zip(X,Y))
def best(v,d): m=min(round(a,d) for a in v); return [(r"\textbf{%.*f}" if round(a,d)==m else "%.*f")%(d,a) for a in v]
def run():
    S=an.main(("bergomi","capped","capped1","rough")); o={}
    for m in ("bergomi","capped","capped1","rough"):
        for l in LAB:
            N=[n for n in NS if (m,l,n) in S]
            if N: o[f"ERR:{m}:{l}"]=pts(N,[100*S[m,l,n]["err"] for n in N]); o[f"SLOPE:{m}:{l}"]="%.2f"%np.polyfit(np.log(N),np.log([S[m,l,n]["err"] for n in N]),1)[0]
    o["REFLINE"]=pts((1e4,6.4e5),(8,8*64**-.4)); o["REFLABEL"]="9e4,3.6"
    for m,c in (("bergomi","B"),("capped","C")):
        R=[];X=[]
        for n in NS:
            r=[];x=[]
            for i in (0,3,6): r+=["%.0f"%S[m,l,n]["iv"][i] if S[m,l,n]["iv"][i]>=100 else "%.1f"%S[m,l,n]["iv"][i] for l in LAB]
            for q in ("fwd","up"): x+=["%.1f"%S[m,l,n][q] for l in LAB]
            R.append(f"${TEXN[n]}$ & "+" & ".join(r)+r"\\"); X.append(f"${TEXN[n]}$ & "+" & ".join(x)+r"\\")
        o["IV"+c]="\n".join(R); o["EX"+c]="\n".join(X)
    T=json.load(open("../data/timing.json")); rows=[]
    for l in LAB:
        r=[]
        for m in ("bergomi","capped"):
            E=np.log([100*S[m,l,n]["err"] for n in NS]); t=np.log([T[l][str(n)] for n in NS])
            for e in (4,2,1): r.append("%.2g"%np.exp(np.interp(-np.log(e),-E,t)) if E[-1]<np.log(e)<E[0] else ("---" if E[-1]>=np.log(e) else "$<$%.2g"%np.exp(t[0])))
        rows.append(COL[l]+" & "+" & ".join(r)+r"\\")
    o["TIMEROWS"]="\n".join(rows)
    V,_,_,nr,_,_=refcurve("capped"); vm=0
    for j,t in ((4,"0.5"),(9,"1")):
        I=(xs>-.55)&(xs<.4); o[f"REF:{t}"]=pts(xs[I],V[j][I],"(%.3f,%.4f)")
        for n in (10000,640000):
            D=load(f"../data/capped_lam1.0_N{n}_e0.2_*_s0.json")[0]; J=np.array(D["curves"][0][j][0]); ok=I&(J>0); o[f"ONE:{t}:{n}"]=pts(xs[ok],1/J[ok],"(%.3f,%.4f)"); vm=max(vm,(1/J[ok]).max())
    o["VMAX"]="%.1f"%(np.ceil(vm*2)/2)
    for k,l in (("BWN",1.0),("BWK",-1.0)): o[k]=" ".join("(%.4f,%.3f)"%(e*40000**-.2,bw.err(l,e)[0]) for e in bw.E0)
    return o
if __name__=="__main__":
    o=run(); json.dump(o,open(sys.argv[1],"w"),indent=0)
    for k,v in o.items():
        if k[:4] not in ("REF:","ONE:"): print(k,":",v)

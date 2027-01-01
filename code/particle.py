"""Particle method for the calibrated local-stochastic volatility model, nodes shared by two (hat functions).
Leverage at the node k: L_k = sigma^2 * min(P_k/a_k, K)^(1-lam) * a_k/b_k ; lam=1 is the standard estimator;
lam=-1 is the usual kernel estimator, evaluated at the price of each path.
Usage: python particle.py model lam N runs [eps0] [nh] [K] ; writes ../data/<name>.json"""
import numpy as np, numba as nb, sys, json, time, os
from scipy.linalg import solve_banded
from scipy.stats import norm
from scipy.optimize import brentq
MODELS={"bergomi":(0,2.0,1.0,-0.7,0.0,1e9),"capped":(0,2.5,1.0,-0.7,0.1,10.0),"rough":(1,1.5,0.1,-0.7,0.0,1e9),"capped1":(0,2.5,1.0,-1.0,0.1,10.0)}
#        type, vol of log-variance, mean reversion or Hurst index, correlation, lower and upper cap of A
XM=2.4; KS=np.array([.7,.8,.9,1.,1.1,1.2,1.3])
@nb.njit(cache=True)
def sig(t,x): return 0.2*(1.0-0.5*np.tanh(2.0*x))+0.05*np.exp(-4.0*t)
@nb.njit(cache=True)
def sim(N,eps,nh,T,seed,typ,om,ka,rho,lo,hi,lam,K,P,half):
    np.random.seed(seed); h=T/nh; sh=np.sqrt(h); r2=np.sqrt(max(0.0,1-rho*rho)); m=int(np.ceil(XM/eps)); M=2*m+2
    fe=eps; MF=2; J8=np.zeros(2); X=np.zeros(N); Z=np.zeros(N); A=np.ones(N); mx=np.zeros(N); XH=np.zeros(N); a=np.zeros((nh,M)); b=np.zeros((nh,M)); J=np.zeros((nh,M))
    ex=np.exp(-ka*h); sx=np.sqrt((1-ex*ex)/(2*ka)); w=np.zeros(nh); dB=np.zeros((N if typ==1 else 1,nh)); va=0.0
    if typ==1:
        for i in range(nh): w[i]=np.sqrt(2*ka)*(((i+1)*h)**(ka+.5)-(i*h)**(ka+.5))/((ka+.5)*h)
    for k in range(nh):
        tm=(k+.5)*h
        for l in range(N):
            u=min(max(X[l]/eps+m,0.0),M-1.001); i=int(u); v=u-i; a[k,i]+=1-v; a[k,i+1]+=v; b[k,i]+=(1-v)*A[l]; b[k,i+1]+=v*A[l]
        if lam<0:                                  # usual kernel estimator: quartic kernel with the variance of two hat functions
            fe=eps/8; MF=M*8; fa=np.zeros(MF); fb=np.zeros(MF); J8=np.zeros(MF)
            for l in range(N):
                u=min(max(X[l]/fe+8*m,0.0),MF-1.001); i=int(u); v=u-i; fa[i]+=1-v; fa[i+1]+=v; fb[i]+=(1-v)*A[l]; fb[i+1]+=v*A[l]
            hw=eps*np.sqrt(7/3)/fe; q0=int(hw)
            for i in range(MF):
                sa=0.0; sb=0.0
                for j in range(max(0,i-q0),min(MF,i+q0+1)):
                    e=(1-((i-j)/hw)**2)**2; sa+=e*fa[j]; sb+=e*fb[j]
                if sb>0: J8[i]=sa/sb
            for i in range(M): J[k,i]=J8[8*i]
        for i in range(M):
            if b[k,i]>0 and lam>=0:
                q=1.0
                if lam<1: q=min(P[k,i]*N/a[k,i],K)**(1-lam)
                J[k,i]=q*a[k,i]/b[k,i]
        for l in range(N):
            u=min(max(X[l]/eps+m,0.0),M-1.001); i=int(u); v=u-i
            g=(1-v)*J[k,i]+v*J[k,i+1]
            if lam<0:
                u=min(max(X[l]/fe+8*m,0.0),MF-1.001); i=int(u); v=u-i; g=(1-v)*J8[i]+v*J8[i+1]
            c=sig(tm,X[l])**2*g*A[l]; z=np.random.normal(); y=rho*z+r2*np.random.normal()
            X[l]+=np.sqrt(c)*sh*z-0.5*c*h
            if typ==0: Z[l]=ex*Z[l]+sx*y
            else: dB[l,k]=sh*y
            if (k+1)%(nh//10)==0 and X[l]>mx[l]: mx[l]=X[l]
            if k+1==half: XH[l]=X[l]
        if typ==0: va=(1-np.exp(-2*ka*(k+1)*h))/(2*ka)
        else:
            va+=w[k]**2*h
            for l in range(N):
                y=0.0
                for j in range(k+1): y+=w[k-j]*dB[l,j]
                Z[l]=y
        for l in range(N): A[l]=min(max(np.exp(om*Z[l]-0.5*om*om*va),lo),hi)
    return X,XH,mx,a/N,b/N,J
def density(nh,T,dx=0.0025,sub=8):
    """density of the local volatility model in x=log S at the dates k*h (finite volumes, implicit start)"""
    n=int(round(XM/dx)); x=(np.arange(2*n+1)-n)*dx; p=np.zeros(2*n+1); p[n]=1; out=[p.copy()]; d=T/nh/sub
    pu=1/(1+np.exp(dx)); cst=1/((np.exp(dx)-1)*(1-np.exp(-dx)))
    for k in range(nh):
        for s in range(sub):
            r=sig((k+(s+.5)/sub)*T/nh,x)**2*cst; r[0]=r[-1]=0; th=1.0 if k<2 else .5
            ab=np.zeros((3,len(x))); ab[1]=1+th*d*r; ab[0,1:]=-th*d*r[1:]*(1-pu); ab[2,:-1]=-th*d*r[:-1]*pu
            q=p*(1-(1-th)*d*r); q[1:]+=(1-th)*d*(r*p)[:-1]*pu; q[:-1]+=(1-th)*d*(r*p)[1:]*(1-pu); p=solve_banded((1,1),ab,q)
        out.append(p.copy())
    return x,np.array(out)
def nodes(x,p,eps):
    m=int(np.ceil(XM/eps)); M=2*m+2; u=np.clip(x/eps+m,0,M-1.001); i=u.astype(int); v=u-i; P=np.zeros((len(p),M))
    for k in range(len(p)): P[k]=np.bincount(i,p[k]*(1-v),M)+np.bincount(i+1,p[k]*v,M)
    return P
def bs(K,v): d=(np.log(1/K)+v*v/2)/v; return norm.cdf(d)-K*norm.cdf(d-v)
def iv(c,K):
    try: return brentq(lambda v:bs(K,v)-c,1e-4,4)
    except Exception: return np.nan
def main(model,lam,N,runs,eps0=0.2,nh=100,K=10.0,seed0=0,T=1.0,save=True):
    eps=eps0*N**-.2; bar=np.log(1.25); typ,om,ka,rho,lo,hi=MODELS[model]; x,p=density(nh,T); P=nodes(x,p,eps)
    sim(200,.1,20,T,0,typ,om,ka,rho,lo,hi,lam,K,nodes(x,p,.1),10); S=np.exp(x); ivm=np.array([iv((p[-1]*np.maximum(S-k,0)).sum(),k) for k in KS]); res=[]; tt=[]; xs=np.linspace(-.6,.45,106); cu=[]
    ks=list(range(nh//10-1,nh,nh//10)); m=int(np.ceil(XM/eps)); xn=(np.arange(2*m+2)-m)*eps
    for s in range(runs):
        t0=time.time(); X,XH,mx,a,b,J=sim(N,eps,nh,T,seed0+s,typ,om,ka,rho,lo,hi,lam,K,P,nh//2); tt.append(time.time()-t0); E=np.exp(X)
        res.append([iv(np.maximum(E-k,0).mean(),k) for k in KS]+[np.maximum(np.exp(X-XH)-1,0).mean(),(np.maximum(E-1,0)*(mx<bar)).mean(),E.mean()])
        cu.append([[np.interp(xs,xn,J[k]).tolist(),np.interp(xs,xn,a[k]).tolist(),np.interp(xs,xn,b[k]).tolist()] for k in ks])
    d=dict(model=model,lam=lam,N=N,eps=eps,nh=nh,K=K,iv=ivm.tolist(),vals=res,time=tt,xs=xs.tolist(),curves=cu); v=np.array(res)
    if save: os.makedirs("../data",exist_ok=True); json.dump(d,open(f"../data/{model}_lam{lam}_N{int(N)}_e{eps0}_nh{nh}_s{seed0}.json","w"))
    print(model,"lam",lam,"N",N,"nh",nh,"eps %.4f"%eps,"time %.2f"%np.median(tt),"iv rmse bp",np.round(1e4*np.sqrt(((v[:,:7]-ivm)**2).mean(0)),1),"bias",np.round(1e4*(v[:,:7]-ivm).mean(0),1),"fwd start %.5f (%.5f) up-out %.5f (%.5f) E[S] %.4f"%(v[:,7].mean(),v[:,7].std(),v[:,8].mean(),v[:,8].std(),v[:,9].mean()),flush=True)
if __name__=="__main__":
    g=sys.argv; main(g[1],float(g[2]),int(float(g[3])),int(g[4]),*(float(z) for z in g[5:6]),*(int(z) for z in g[6:7]),*(float(z) for z in g[7:8]),*(int(z) for z in g[8:9]))

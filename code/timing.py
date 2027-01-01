"""Time of one run of each estimator on one core; the three estimators are measured side by side, under the same conditions.
Usage: python timing.py  (nothing else should run at the same time)"""
import json, time, os, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from concurrent.futures import ProcessPoolExecutor
from particle import sim, density, nodes, MODELS
def one(lam):
    typ,om,ka,rho,lo,hi=MODELS["capped"]; T={}; x,p=density(20,1.0,sub=1); sim(200,.1,20,1.0,0,typ,om,ka,rho,lo,hi,lam,10.0,nodes(x,p,.1),10)
    for N,nh in ((640000,800),(160000,400),(40000,200),(10000,100)):
        x,p=density(nh,1.0,sub=1); eps=.2*N**-.2; P=nodes(x,p,eps); t=[]
        for k in range(1 if N>2e5 else 5): a=time.time(); sim(N,eps,nh,1.0,k,typ,om,ka,rho,lo,hi,lam,10.0,P,nh//2); t.append(time.time()-a)
        T[str(N)]=float(np.median(t))
    return T
if __name__=="__main__":
    L=(1.0,0.08,-1.0)
    with ProcessPoolExecutor(3) as ex: T=dict(zip(map(str,L),ex.map(one,L)))
    json.dump(T,open("../data/timing.json","w")); print(T)

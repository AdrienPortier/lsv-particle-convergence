"""Largest exponent lambda allowed by the condition (1.6) as a function of the ratio r, and the explicit choice"""
import numpy as np
def ok(lam,r):
    w=np.linspace(r**-.5,1,4001); return np.all(lam*(1-w**2)*(r*w**2-1)<4*w**2+4*np.sqrt(lam)*w)
def largest(r):
    if ok(1,r): return 1.0
    lo,hi=0.0,1.0
    for _ in range(40):
        m=(lo+hi)/2; lo,hi=(m,hi) if ok(m,r) else (lo,m)
    return lo
if __name__=="__main__":
    for q in (2,3,4,4.4,5,6,8,10,15,20,30,40): print("sqrt(r)=%5.1f  largest %.4f  explicit %.4f"%(q,largest(q*q),min(1,4/(q-1)**2 if q>1 else 1)))

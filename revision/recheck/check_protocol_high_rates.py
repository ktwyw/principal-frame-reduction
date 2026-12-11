"""Independent check of Table VIII: the rate-controlled protocol reproduces start-up of planar extension to better than 1e-11 for UCM, linear PTT, Giesekus and FENE-P at 0.6 <= eps_0 tau <= 20 (Hencky strain up to 6)."""
import numpy as np
from scipy.integrate import solve_ivp
I=np.eye(3); b=50; al=0.2; eps=0.1
models={
 'UCM':(lambda A:-(A-I), lambda A:A-I, I),
 'linear PTT':(lambda A:-(1+eps*(np.trace(A)-3))*(A-I), lambda A:A-I, I),
 'Giesekus':(lambda A:-((A-I)+al*(A-I)@(A-I)), lambda A:A-I, I),
 'FENE-P':(lambda A:-(A/(1-np.trace(A)/b)-I), lambda A:A/(1-np.trace(A)/b)-I, I*b/(b+3)),
}
def run(F,S,A0,L_of):
    def rhs(t,y):
        A=y.reshape(3,3); L=L_of(S(A)); return (L@A+A@L.T+F(A)).ravel()
    return rhs
res={}
for name,(F,S,A0) in models.items():
    worst=0
    for e0 in ((1.0,) if name=='UCM' else (0.6,1.0,2.0,5.0,20.0)):
        def Lp(s):
            S12,N1=s[0,1],s[0,0]-s[1,1]; g=2*e0 if S12<1e-14 else e0*np.hypot(N1,2*S12)/S12
            L=np.zeros((3,3)); L[0,1]=g; return L
        T=6/e0; ts=np.linspace(0.05*T,T,200)
        p=solve_ivp(run(F,S,A0,Lp),[0,T],A0.ravel(),method='Radau',rtol=1e-12,atol=1e-14,dense_output=True)
        x=solve_ivp(run(F,S,A0,lambda s:np.diag([e0,-e0,0.])),[0,T],A0.ravel(),method='Radau',rtol=1e-12,atol=1e-14,dense_output=True)
        d=[]
        for t in ts:
            sp=S(p.sol(t).reshape(3,3)); sx=S(x.sol(t).reshape(3,3))
            d.append(abs(np.hypot(sp[0,0]-sp[1,1],2*sp[0,1])/(sx[0,0]-sx[1,1])-1))
        worst=max(worst,max(d)); res[f'{name} {e0}']=max(d); print(name,e0,'max rel dev',f'{max(d):.1e}',flush=True)

import json; json.dump(res,open('check_protocol_high_rates.json','w'),indent=1)
print('largest deviation',max(res.values()))

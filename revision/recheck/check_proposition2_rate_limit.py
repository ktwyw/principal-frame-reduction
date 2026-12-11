"""Independent check: the off-diagonal model of example (b) follows the protocol (sigma_12 > 0) up to eps_0 tau = 0.4 but not at 0.45; shear-stress change in the steady state 41% at 0.4 (39% within the first 8 tau)."""
import numpy as np
from scipy.integrate import solve_ivp
al,k1,k2=0.2,0.2,0.1
com=lambda A,B:A@B-B@A
def F(s,L,on=True):
    D,W=(L+L.T)/2,(L-L.T)/2
    out=W@s-s@W+D@s+s@D+2*D-(s+al*s@s)
    if on: out=out-k1*com(s,com(s,D))+k2*np.trace(D@D)*com(s,com(s,D@D))
    return out
def protocol(e0,T,on):
    def ev(t,y): s=y.reshape(3,3); return s[0,1]-1e-9 if t>0.01 else 1.0
    ev.terminal=True
    def rhs(t,y):
        s=y.reshape(3,3); S,N1=s[0,1],s[0,0]-s[1,1]; g=2*e0 if abs(S)<1e-14 else e0*np.hypot(N1,2*S)/S
        L=np.zeros((3,3)); L[0,1]=g; return F(s,L,on).ravel()
    return solve_ivp(rhs,[0,T],np.zeros(9),method='Radau',rtol=1e-10,atol=1e-13,dense_output=True,events=ev)
for e0 in (0.2,0.3,0.4,0.45,0.5,0.6,0.8,1.0):
    p=protocol(e0,60,True); ok=p.t[-1]>=59.99
    msg=f'e0={e0}: reached t={p.t[-1]:.2f} sustained={ok}'
    if ok:
        p0=protocol(e0,60,False); ts=np.linspace(0.3,60,600)
        dS=max(abs(p.sol(t)[1]-p0.sol(t)[1])/abs(p0.sol(t)[1]) for t in ts)
        dS8=max(abs(p.sol(t)[1]-p0.sol(t)[1])/abs(p0.sol(t)[1]) for t in ts[ts<=8])
        msg+=f' max shear-stress change {dS:.4f} (t<=8: {dS8:.4f}); steady {abs(p.sol(60)[1]-p0.sol(60)[1])/p0.sol(60)[1]:.4f}'
    print(msg,flush=True)

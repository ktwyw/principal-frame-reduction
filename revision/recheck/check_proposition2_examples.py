"""Independent check of the two examples after Proposition 2: (a) Giesekus with the diagonal part multiplied by 1 + tr D_perp^2: protocol error 2% at eps_0 tau = 0.4 and 60% at 1; (b) Giesekus plus -0.2 [A,[A,D]] + 0.1 tr D^2 [A,[A,D^2]]: protocol exact (1e-11), shear stress changed by 41% at 0.4 (the run at eps_0 tau = 1 is expected to fail, since that model cannot follow the protocol above 0.43)."""
import numpy as np
from scipy.integrate import solve_ivp
al=0.2
def frame(s):
    chi=0.25*np.pi if abs(s[0,0]-s[1,1])+abs(s[0,1])<1e-300 else 0.5*np.arctan2(2*s[0,1],s[0,0]-s[1,1])
    n1=np.array([np.cos(chi),np.sin(chi),0]); n2=np.array([-np.sin(chi),np.cos(chi),0]); n3=np.array([0,0,1.])
    return [np.outer(n,n) for n in (n1,n2,n3)]
def comm(A,B): return A@B-B@A
def model(kind,k=1.0,kp=0.1):
    def F(s,D,W):
        P=frame(s); base=D@s+s@D+2*D-(s+al*s@s)       # Giesekus (stress form), corotational rate
        if kind=='scaled':
            DA=sum(p@D@p for p in P); Dp=D-DA; diag=sum(p@base@p for p in P)
            return base+k*np.trace(Dp@Dp)*diag
        if kind=='offdiag':
            return base-k*comm(s,comm(s,D))+kp*np.trace(D@D)*comm(s,comm(s,D@D))
        return base
    return F
def protocol(F,e0,T):
    def rhs(t,y):
        s=y.reshape(3,3); N1=s[0,0]-s[1,1]; D_=np.hypot(N1,2*s[0,1])
        g=2*e0 if s[0,1]<=1e-300 else e0*D_/s[0,1]
        L=np.zeros((3,3)); L[0,1]=g; D=(L+L.T)/2; W=(L-L.T)/2
        return (W@s-s@W+F(s,D,W)).ravel()
    return solve_ivp(rhs,[0,T],np.zeros(9),rtol=1e-11,atol=1e-13,method='LSODA',dense_output=True)
def planar(e0,T):
    D=np.diag([e0,-e0,0]); return solve_ivp(lambda t,y:model('base')(y.reshape(3,3),D,0*D).ravel(),[0,T],np.zeros(9),rtol=1e-11,atol=1e-13,method='LSODA',dense_output=True)
def dsig(s):
    s=s.reshape(3,3); return np.hypot(s[0,0]-s[1,1],2*s[0,1])
for e0,T in ((0.4,40),(1.0,20)):
    t=np.linspace(1e-3,T,4000); p=planar(e0,T)
    for kind,args in (('scaled',dict(k=1.0)),('offdiag',dict(k=0.2,kp=0.1)),('base',{})):
        if kind=='offdiag' and e0>0.43: continue      # this model cannot follow the protocol above 0.43
        s=protocol(model(kind,**args),e0,T)
        r=np.array([dsig(s.sol(x))/(p.sol(x)[0]-p.sol(x)[4]) for x in t])
        out=f'{kind:8s} e0={e0}: max|ratio-1|={np.abs(r-1).max():.3g} (max ratio {r.max():.4f})'
        if kind!='base':
            b=protocol(model('base'),e0,T); sh=np.array([s.sol(x)[1]/b.sol(x)[1]-1 for x in t]); out+=f'  shear stress change vs base: max {np.abs(sh).max():.3f}'
        print(out)

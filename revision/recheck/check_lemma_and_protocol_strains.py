"""Independent check: Giesekus (alpha = 0.2) planar state at d_1 tau = 0.8 and the vorticities W'_12 tau = 0.34, 1.13, 3.40 of the realizability lemma; shear strain demanded by the protocol for a Hencky strain of 6 (linear PTT 36.4, Giesekus 42.5 at eps_0 tau = 2; linear PTT 19.1, 25.5, 36.4, 54.6, 93.4 at 0.6, 1, 2, 5, 20; exponential shear 403)."""
import numpy as np
from scipy.optimize import brentq, fsolve
from scipy.integrate import solve_ivp
al=0.2
def gplan(e):  # Giesekus conformation, planar, tau=1
    f=lambda a,d: -2*d*a+(a-1)+al*(a-1)**2
    a1=brentq(lambda a:f(a,e),1,1e6); a2=brentq(lambda a:f(a,-e),1e-9,1)
    return a1,a2
a1,a2=gplan(0.8); print('Giesekus a1,a2',a1,a2,'W/h',(a1+a2)/(a1-a2),[round(h*(a1+a2)/(a1-a2),2) for h in (0.3,1,3)])
# ---- generic tensor models, A conformation, upper convected, tau=1,G=1
def rhs_model(name,eps=0.1):
    if name=='lptt': return lambda A: -(1+eps*(np.trace(A)-3))*(A-np.eye(3))
    if name=='gies': return lambda A: -((A-np.eye(3))+al*(A-np.eye(3))@(A-np.eye(3)))
    if name=='ucm': return lambda A: -(A-np.eye(3))
def protocol(name,e0,Hmax=6.0,steady=False):
    F=rhs_model(name)
    def rhs(t,y):
        A=y[:9].reshape(3,3); s=A-np.eye(3); s12=s[0,1]; N1=s[0,0]-s[1,1]; D=np.hypot(N1,2*s12)
        g=2*e0 if D<1e-14 else e0*D/s12
        L=np.zeros((3,3)); L[0,1]=g
        dA=L@A+A@L.T+F(A); return np.r_[dA.ravel(),g]
    sol=solve_ivp(rhs,[0,Hmax/e0],np.r_[np.eye(3).ravel(),0],rtol=1e-10,atol=1e-12,method='LSODA')
    return sol.y[-1,-1]
for nm in ('lptt','gies'):
    print(nm,'gamma at H=6, e0=2:',protocol(nm,2.0))
print('lptt rates',[round(protocol('lptt',e),1) for e in (0.6,1,2,5,20)],'exp shear',2*np.sinh(6))

"""Independent check of Eq. (25): protocol for a Rouse chain of 600 modes at eps_0 tau_1 = 40 (power-law regime); (1 - ratio)/x^2 -> 8/135 and (gdot/2eps_0 - 1)/x^2 -> 2/9, up to the corrections of a finite spectrum."""
import numpy as np
from scipy.integrate import solve_ivp
def run(Gk,tk,e0,teval):
    K=len(Gk)
    def rhs(t,y):
        a11,a12,a22=y[0:K],y[K:2*K],y[2*K:3*K]
        s12=(Gk*a12).sum(); N1=(Gk*(a11-a22)).sum(); D=np.hypot(N1,2*s12)
        g=2*e0 if s12<=0 else e0*D/s12
        return np.r_[2*g*a12-(a11-1)/tk, g*a22-a12/tk, -(a22-1)/tk, g]
    y0=np.r_[np.ones(K),np.zeros(K),np.ones(K),0]
    s=solve_ivp(rhs,[0,teval[-1]],y0,t_eval=teval,rtol=1e-10,atol=1e-13,method='LSODA')
    a11,a12,a22=s.y[:K],s.y[K:2*K],s.y[2*K:3*K]
    s12=(Gk[:,None]*a12).sum(0); N1=(Gk[:,None]*(a11-a22)).sum(0); D=np.hypot(N1,2*s12)
    t=s.t[:,None]; l1=1/tk-2*e0; l2=1/tk+2*e0
    A1=(1/tk)/l1+(1-(1/tk)/l1)*np.exp(-l1*t); A2=(1/tk)/l2+(1-(1/tk)/l2)*np.exp(-l2*t)
    Dp=(Gk*(A1-A2)).sum(1); g=e0*D/s12
    return D/Dp, g
p=np.arange(1,601); tk=1/p**2; Gk=np.ones(600)
e0=40.
xs=np.array([0.05,0.1,0.15,0.2]); r,g=run(Gk,tk,e0,xs/e0)
print('(1-r)/x^2',(1-r)/xs**2,'pred',8/135)
print('(g/2e0-1)/x^2',(g/(2*e0)-1)/xs**2,'pred',2/9)

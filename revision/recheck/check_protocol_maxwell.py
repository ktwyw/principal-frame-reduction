"""Independent check of Sec. IV A: short-time error of the protocol for Maxwell spectra, Eq. (21) (ratio of observed to predicted error tends to 1 as t -> 0); two-mode values 0.999, 0.979, 0.86 and limit 0.77; Rouse chain (200 modes) 0.984, 0.92-0.93, 0.66-0.70 at Hencky strains 0.5, 1, 2 and steady ratios 0.96, 0.66."""
import numpy as np
from scipy.integrate import solve_ivp
def run(Gk,tk,e0,T,teval):
    K=len(Gk)
    def rhs(t,y):
        a11,a12,a22=y[0:K],y[K:2*K],y[2*K:3*K]
        s12=(Gk*a12).sum(); N1=(Gk*(a11-a22)).sum(); D=np.hypot(N1,2*s12)
        g=2*e0 if s12<=0 else e0*D/s12
        d11=2*g*a12-(a11-1)/tk; d12=g*a22-a12/tk; d22=-(a22-1)/tk
        return np.r_[d11,d12,d22,g]
    y0=np.r_[np.ones(K),np.zeros(K),np.ones(K),0]
    s=solve_ivp(rhs,[0,T],y0,t_eval=teval,rtol=1e-12,atol=1e-14,method='Radau')
    K=len(Gk); a11,a12,a22=s.y[:K],s.y[K:2*K],s.y[2*K:3*K]
    s12=(Gk[:,None]*a12).sum(0); N1=(Gk[:,None]*(a11-a22)).sum(0); D=np.hypot(N1,2*s12)
    # planar: a1=..., exact per mode
    t=s.t[:,None]; lam1=1/tk-2*e0; lam2=1/tk+2*e0
    A1=(1/tk)/lam1+(1-(1/tk)/lam1)*np.exp(-lam1*t); A2=(1/tk)/lam2+(1-(1/tk)/lam2)*np.exp(-lam2*t)
    Dp=(Gk*(A1-A2)).sum(1); return s.t, D/Dp, s.y[-1]
# two-mode short time
Gk=np.array([2.5,0.5/1.8]); tk=np.array([0.2,1.8]); e0=0.2
VarG=(Gk/tk**2).sum()/Gk.sum()-((Gk/tk).sum()/Gk.sum())**2
te=np.array([0.05,0.1,0.2]); t,r,gam=run(Gk,tk,e0,0.2,te)
print('two-mode short time: (1-r)/pred', (1-r)/(e0**2*t**4/120*VarG))
# long-time values for the two-mode fluid at e0*taubar=0.2 (taubar=1)
t,r,_=run(Gk,tk,0.2,60,np.array([1,3,10,60])); print('two-mode ratio at t=1,3,10,60:',r.round(3))
# Rouse 200 modes, equal moduli, tau_p=tau1/p^2
p=np.arange(1,201); tk=1/p**2; Gk=np.ones(200)/200
for e0 in (1.,10.):
    xs=np.array([0.5,1,2]); t,r,_=run(Gk,tk,e0,2/e0,xs/e0); print('Rouse e0 tau1=',e0,'ratios at x=.5,1,2',r.round(3))
for e0 in (0.2,0.4):
    t,r,_=run(Gk,tk,e0,80,np.array([80.])); print('Rouse e0=',e0,'long-time ratio',r.round(3))

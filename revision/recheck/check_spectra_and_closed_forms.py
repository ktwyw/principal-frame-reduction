"""Independent check: the Maxwell pair (5.33, 12.55 eta0), the two-mode steady ratio 0.77, Rouse/Zimm breadths and divergences (7/10, 0.524, 0.76, 1.09), Rouse eta_P1 and composite at eps tau_1 = 0.4 (8.35, 5.53) and the steady protocol ratios 0.96 and 0.66, the Doi-Edwards moments (pi^2/10, 84/85), the discrete Rouse tau_1/taubar (1.51, 1.52), White-Metzner (1.13, 2.23), the PTT plateau factor 0.890 and Eq. (34)."""
import numpy as np
from scipy.special import zeta
from scipy import integrate, optimize
print("--- Maxwell pair at 0.25")
f=lambda t,e:4/(1-4*t*t*e*e)
print(f(1,.25), .5*f(.2,.25)+.5*f(1.8,.25))
print("--- steady ratio two-mode at 0.2 (protocol limit 0.77)")
e=.2; print(f(1,e)/(.5*f(.2,e)+.5*f(1.8,e)))
print("--- Rouse 200 modes / infinite")
for N in [200,20000]:
    p=np.arange(1,N+1); tau=1/p**2; eta=tau/tau.sum()
    tb=(eta*tau).sum()
    for e in [.2,.4]:
        ex=(eta*4/(1-4*tau**2*e**2)).sum(); co=4/(1-4*tb**2*e**2)
        print(N,e,'exact',ex,'comp',co,'ratio',co/ex)
print("Rouse r",zeta(4)**2/zeta(2)/zeta(6),"Zimm r",zeta(3)**2/zeta(1.5)/zeta(4.5),"div R",15/2/np.pi**2,"Z",zeta(1.5)/zeta(3)/2)
print("--- DE")
po=np.arange(1,200001,2.)
S=lambda s:(po**-s).sum()
print("tau/td",S(6)/S(4),np.pi**2/10,"r",S(6)**2/S(4)/S(8),84/85)
print("--- discrete Rouse tau1/taubar")
for N in [20,50]:
    p=np.arange(1,N); tau=1/np.sin(p*np.pi/2/N)**2; print(N,tau[0]/((tau**2).sum()/tau.sum()))
print("--- PIB k=1.9 tau1/<tau>",zeta(1.9)/zeta(3.8))
print("--- WM")
G=1;t0=1;g=5;t=t0/(1+t0*g);eta=G*t;s12=eta*g;N1=2*G*t*t*g*g
Ds=np.sqrt(N1**2+4*s12**2);ee=g*s12/Ds;comp=Ds/ee
tp=t0/(1+t0*2*ee);print(comp, 4*G*tp/(1-4*tp*tp*ee*ee), ee)
print("--- PTT plateau", (.5*.2**(-1/3)+.5*1.8**(-1/3))**2/(.5*.2**(-2/3)+.5*1.8**(-2/3)))
print("--- polyd linear mixing", [84/85*x**-11.56 for x in (1.02,1.05,1.1)])

"""Independent check of the double-reptation entries of Table IV (des Cloizeaux 1988, G = [sum phi_i F_i]^2 with the Doi-Edwards tube survival function): monodisperse 0.964; log-normal M_w/M_n = 1.02, 1.05, 1.1: 0.86, 0.72, 0.54 (linear mixing 0.79, 0.56, 0.33)."""
import numpy as np
P=np.arange(1,401,2.); c=8/np.pi**2/P**2   # tube survival amplitudes, rates p^2/tau
def moments(taus,w):
    # G(t)=[sum_i w_i F_i]^2 ; returns <tau>^2/<tau^2>
    rates=(P[None,:]**2/taus[:,None]).ravel(); amps=(w[:,None]*c[None,:]).ravel()
    L=rates[:,None]+rates[None,:]; A=amps[:,None]*amps[None,:]
    m0=(A/L).sum(); m1=(A/L**2).sum(); m2=(A/L**3).sum()   # int t^n G /n!
    t1=m1/m0; t2=m2/m0; return t1*t1/t2
print('mono DR', moments(np.array([1.]),np.array([1.])))
x,wh=np.polynomial.hermite_e.hermegauss(60)
for r in (1.02,1.05,1.1):
    s=np.sqrt(np.log(r)); lnM=s*x; w=wh/wh.sum()
    taus=np.exp(3.4*lnM)
    # linear mixing for comparison: G=sum w_i F_i
    rates=(P[None,:]**2/taus[:,None]).ravel(); amps=(w[:,None]*c[None,:]).ravel()
    m0=(amps/rates).sum(); m1=(amps/rates**2).sum(); m2=(amps/rates**3).sum()
    lin=(m1/m0)**2/(m2/m0)
    dr=moments(taus,w); print(r,'linear',round(lin,4),'DR',round(dr,4),'Var/mean2 DR',round(1/dr-1,3),'lin',round(1/lin-1,3))

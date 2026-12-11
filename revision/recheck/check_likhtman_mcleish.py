"""Independent check of the CLF entries of Table IV: Likhtman and McLeish (2002), Eqs. (12)-(14), no constraint release, tau_e = 1. Breadth 0.955, 0.979, 0.986 for Z = 10, 30, 100 (insensitive to the number of fast Rouse modes)."""
import numpy as np
C1,C2,C3,C4,C5=1.69,4.17,-1.55,2.0,-1.24
def r(Z,Ne=10):
    tdf=3*Z**3*(1-2*C1/np.sqrt(Z)+C2/Z+C3/Z**1.5); Gf=1-C1/np.sqrt(Z)+C4/Z+C5/Z**1.5
    ps=np.arange(1,np.sqrt(Z/10)+1e-9,2); S=(1/ps**2).sum()

    es=(1/Z**4)*(4*0.306/(1-8*Gf/np.pi**2*S))**4
    tR=Z*Z; a=[(0.8*8*Gf/np.pi**2/p**2,p*p/tdf) for p in ps]+[(0.2/Z,p*p/tR) for p in range(1,Z)]+[(1/Z,2*p*p/tR) for p in range(Z,Z*Ne+1)]
    a=np.array(a); m=[(a[:,0]/a[:,1]**(n+1)).sum()+0.8*0.306/Z*es**(-(n+1.25))/(n+1.25) for n in range(3)]
    b=(m[1]/m[0])**2/(m[2]/m[0]); return round(b,4), round(1/b-1,4), 'eps*tdf',round(es*tdf,2)
for Z in (10,30,100): print(Z, r(Z), r(Z,Ne=4))

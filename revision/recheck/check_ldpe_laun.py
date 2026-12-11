"""Independent check of the LDPE paragraph (Sec. IX B): 12-mode spectrum and Carreau-Yasuda fit of Zatloukal (2016, Tables 6 and 2), modified Laun rule with l = 0.7 and 2.23; <tau> = 6.66 s, breadth 0.13, composite 1.4-1.8e4 (l = 2.23) and 1.1e4 -> 4.6e3 Pa s (l = 0.7) for 1 <= eps_eff <= 20 1/s."""
import numpy as np
lam=np.array([0.00070958,0.00221,0.00687,0.02137,0.06647,0.2068,0.64336,2.00152,6.22686,19.3721,60.2679,187.497])
G=np.array([83406.2,40900.0,14940.9,12444.4,5911.72,2964.37,1233.07,458.126,95.8614,14.7097,4.097244707,0.07147408])
e0=(G*lam).sum(); t1=(G*lam**2).sum()/e0; t2=(G*lam**3).sum()/e0
print('eta0',e0,'<tau>',t1,'1/<tau>',1/t1,'breadth',t1*t1/t2)
g=np.logspace(-3,4,20000); x=np.outer(g,lam); Gp=(G*x*x/(1+x*x)).sum(1); Gpp=(G*x/(1+x*x)).sum(1)
eta=4376.6/(1+(0.2151*g)**0.4919)**((1-0.3464)/0.4919); S=eta*g
for l in (0.7,2.23):
    N1=2*Gp*(1+(Gp/Gpp)**2)**l; D=np.hypot(N1,2*S); e=g*S/D; P=D/e
    k=np.argmax(e); m=(e[:k+1]>=1)&(e[:k+1]<=20)
    print(l,'max eps_eff',e[k].round(2),'at gdot',g[k].round(1),'P1 on [1,20]: min',P[:k+1][m].min().round(0),'max',P[:k+1][m].max().round(0),'at 1:',np.interp(1,e[:k+1],P[:k+1]).round(0),'at 20:',np.interp(20,e[:k+1],P[:k+1]).round(0))

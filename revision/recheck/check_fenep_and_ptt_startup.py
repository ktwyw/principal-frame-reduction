"""Independent check: FENE-P (b = 50) protocol strain 62.1; FENE-P N1 above the Brownian-dynamics N1 by 31% (Wi = 3) to 53% (Wi = 100); linear-PTT start-up of shear (eps = 0.1, gdot tau = 5): terminal eps_eff tau = 0.97 and excess of up to 51% over planar start-up at equal Hencky strain."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
b=50
def fenep_F(A): return -(A/(1-np.trace(A)/b)-np.eye(3))
def protocol(F,e0,H=6.0):
    def rhs(t,y):
        A=y[:9].reshape(3,3); Z=1/(1-np.trace(A)/b); s=Z*A-np.eye(3); s12=s[0,1]; N1=s[0,0]-s[1,1]; D=np.hypot(N1,2*s12)
        g=2*e0 if s12<1e-14 else e0*D/s12
        L=np.zeros((3,3)); L[0,1]=g; return np.r_[(L@A+A@L.T+F(A)).ravel(),g]
    s=solve_ivp(rhs,[0,H/e0],np.r_[np.eye(3).ravel()*(b/(b+3)),0],rtol=1e-10,atol=1e-12,method='LSODA'); return s.y[-1,-1]
print('FENE-P gamma H=6 e0=2:',protocol(fenep_F,2.0))
# FENE-P steady shear N1 vs BD
def steady_shear(Wi):
    L=np.zeros((3,3)); L[0,1]=Wi
    f=lambda y:(L@y.reshape(3,3)+y.reshape(3,3)@L.T+fenep_F(y.reshape(3,3))).ravel()
    s=solve_ivp(lambda t,y:f(y),[0,400],np.eye(3).ravel()*(b/(b+3)),rtol=1e-10,atol=1e-12,method='LSODA')
    A=s.y[:,-1].reshape(3,3); Z=1/(1-np.trace(A)/b); S=Z*A-np.eye(3); return S[0,1]/Wi, S[0,0]-S[1,1]
bd={0.5:0.39,1:1.44,2:4.63,3:8.40,5:16.13,10:33.91,20:63.63,30:88.72,50:131.47,100:217.92}
for Wi,N1bd in bd.items():
    e,N1=steady_shear(Wi); print(Wi,'FENE-P eta',round(e,3),'N1',round(N1,2),'over BD',round(N1/N1bd-1,3))
# LPTT start-up example eps=0.1, gdot tau=5
eps=0.1
F=lambda A: -(1+eps*(np.trace(A)-3))*(A-np.eye(3))
g=5.0; L=np.zeros((3,3)); L[0,1]=g
def rs(t,y):
    A=y[:9].reshape(3,3); s=A-np.eye(3); D=np.hypot(s[0,0]-s[1,1],2*s[0,1]); ee=g/2 if D<1e-14 else g*s[0,1]/D
    return np.r_[(L@A+A@L.T+F(A)).ravel(),ee]
t=np.linspace(0,60,60001); s=solve_ivp(rs,[0,60],np.r_[np.eye(3).ravel(),0],t_eval=t,rtol=1e-11,atol=1e-12,method='LSODA')
A=s.y[:9].T.reshape(-1,3,3)-np.eye(3); D=np.hypot(A[:,0,0]-A[:,1,1],2*A[:,0,1]); H=s.y[9]
ee_term=g*A[-1,0,1]/D[-1]; print('terminal eff rate',ee_term)
L2=np.diag([ee_term,-ee_term,0.])
s2=solve_ivp(lambda t,y:(L2@y.reshape(3,3)+y.reshape(3,3)@L2.T+F(y.reshape(3,3))).ravel(),[0,200],np.eye(3).ravel(),dense_output=True,rtol=1e-11,atol=1e-12,method='LSODA')
tp=H/ee_term; Ap=np.array([s2.sol(x).reshape(3,3) for x in tp]); Dp=Ap[:,0,0]-Ap[:,1,1]
m=Dp>1e-6; print('max excess', (D[m]/Dp[m]-1).max(), 'at H',H[m][np.argmax(D[m]/Dp[m])])

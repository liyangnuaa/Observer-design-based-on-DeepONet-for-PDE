"""Vectorized implementation of the notebook's semi-implicit error dynamics.

The update order and boundary rows are retained. A pre-factored tridiagonal
solve replaces the Python Thomas loops. Float64 is used for sensitivity and
eigenvalue calculations; the original notebook uses float32.
"""
import numpy as np
from scipy.linalg.lapack import get_lapack_funcs


class ErrorDynamics:
    def __init__(self,D,pa,pb,px,dt=.001,intervals=200):
        self.D,self.dt,self.N=D,dt,intervals
        self.x=np.linspace(0,1,intervals+1)
        self.dx=1./intervals
        q=np.linspace(0,1,len(pa))
        self.pa=np.interp(self.x,q,pa)
        self.pb=np.interp(self.x,q,pb)
        self.px=np.asarray(px,dtype=float)
        self.A=np.array([[.5,0],[.2,.7]])
        self.C=np.array([6.5,9.8])
        self.E=4*np.cos(5*np.arccos(self.x))
        self.alpha=2*dt/self.dx**2
        n=intervals+1
        main=np.full(n,1+2*self.alpha)
        upper=np.full(n-1,-self.alpha);upper[0]=-1-2*self.alpha
        lower=np.full(n-1,-self.alpha);lower[-1]=0
        factor, self.solve=get_lapack_funcs(('gttrf','gttrs'),(main,))
        self.lu=factor(lower,main,upper)
        assert self.lu[-1]==0

    def step(self,state):
        n=self.N+1
        matrix=state.ndim==2
        y=state if matrix else state[:,None]
        u,v,X=y[:n],y[n:2*n],y[2*n:]
        v0=v[0]
        Xnew=X+self.dt*(self.A@X-self.px[:,None]*v0)
        vnew=np.empty_like(v)
        vnew[-1]=u[0]+self.C@Xnew
        vnew[:-1]=v[:-1]+self.dt*((v[1:]-v[:-1])/(self.D*self.dx)-self.pb[:-1,None]*v0)
        rhs=np.zeros_like(u)
        rhs[1:-1]=(1+self.E[1:-1,None]*self.dt)*u[1:-1]-self.dt*self.pa[1:-1,None]*vnew[0]
        rhs[0]=(1+2*self.alpha)*.02*self.dx*vnew[0]
        unew,info=self.solve(*self.lu[:-1],rhs)
        assert info==0
        result=np.vstack((unew,vnew,Xnew))
        return result if matrix else result[:,0]

    def initial(self):
        return np.r_[.2*np.sin(np.pi*self.x),(np.pi+1.6)*self.x-np.pi,1.,-.5]

    def trajectory(self,T=30.,sample_dt=.01):
        stride=round(sample_dt/self.dt);steps=round(T/self.dt)
        assert abs(stride*self.dt-sample_dt)<1e-12
        samples=np.empty((2*(self.N+1)+2,steps//stride+1))
        y=self.initial();samples[:,0]=y
        for i in range(steps):
            y=self.step(y)
            if (i+1)%stride==0:samples[:,(i+1)//stride]=y
        assert np.isfinite(samples).all()
        n=self.N+1
        return np.arange(samples.shape[1])*sample_dt,samples[:n],samples[n:2*n],samples[2*n:]

    def numerical_margin(self):
        """Decay margin of the implemented discrete update, not a theorem bound."""
        B=self.step(np.eye(2*(self.N+1)+2))
        ev=np.linalg.eigvals(B)
        i=np.argmax(np.abs(ev));rho=float(abs(ev[i]))
        return {'spectral_radius':rho,'decay_margin_per_time':float(-np.log(rho)/self.dt),
                'dominant_multiplier_real':float(ev[i].real),'dominant_multiplier_imag':float(ev[i].imag)}

"""D=1 inference through trained Branch AND Trunk networks, without PCA."""
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from trunk.model import Operator


class TrunkCascade:
    def __init__(self,directory):
        self.directory=Path(directory);self.x=np.linspace(0,1,201)
        self.mask=np.tri(201,dtype=bool)
        E,T=np.meshgrid(self.x,self.x,indexing='ij')
        self.coords=torch.tensor(np.column_stack((E[self.mask],T[self.mask])),dtype=torch.float64)
        self.coords_1d=torch.tensor(self.x[:,None],dtype=torch.float64)
        indices=np.linspace(0,200,15).round().astype(int);i,j=np.tril_indices(15)
        self.pi,self.pj=indices[i],indices[j]
        self.models={};self.packages={}
        for stage in ['P','delta','Lw']:
            p=torch.load(self.directory/(stage+'.pt'),map_location='cpu',weights_only=False)
            model=Operator(stage,p['input_dim'],rank=p['rank'],hidden=p['hidden']).double().eval()
            model.load_state_dict(p['state'])
            self.models[stage]=model;self.packages[stage]=p
        self.A=np.array([[.5,0],[.2,.7]]);self.C=np.array([6.5,9.8])
        self.expA=np.array([expm(self.A*(s-1)) for s in self.x])

    def inputs(self,stage,values):
        p=self.packages[stage]
        return torch.tensor(((np.asarray(values)-p['input_mean'])/p['input_scale'])[None],dtype=torch.float64)

    @torch.inference_mode()
    def __call__(self,lam):
        lam=np.asarray(lam,dtype=float);assert lam.shape==(201,)
        integral=CubicSpline(self.x,lam).antiderivative()
        base=np.zeros((len(self.coords),6))
        base[:,0]=-.5*(integral(1)-integral(self.coords[:,0].numpy()))
        P=np.zeros((201,201))
        P[self.mask]=self.models['P'](self.inputs('P',lam),self.coords,base=torch.tensor(base,dtype=torch.float64))[0,:,0].numpy()
        delta=self.models['delta'](self.inputs('delta',P[self.pi,self.pj]),self.coords_1d)[0,:,0].numpy()
        jets=self.models['Lw'].forward_jet(self.inputs('Lw',delta),self.coords_1d,p00=torch.tensor([P[0,0]],dtype=torch.float64))[0].numpy()
        Lw=jets[:,0,:];dLw=jets[:,1,:]
        Lv=np.einsum('j,ijk->ik',Lw[0]+self.C,self.expA)
        return {'x':self.x,'P':P,'delta':delta,'Lw':Lw,'Lv':Lv,'Lw_epsilon':dLw}

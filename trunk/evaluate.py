"""Independent evaluation of the genuine trainable-trunk D=1 cascade."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from trunk.inference import TrunkCascade
from numerics.reference import solve_reference,coefficient
from numerics.errors import norm_triangle,norm_1d,residual,validate
from numerics.gains import GainProblem,assemble_gains
from numerics.error_norms import spatial_error_norms
from numerics.dynamics import ErrorDynamics
OUT=ROOT/'output/trunk_D1'


def metrics(ref,pred):
    x=ref['x']
    return {'P':norm_triangle(ref['P']-pred['P'],x),'delta':norm_1d(ref['delta']-pred['delta'],x),
            'Lw':norm_1d(ref['Lw']-pred['Lw'],x),'residual':residual(pred['P'],pred['Lw'],pred['Lv'],.005,.02)}


def main():
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
    training=json.loads((OUT/'training_report.json').read_text())
    model=TrunkCascade(OUT);ref=solve_reference(5,n=200,refinement=8)
    pred=model(coefficient(model.x,5))
    np.savez_compressed(OUT/'reference_D1_final.npz',**{k:v for k,v in ref.items() if isinstance(v,np.ndarray)})
    np.savez_compressed(OUT/'prediction_D1.npz',**pred)
    report={'case':{'D':1,'Gamma':5,'h':.005},'new':metrics(ref,pred),'training':training,
            'evaluation_reference':ref['metadata'],'validation':validate(),'independent_test_cases':{},'closed_loop':{}}
    analytic=np.linalg.norm(.02*pred['Lv'][0]-pred['P'][0,0]*pred['Lw'][0]+pred['Lw_epsilon'][0])
    assert analytic<1e-12
    assert np.max(np.abs(pred['Lw'][-1]))<1e-12
    assert np.max(np.abs(pred['P'][-1]))<1e-12
    report['analytic_boundary_residual']=float(analytic)
    for gamma in training['dataset']['extra_test_gammas']:
        r=solve_reference(gamma,n=200,refinement=4);a=model(coefficient(model.x,gamma))
        report['independent_test_cases'][str(gamma)]=metrics(r,a)
    problem=GainProblem()
    for name,answer in [('reference',ref),('deeponet',pred)]:
        pa,pb=assemble_gains(answer['P'],answer['Lw'],answer['Lv'],problem)
        dynamics=ErrorDynamics(1,pa,pb,problem.px)
        t,u,v,X=dynamics.trajectory(T=20,sample_dt=.01)
        norms=spatial_error_norms(u,v,X,dynamics.x);ratio=np.sqrt(norms['energy']/norms['energy'][0])
        record={'final_norm_ratio':float(ratio[-1]),'peak_norm_ratio':float(ratio.max()),**dynamics.numerical_margin()}
        report['closed_loop'][name]=record
        np.savez_compressed(OUT/f'trajectory_{name}.npz',x=model.x,t=t,u=u,v=v,X=X,**norms)
    for stage in ['P','delta','Lw']:
        checkpoint=torch.load(OUT/(stage+'.pt'),map_location='cpu',weights_only=False)
        assert any(k.startswith('branch.') for k in checkpoint['state'])
        assert any(k.startswith('trunk.') for k in checkpoint['state'])
        assert checkpoint['joint_training_verification']['trunk_parameter_change_norm']>0
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'trunk').glob('*.py')}
    report['checkpoint_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.pt')}
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    offline={'total_seconds':training['offline']['total_seconds'],'used_cached_data':training['offline'].get('used_cached_data',False),
             'scope':training['offline']['scope'],'components':training['offline']}
    (OUT/'offline_timing.json').write_text(json.dumps(offline,indent=2),encoding='utf8')
    print(json.dumps({'errors':report['new'],'closed_loop':report['closed_loop']},indent=2))


if __name__=='__main__':main()

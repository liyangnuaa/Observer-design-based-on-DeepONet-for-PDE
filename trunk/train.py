"""Train genuine Branch/Trunk DeepONets jointly on value/derivative targets.

No polynomial trunk, PCA, or latent-coefficient regression is used. Gamma=5
and the five extra evaluation profiles are excluded from checkpoint selection.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse,copy,json,time,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.interpolate import CubicSpline
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from numerics.reference import solve_reference,coefficient,coefficient_derivative,coefficient_integral_to_one
from trunk.model import Operator


def dump(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf8')


def make_data(out):
    path=out/'supervised_data.npz'
    if path.exists():return dict(np.load(path)),True,0.
    start=time.perf_counter();x=np.linspace(0,1,201);q=x[::4]
    E,T=np.meshgrid(q,q,indexing='ij');mask=E>=T
    coords=np.column_stack((E[mask],T[mask]));i,j=np.nonzero(mask)
    small=np.flatnonzero((i%2==0)&(j%2==0))
    gammas=np.linspace(3,9,98);assert min(abs(gammas-5))>1e-6
    data={k:[] for k in ['lambda','P','P_base','delta','Lw']}
    for k,gamma in enumerate(gammas):
        r=solve_reference(gamma,n=200,refinement=2)
        data['lambda'].append(r['lambda'])
        fields=['P','P_epsilon','P_vartheta','P_epsilon_epsilon','P_epsilon_vartheta','P_vartheta_vartheta']
        data['P'].append(np.stack([r[f][::4,::4][mask] for f in fields],axis=1)[...,None])
        e=coords[:,0];zeros=np.zeros_like(e)
        data['P_base'].append(np.column_stack((-.5*coefficient_integral_to_one(e,gamma),.5*coefficient(e,gamma),zeros,.5*coefficient_derivative(e,gamma),zeros,zeros)))
        data['delta'].append(np.stack([r[f] for f in ['delta','delta_epsilon','delta_epsilon_epsilon']],axis=1)[...,None])
        data['Lw'].append(np.stack([r[f] for f in ['Lw','Lw_epsilon','Lw_epsilon_epsilon']],axis=1))
        if k%10==0:print('Reference labels',k+1,'/98',flush=True)
    result={k:np.asarray(v) for k,v in data.items()}
    result.update(x=x,coords=coords,small=small,gammas=gammas)
    np.savez_compressed(path,**result)
    elapsed=time.perf_counter()-start
    dump(out/'data_generation.json',{'seconds':elapsed,'internal_reference_intervals':400,'training_points_P':len(coords),'training_points_1d':201})
    return result,False,elapsed


def normalized_inputs(inputs):
    train=np.arange(len(inputs))%7!=3
    mean=inputs[train].mean(0);scale=inputs[train].std(0)
    scale=np.maximum(scale,.05*scale.max())
    return mean,scale


def load_stage(out,stage):
    p=torch.load(out/(stage+'.pt'),map_location='cpu',weights_only=False)
    model=Operator(stage,p['input_dim'],rank=p['rank'],hidden=p['hidden']).double()
    model.load_state_dict(p['state']);model.eval()
    return model,p


def fit(out,stage,inputs,target,coords,args,base=None,p00=None,small=None):
    torch.manual_seed(20261203+['P','delta','Lw'].index(stage))
    m,s=normalized_inputs(inputs)
    previous=None
    if args.resume:
        previous=torch.load(out/(stage+'.pt'),map_location='cpu',weights_only=False)
        m,s=previous['input_mean'],previous['input_scale']
    X=torch.as_tensor((inputs-m)/s,dtype=torch.float64)
    Y=torch.as_tensor(target,dtype=torch.float64);Q=torch.as_tensor(coords,dtype=torch.float64)
    base=None if base is None else torch.as_tensor(base,dtype=torch.float64)
    p00=None if p00 is None else torch.as_tensor(p00,dtype=torch.float64)
    train=torch.arange(len(inputs))%7!=3;val=~train
    weights=torch.tensor([1,.1,.1,.01,.01,.01] if stage=='P' else [1,.1,.01])
    value_scale=max(float(torch.sqrt((Y[train,:,0]**2).mean())),1e-6)
    model=Operator(stage,X.shape[1],rank=args.rank,hidden=args.hidden).double()
    if previous is not None:model.load_state_dict(previous['state'])
    initial={k:v.detach().clone() for k,v in model.state_dict().items()}
    start=time.perf_counter();best=float('inf');best_state=None;history=[];gradient_check={}
    def objective(rows,point_ids=None):
        q=Q if point_ids is None else Q[point_ids]
        y=Y[rows] if point_ids is None else Y[rows][:,point_ids]
        b=None if base is None else (base[rows] if point_ids is None else base[rows][:,point_ids])
        pred=model.forward_jet(X[rows],q,base=b,p00=None if p00 is None else p00[rows])
        terms=((pred-y)**2).mean(dim=(0,1,3))/(value_scale**2)
        return (terms*weights).sum(),terms
    def assess(label,step):
        nonlocal best,best_state
        with torch.no_grad():
            loss,terms=objective(val)
        value=float(loss)
        history.append({'phase':label,'step':step,'validation_loss':value,'validation_terms':terms.tolist(),'seconds':time.perf_counter()-start})
        if value<best:
            best=value;best_state=copy.deepcopy(model.state_dict())
        print(stage,label,step,'validation',value,'elapsed',round(time.perf_counter()-start,1),flush=True)
        return value
    if previous is not None:assess('resume',0)
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    ids=None if small is None else torch.as_tensor(small,dtype=torch.long)
    for step in range(args.adam_steps):
        opt.zero_grad();loss,_=objective(train,ids);loss.backward()
        if step==0:
            for prefix in ['branch','trunk']:
                norm=sum(float(p.grad.square().sum()) for name,p in model.named_parameters() if name.startswith(prefix) and p.grad is not None)**.5
                assert norm>0,(stage,prefix)
                gradient_check[prefix+'_initial_gradient_norm']=norm
        opt.step()
        if step in [args.adam_steps//2,args.adam_steps*3//4]:
            for group in opt.param_groups:group['lr']*=.3
        if step%200==0 or step==args.adam_steps-1:assess('Adam',step+1)
    model.load_state_dict(best_state)
    opt=torch.optim.LBFGS(model.parameters(),lr=.8,max_iter=args.lbfgs_max_iter,history_size=60,line_search_fn='strong_wolfe',tolerance_grad=1e-12,tolerance_change=1e-15)
    for block in range(args.lbfgs_blocks):
        def closure():
            opt.zero_grad();loss,_=objective(train);loss.backward();return loss
        opt.step(closure)
        assess('LBFGS',block+1)
    model.load_state_dict(best_state);model.eval()
    for prefix in ['branch','trunk']:
        delta=sum(float((v-initial[name]).square().sum()) for name,v in model.state_dict().items() if name.startswith(prefix))**.5
        assert delta>0,(stage,prefix)
        gradient_check[prefix+'_parameter_change_norm']=delta
    with torch.no_grad():train_loss,terms=objective(train)
    package={'state':model.state_dict(),'stage':stage,'input_dim':X.shape[1],'rank':args.rank,'hidden':args.hidden,
             'input_mean':m,'input_scale':s,'value_scale':value_scale,'weights':weights.numpy(),
             'validation_loss':best,'train_loss':float(train_loss),'seconds':time.perf_counter()-start+(0. if previous is None else previous['seconds']),
             'history':history,'joint_training_verification':gradient_check}
    if previous is not None:
        package['previous_history']=previous['history']
        package['previous_joint_training_verification']=previous['joint_training_verification']
        package['refinement_seconds']=time.perf_counter()-start
    torch.save(package,out/(stage+'.pt'))
    return model,package


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',type=Path,default=ROOT/'output/trunk_D1')
    ap.add_argument('--adam-steps',type=int,default=4000);ap.add_argument('--lbfgs-blocks',type=int,default=60)
    ap.add_argument('--lbfgs-max-iter',type=int,default=25);ap.add_argument('--lr',type=float,default=.002)
    ap.add_argument('--rank',type=int,default=32);ap.add_argument('--hidden',type=int,default=64)
    ap.add_argument('--stages',nargs='+',choices=['P','delta','Lw'],default=['P','delta','Lw'])
    ap.add_argument('--resume',action='store_true',help='Refine saved stages, preserving training-only normalization')
    args=ap.parse_args();out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float64)
    data,cached,generation=make_data(out);x=data['x'];profiles=data['lambda']
    reportpath=out/'training_report.json'
    report=json.loads(reportpath.read_text()) if reportpath.exists() else {'stages':{}}
    data_time=(report.get('offline',{}).get('data_generation_seconds',0.)
               if args.resume and cached else generation)
    original_optimizer=report.get('optimizer')
    report.update(dataset={'sample_count':98,'training_count':84,'validation_count':14,'held_out_gamma':5,
                           'extra_test_gammas':[3.37,4.13,6.27,7.33,8.51],'internal_reference_intervals':400},
                  architecture={'rank':args.rank,'hidden':args.hidden,'branch_input_dims':{'P':201,'delta':120,'Lw':201},
                                'branch_output_dims':{'P':args.rank,'delta':args.rank,'Lw':2*(args.rank+1)},
                                'trunk_input_dims':{'P':2,'delta':1,'Lw':1},'trunk_output_dim':args.rank,'activation':'tanh','dtype':'float64'},
                  optimizer={'adam_steps':args.adam_steps,'adam_initial_lr':args.lr,'lbfgs_blocks':args.lbfgs_blocks,'lbfgs_max_iter':args.lbfgs_max_iter},
                  loss={'term_weights_P':[1,.1,.1,.01,.01,.01],'term_weights_1d':[1,.1,.01],
                        'normalization':'one training-only value RMS per operator','PDE_residual':False,'boundary_penalty':False,
                        'description':'Direct value, first-derivative, second-derivative MSE. Branch and Trunk jointly optimized per stage; frozen upstream predictions supply downstream inputs.'})
    if args.resume and original_optimizer is not None:
        report['optimizer']=original_optimizer
        report['optimizer']['refinement']={'adam_steps':args.adam_steps,'lbfgs_blocks':args.lbfgs_blocks,'lbfgs_max_iter':args.lbfgs_max_iter,'stages':args.stages}
    if 'P' in args.stages:
        model,p=fit(out,'P',profiles,data['P'],data['coords'],args,base=data['P_base'],small=data['small'])
    else:model,p=load_stage(out,'P')
    if 'P' in args.stages:report['stages']['P']={k:v for k,v in p.items() if k in ['seconds','validation_loss','train_loss','history','joint_training_verification']}
    dump(reportpath,report)
    indices=np.linspace(0,200,15).round().astype(int);ci,cj=np.tril_indices(15);pi,pj=indices[ci],indices[cj]
    q=np.column_stack((x[pi],x[pj]));base=[];p00=[]
    for lam in profiles:
        spline=CubicSpline(x,lam);primitive=spline.antiderivative()
        v=np.zeros((len(q),6));v[:,0]=-.5*(primitive(1)-primitive(q[:,0]));base.append(v)
        p00.append(-.5*(primitive(1)-primitive(0)))
    with torch.no_grad():
        PF=model(torch.as_tensor((profiles-p['input_mean'])/p['input_scale']),torch.as_tensor(q),base=torch.as_tensor(np.array(base))).squeeze(-1).numpy()
    if 'delta' in args.stages:model,p=fit(out,'delta',PF,data['delta'],x[:,None],args)
    elif 'Lw' in args.stages:model,p=load_stage(out,'delta')
    else:
        print('Selected stages complete',flush=True);return
    if 'delta' in args.stages:report['stages']['delta']={k:v for k,v in p.items() if k in ['seconds','validation_loss','train_loss','history','joint_training_verification']}
    dump(reportpath,report)
    with torch.no_grad():DP=model(torch.as_tensor((PF-p['input_mean'])/p['input_scale']),torch.as_tensor(x[:,None])).squeeze(-1).numpy()
    if 'Lw' in args.stages:
        model,p=fit(out,'Lw',DP,data['Lw'],x[:,None],args,p00=np.asarray(p00))
        report['stages']['Lw']={k:v for k,v in p.items() if k in ['seconds','validation_loss','train_loss','history','joint_training_verification']}
    report['offline']={'data_generation_seconds':data_time,'stage_training_seconds':sum(s['seconds'] for s in report['stages'].values()),
                       'total_seconds':data_time+sum(s['seconds'] for s in report['stages'].values()),
                       'scope':'Accumulated measured label generation (zero for a fresh training run reusing cached labels) and initial/refinement training with validation; excludes model construction and normalization before training timers, interstage predictions, checkpoint I/O, imports, and independent evaluation.',
                       'used_cached_data':data_time==0.,
                       'labels_cached_this_invocation':cached}
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'trunk').glob('*.py')}
    dump(reportpath,report);print('Joint Branch/Trunk cascade complete',flush=True)


if __name__=='__main__':main()

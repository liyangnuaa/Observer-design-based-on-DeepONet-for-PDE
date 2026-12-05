"""Fresh Table 1 timings, with the unchanged notebook iteration kept explicit.

No direct linear shooting is substituted for the historical Adam baseline.
Run serially, with no concurrent simulation/training workload.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
import sys, json, time, io, contextlib, re, hashlib, platform
from pathlib import Path
import numpy as np
import scipy
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from timing.notebook_iterative_gains import NotebookIterativeGains, extract_definitions
from numerics.gains import GainProblem, assemble_gains
from numerics.reference import solve_reference, coefficient
from trunk.inference import TrunkCascade

OUT=ROOT/'output/trunk_refresh/timing'


def stats(samples):
    a=np.array(samples)
    return dict(mean_s=float(a.mean()),std_s=float(a.std(ddof=1)),
                median_s=float(np.median(a)),samples_s=samples)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.set_default_device('cpu')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    problem=GainProblem()
    if not torch.cuda.is_available():
        raise RuntimeError('The published historical Adam/Euler baseline requires a CUDA-enabled PyTorch installation and NVIDIA GPU.')
    notebook=ROOT/'timing/original_iteration.py'
    historical=NotebookIterativeGains(notebook,problem,OUT)
    cpu=platform.processor() or platform.machine()
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as reg:
            cpu=winreg.QueryValueEx(reg,'ProcessorNameString')[0]
    report={'hardware':dict(cpu=cpu,gpu=torch.cuda.get_device_name(0),os=platform.platform()),
            'versions':dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__),
            'protocol':{'D':1,'Gamma':5,'output_points':201,'cpu_threads':1,
                        'scope':'Input coefficient, P, delta, Lw, Lv and common final pa,pb assembly; no observer time integration.',
                        'excluded':'Imports, fixed grid setup, model loading, training, console and result I/O.',
                        'historical':'Original NumPy 2001-point kernel/Volterra plus CUDA Adam/Euler shooting, lr=.1, weight_decay=1e-8, max_iter=10000, loss_threshold=1e-7; 1 warmup and 3 repeats.',
                        'reference':'CPU float64 characteristic-cell/Volterra reference, 1600 internal intervals, DOP853 and iterative least_squares; 1 warmup and 10 repeats.',
                        'neural':'CPU float64 three trainable Branch/Trunk operators with full uncached coordinate-network evaluation; 5 warmups and 100 repeats.',
                        'note':'Same machine/output grid and gain assembly, different algorithms and hardware paths; timings are not an accuracy-matched algorithm-only speedup.'},
            'notebook_sha256':historical.notebook_sha256,'definitions_sha256':historical.definition_sha256,
            'historical_source':'timing/original_iteration.py','iteration_runs':[],'timings':{}}
    def save(): (OUT/'timing_results.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    samples=[]
    for i in range(4):
        label='warmup' if i==0 else f'repeat_{i}'
        print('Historical notebook iteration:',label,flush=True)
        captured=io.StringIO();torch.cuda.synchronize();start=time.perf_counter()
        with contextlib.redirect_stdout(captured): result=historical()
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        log=captured.getvalue();(OUT/(label+'.log')).write_text(log,encoding='utf8')
        match=re.search(r'Converged at epoch (\d+)',log)
        assert match is not None,'Notebook stopping criterion not reached'
        r1=np.linalg.norm(result['Lw'][-1]);r2=np.linalg.norm(result['Lv'][-1]-result['Lw'][0]-[6.5,9.8])
        record={'run':label,'seconds':elapsed,'updates':int(match[1])+1,
                'post_update_boundary_loss':float((r1*r1+r2*r2)/2)}
        assert record['post_update_boundary_loss']<1e-6
        report['iteration_runs'].append(record)
        if i: samples.append(elapsed)
        print(json.dumps(record),flush=True);save()
    report['timings']['notebook_adam_cuda']=stats(samples)
    np.savez_compressed(OUT/'historical_gains.npz',**result)

    def reference():
        a=solve_reference(5,n=200,refinement=8)
        pa,pb=assemble_gains(a['P'],a['Lw'],a['Lv'],problem)
        return a,pa,pb
    reference();samples=[]
    for _ in range(10):
        start=time.perf_counter();answer=reference();samples.append(time.perf_counter()-start)
    report['timings']['new_reference_cpu']=stats(samples)
    report['reference_shooting']=answer[0]['shooting']
    save();print('Reference mean:',np.mean(samples),flush=True)

    start=time.perf_counter();model=TrunkCascade(ROOT/'output/trunk_D1')
    report['one_time_model_and_basis_setup_s']=time.perf_counter()-start
    def neural():
        a=model(coefficient(problem.x,5))
        pa,pb=assemble_gains(a['P'],a['Lw'],a['Lv'],problem)
        return a,pa,pb
    for _ in range(5):neural()
    samples=[]
    for _ in range(100):
        start=time.perf_counter();neural();samples.append(time.perf_counter()-start)
    report['timings']['new_neural_cpu']=stats(samples)
    report['offline']=json.loads((ROOT/'output/trunk_D1/offline_timing.json').read_text())
    new=report['timings']['new_neural_cpu']['mean_s']
    cost=report['offline']['total_seconds']+report['one_time_model_and_basis_setup_s']
    report['break_even_evaluations']={key:(int(np.ceil(cost/(v['mean_s']-new))) if v['mean_s']>new else None)
        for key,v in report['timings'].items() if key!='new_neural_cpu'}
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__),ROOT/'numerics/reference.py',ROOT/'trunk/inference.py',ROOT/'trunk/model.py',ROOT/'timing/notebook_iterative_gains.py']}
    save();print(json.dumps({k:report[k] for k in ['timings','offline','break_even_evaluations']},indent=2),flush=True)


if __name__=='__main__':
    main()
    report_path=ROOT/'output/trunk_D1/report.json'
    evaluation=json.loads(report_path.read_text(encoding='utf8'))
    evaluation['timing']=json.loads((OUT/'timing_results.json').read_text(encoding='utf8'))
    report_path.write_text(json.dumps(evaluation,indent=2),encoding='utf8')

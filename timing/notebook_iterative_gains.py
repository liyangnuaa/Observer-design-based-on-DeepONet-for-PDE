"""Execute the original notebook's Adam shooting implementation unchanged.

Only selected function/class definitions are imported: no training, plotting,
saved-data overwrites, or other notebook cells execute. The original Goursat
and Volterra routines and process_all_samples are used without substitutions.
"""
import ast
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.optim as optim
from numerics.gains import assemble_gains

NAMES = ('solveIntegralk_vectorized', 'solveIntegraldelta_vectorized',
         'Parameters', 'BatchShootingMethod', 'process_all_samples')


def extract_definitions(path):
    path = Path(path)
    if path.suffix == '.py':
        sources = [path.read_text(encoding='utf-8')]
    else:
        notebook = json.loads(path.read_text(encoding='utf-8'))
        sources = [''.join(c['source']) for c in notebook['cells'] if c.get('cell_type') == 'code']
    selected = {}
    for source in sources:
        for node in ast.parse(source).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in NAMES:
                selected[node.name] = ast.get_source_segment(source, node)
    assert set(selected) == set(NAMES)
    return '\n\n'.join(selected[name] for name in NAMES)+'\n'


class NotebookIterativeGains:
    def __init__(self, notebook, problem, output_dir=None):
        self.problem = problem
        source = extract_definitions(notebook)
        self.definition_sha256 = hashlib.sha256(source.encode('utf-8')).hexdigest()
        self.notebook_sha256 = hashlib.sha256(Path(notebook).read_bytes()).hexdigest()
        self.ns = {'np': np, 'torch': torch, 'optim': optim, 'time': time, 'nx': 200}
        exec(compile(source, str(notebook)+'::selected_definitions', 'exec'), self.ns)
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            (Path(output_dir)/'upstream_solver_definitions.py').write_text(source, encoding='utf-8')

    def __call__(self):
        # Match the simulation cell's float32 coefficient-sampling grids.
        spatial = np.linspace(0, 1, 201, dtype=np.float32)
        fine_spatial = np.linspace(0, 1, 2001, dtype=np.float32)
        lam = self.problem.coefficient(spatial)
        fine_lam = self.problem.coefficient(fine_spatial)
        P = self.ns['solveIntegralk_vectorized'](1., 2000, fine_spatial, fine_lam)
        delta = self.ns['solveIntegraldelta_vectorized'](P, 2., lam)
        L_w, L_v, initial = self.ns['process_all_samples'](
            delta.reshape(1,201), P.reshape(1,201**2), batch_size=1, use_gpu=True)
        Lw, Lv = L_w[0], L_v[0]
        pa,pb = assemble_gains(P,Lw,Lv,self.problem)
        self.last_initial = initial
        return dict(P=P,delta=delta,Lw=Lw,Lv=Lv,pa=pa,pb=pb)

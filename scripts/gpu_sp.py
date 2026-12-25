"""GPU DFT single points in SMD water on a GPU-optimised geometry, to test the working level (PBE0-D3BJ/def2-SVPD) against a larger diffuse basis
and a range-separated hybrid.   gpu_sp.py spval@NAME:CHARGE:MULT sp ...   (geometry = calc/gpu_opt/pbe0-d3bj_def2-svpd/NAME/opt.xyz)
Output: calc/gpu_opt/pbe0-d3bj_def2-svpd/spval@NAME/{result.json, log}; levels finished so far are kept in partial.json"""
import sys, json, time
from common import *
from pyscf import gto
from gpu4pyscf import dft
import cupy
_mgi = cupy.cuda.runtime.memGetInfo
cupy.cuda.runtime.memGetInfo = lambda: (max(_mgi()[0] - int(6.5*2**30), 2**30), _mgi()[1])
lab, q, mult = sys.argv[1].split(':'); q, mult = int(q), int(mult); name = lab.split('@')[1]
base = ROOT/'calc/gpu_opt/pbe0-d3bj_def2-svpd'; wd = base/lab; wd.mkdir(parents=True, exist_ok=True)
if (wd/'result.json').exists(): print('done', lab); sys.exit()
part = json.load(open(wd/'partial.json')) if (wd/'partial.json').exists() else {}
t0 = time.time()
for xc, basis in (('pbe0-d3bj', 'def2-tzvpd'), ('wb97x-d3bj', 'def2-svpd'), ('wb97x-d3bj', 'def2-tzvpd')):
    key = f'{xc}/{basis}'
    if key in part: continue
    mol = gto.M(atom=str(base/name/'opt.xyz'), basis=basis, charge=q, spin=mult-1, verbose=4, output=str(wd/'log'))
    mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
    if xc == 'pbe0-d3bj': mf.xc = 'pbe0'; mf.disp = 'd3bj'
    else: mf.xc = xc
    mf.grids.atom_grid = (75, 302); mf = mf.density_fit().SMD(); mf.with_solvent.solvent = 'water'; mf.conv_tol = 1e-9; mf.max_cycle = 150
    try: e = float(mf.kernel())
    except Exception as ex:
        if 'emory' in repr(ex): print('GPU out of memory (job will be requeued)'); sys.exit(2)
        raise
    r = dict(E=e, converged=bool(mf.converged), nao=int(mol.nao))
    if mult > 1: r['S2'] = float(mf.spin_square()[0])
    part[key] = r; json.dump(part, open(wd/'partial.json', 'w'), indent=1)
res = dict(name=lab, kind='sp', geometry=name, charge=q, mult=mult, solvent='SMD water', status='ok', levels=part, wall_s=round(time.time()-t0))
json.dump(res, open(wd/'result.json', 'w'), indent=1); print(json.dumps(res)[:480])

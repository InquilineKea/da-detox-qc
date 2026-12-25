"""GPU DFT relaxed scan of one distance (same level as gpu_opt.py: SMD water, density fitting), for additions where no saddle point is found.
  gpu_scan.py LABEL:CHARGE:MULT scan xc basis start_xyz     with LABEL = <name>@<atomA>-<atomB>@<d0>-<d1>-<step> (1-based atoms, angstrom)
Output: calc/gpu_opt/<xc>_<basis>/<name>/{scan.json (after every point), scan_<d>.xyz, result.json, log}"""
import sys, json, time
import numpy as np
from common import *
from pyscf import gto
from pyscf.geomopt.geometric_solver import optimize
from gpu4pyscf import dft
import cupy
H2K = 627.5095
_mgi = cupy.cuda.runtime.memGetInfo
cupy.cuda.runtime.memGetInfo = lambda: (max(_mgi()[0] - int(6.5*2**30), 2**30), _mgi()[1])
lab, q, mult = sys.argv[1].split(':'); q, mult = int(q), int(mult)
xc, basis, start = sys.argv[3], sys.argv[4], sys.argv[5]
name, ab, rng = lab.split('@'); a, b = map(int, ab.split('-')); d0, d1, st = map(float, rng.split('-'))
wd = ROOT/'calc/gpu_opt'/f'{xc}_{basis}'/lab; wd.mkdir(parents=True, exist_ok=True)
if (wd/'result.json').exists(): print('done', lab); sys.exit()
pts = json.load(open(wd/'scan.json')) if (wd/'scan.json').exists() else []
t0 = time.time(); geom = start
for d in np.arange(d0, d1 + 1e-6, st if d1 > d0 else -st):
    d = round(float(d), 3)
    if any(p['d'] == d for p in pts): geom = str(wd/f'scan_{d}.xyz'); continue
    mol = gto.M(atom=geom, basis=basis, charge=q, spin=mult-1, verbose=4, output=str(wd/'log'))
    mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
    if xc == 'pbe0-d3bj': mf.xc = 'pbe0'; mf.disp = 'd3bj'
    else: mf.xc = xc
    mf.grids.atom_grid = (75, 302); mf = mf.density_fit().SMD(); mf.with_solvent.solvent = 'water'; mf.conv_tol = 1e-10; mf.max_cycle = 150
    open(wd/'cons.txt', 'w').write(f'$set\ndistance {a} {b} {d}\n')
    try:
        conv = True; m = optimize(mf, maxsteps=60, constraints=str(wd/'cons.txt'), convergence_drms=1e-2, convergence_dmax=2e-2,
                           convergence_grms=6e-4, convergence_gmax=1e-3, prefix=str(wd/'geom'))
    except Exception as e:
        if 'emory' in repr(e): print('GPU out of memory (job will be requeued)'); sys.exit(2)
        pts.append(dict(d=d, status='FAILED', error=repr(e)[:300])); json.dump(pts, open(wd/'scan.json', 'w'), indent=1); break
    mf.reset(m); E = float(mf.kernel())
    X = m.atom_coords(unit='Ang'); dd = float(np.linalg.norm(X[a-1] - X[b-1]))
    m.tofile(str(wd/f'scan_{d}.xyz'), format='xyz'); geom = str(wd/f'scan_{d}.xyz')
    pts.append(dict(d=d, d_actual=round(dd, 4), E=E, converged=bool(conv), status='ok'))
    json.dump(pts, open(wd/'scan.json', 'w'), indent=1)
ok = [p for p in pts if p['status'] == 'ok']; e0 = min(p['E'] for p in ok)
res = dict(name=lab, kind='scan', xc=xc, basis=basis, charge=q, mult=mult, solvent='SMD water', status='ok', atoms=[a, b],
           points=[dict(p, dE_kcal=round((p['E']-e0)*H2K, 2)) if p['status'] == 'ok' else p for p in pts],
           opt_criteria='loose gradient: grms 6e-4, gmax 1e-3', wall_s=round(time.time()-t0))
json.dump(res, open(wd/'result.json', 'w'), indent=1); print(json.dumps(res)[:480])

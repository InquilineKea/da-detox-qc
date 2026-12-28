"""Range-separated-hybrid check of the H-transfer stationary points (R, TS, P complexes of donor + dopamine semiquinone, PBE0-D3BJ/def2-SVPD/SMD geometries).
The catechol benchmark (CROSS_PROJECT.md) showed that the saddle-point SCF can converge to a spin-delocalised solution about 10 kcal/mol above the
lowest one, so every structure is converged from several starting densities (default; the converged densities of the other two structures) and
the lowest solution is reported, with all others kept.   gpu_sp_hat.py Asc|CA
Output: calc/gpu_opt/pbe0-d3bj_def2-svpd/sphat@HAT<sys>/result.json"""
import sys, json, time
import numpy as np, cupy
from common import *
from pyscf import gto
from gpu4pyscf import dft
s = sys.argv[1]; base = ROOT/'calc/gpu_opt/pbe0-d3bj_def2-svpd'; wd = base/f'sphat@HAT{s}'; wd.mkdir(exist_ok=True)
if not (base/f'HAT{s}_TS/result.json').exists(): sys.exit(f'HAT{s}_TS has no converged stationary point: nothing to check')
out = wd/'result.json'; res = json.load(open(out)) if out.exists() else {}
NDA = 22   # atoms 1-22: dopamine semiquinone fragment (the transferring H is counted with the donor)
for xc, basis in (('wb97x-d3bj', 'def2-svpd'), ('pbe0-d3bj', 'def2-svpd'), ('wb97x-d3bj', 'def2-tzvpd')):
    key = f'{xc}/{basis}'
    if key in res: continue
    dms = {}; r = {}
    def run(k, guess):
        mol = gto.M(atom=str(base/f'HAT{s}_{k}/opt.xyz'), basis=basis, charge=0, spin=1, verbose=4, output=str(wd/'log'))
        mf = dft.UKS(mol)
        if xc == 'pbe0-d3bj': mf.xc = 'pbe0'; mf.disp = 'd3bj'
        else: mf.xc = xc
        mf.grids.atom_grid = (75, 302); mf = mf.density_fit().SMD(); mf.with_solvent.solvent = 'water'; mf.conv_tol = 1e-9; mf.max_cycle = 150
        e = float(mf.kernel(None if guess is None else cupy.asarray(dms[guess])))
        dm = cupy.asnumpy(cupy.asarray(mf.make_rdm1())); pop = np.einsum('ij,ji->i', dm[0]-dm[1], mol.intor('int1e_ovlp')); sp = np.zeros(mol.natm)
        for i, l in enumerate(mol.ao_labels(fmt=None)): sp[l[0]] += pop[i]
        d = dict(E=e, converged=bool(mf.converged), S2=float(mf.spin_square()[0]), spin_DA=round(float(sp[:NDA].sum()), 3), spin_donor=round(float(sp[NDA:].sum()), 3), nao=int(mol.nao))
        del mf; cupy.get_default_memory_pool().free_all_blocks(); return d, dm
    for k in ('R', 'P'):
        d, dms[k] = run(k, None); r[k] = dict(by_guess={'default': d}, **d)
    sols = {}
    for g in (None, 'R', 'P'):
        d, dm = run('TS', g); sols[g or 'default'] = d
    ok = {g: d for g, d in sols.items() if d['converged']}; b = min(ok, key=lambda g: ok[g]['E'])
    r['TS'] = dict(by_guess=sols, lowest_from=b, **ok[b])
    r['dE_barrier'] = (r['TS']['E']-r['R']['E'])*627.509474; r['dE_rxn'] = (r['P']['E']-r['R']['E'])*627.509474
    r['dE_barrier_by_guess'] = {g: (d['E']-r['R']['E'])*627.509474 for g, d in sols.items()}
    res[key] = r; json.dump(res, open(out, 'w'), indent=1); print(s, key, round(r['dE_barrier'], 2), round(r['dE_rxn'], 2), r['dE_barrier_by_guess'], flush=True)

"""Working-level calibration against the DLPNO-CCSD(T)/def2-TZVP/CPCM references deposited in github.com/InquilineKea/dopamine-redox-chemistry
(src/record/raw_benchmark): H transfer in the catechol and stacked-phenol complexes, fixed ORCA geometries (reactant complex, saddle), doublets.
CPU PySCF, def2-TZVP, C-PCM water (eps 78.36; cavity not identical to ORCA's). Output results/orca_xcheck_small.json"""
import re, json, sys
import numpy as np
from common import *
from pyscf import gto, dft, lib, scf
hfdm = {}
lib.num_threads(8)
src = ROOT.parent/'dopamine-redox-chemistry/src/record/raw_benchmark'
def read(f):
    t = open(f).read(); b = t.split('CARTESIAN COORDINATES (ANGSTROEM)')[1].split('\n\n')[0].splitlines()[2:]
    e = [float(x) for x in re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', t)]
    return [l.split() for l in b if l.strip()], e[-1]
sets = dict(catechol=(src/'re_dlpno.out', src/'ts_dlpno.out'))
sets['phenol_stacked'] = (src/'phenol_pair/re_dlpno_npno.out', src/'phenol_pair/ts_dlpno_npno.out')
out = ROOT/'results/orca_xcheck_small.json'; res = json.load(open(out)) if out.exists() else {}
for name, (fr, ft) in sets.items():
    for xc in ('pbe0-d3bj', 'wb97x-d3bj', 'wb97m-v'):
        key = f'{name}|{xc}'
        if key in res and 're_dm' in res[key]['ts'].get('E_by_guess', {}): continue
        r = dict(ref_dlpno=(read(ft)[1]-read(fr)[1])*627.509474)
        for lab, f in (('re', fr), ('ts', ft)):
            at, _ = read(f); mol = gto.M(atom=[(a[0], [float(x) for x in a[1:4]]) for a in at], basis='def2-tzvp', charge=0, spin=1, verbose=0)
            mf = dft.UKS(mol)
            if xc == 'pbe0-d3bj': mf.xc = 'pbe0'; mf.disp = 'd3bj'
            else: mf.xc = xc   # 'wb97x-d3bj' is a libxc-defined functional in PySCF (as in sp.py)
            mf.grids.atom_grid = (75, 302); mf = mf.density_fit().PCM(); mf.with_solvent.method = 'C-PCM'; mf.with_solvent.eps = 78.36
            mf.conv_tol = 1e-9; mf.max_cycle = 200; tr = {}; best = None
            for g in ('minao', 'uhf') + (('re_dm',) if lab == 'ts' else ()):   # starting densities: default; converged UHF; for the saddle also the converged reactant-complex density (spin localised on one fragment). The lowest SCF solution is kept
                if g == 'uhf':
                    if (name, lab) not in hfdm: h = scf.UHF(mol).density_fit(); h.verbose = 0; h.max_cycle = 150; h.kernel(); hfdm[name, lab] = h.make_rdm1()
                    e = mf.kernel(hfdm[name, lab])
                elif g == 're_dm': e = mf.kernel(redm)
                else: e = mf.kernel()
                tr[g] = float(e) if mf.converged else None
                if mf.converged and (best is None or e < best[0] - 1e-7): best = (float(e), mf.make_rdm1(), float(mf.spin_square()[0]))
            if lab == 're': redm = best[1]
            dm = best[1]; pop = np.einsum('ij,ji->i', dm[0]-dm[1], mol.intor('int1e_ovlp')); sp = np.zeros(mol.natm)
            for i, l in enumerate(mol.ao_labels(fmt=None)): sp[l[0]] += pop[i]
            r[lab] = dict(E=best[0], converged=True, S2=best[2], natm=mol.natm, E_by_guess=tr,
                          spin={f'{mol.atom_symbol(i)}{i+1}': round(float(x), 2) for i, x in enumerate(sp) if abs(x) > 0.1})
        r['dE'] = (r['ts']['E']-r['re']['E'])*627.509474; res[key] = r; json.dump(res, open(out, 'w'), indent=1); print(key, round(r['dE'], 2), round(r['ref_dlpno'], 2), r['ts']['S2'], flush=True)

"""Explicit-water clusters: place N waters randomly around target atoms of an optimised solute, GFN2-xTB/ALPB optimise 16 trials,
keep the lowest one whose bonding pattern is unchanged, then xTB Hessian. Usage: cluster.py NEWNAME BASE N idx1,idx2 (0-based target atoms)"""
import sys, json, re, shutil, numpy as np
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
from common import *
from species import S
def bonds(path):
    m = Chem.MolFromXYZFile(str(path)); rdDetermineBonds.DetermineConnectivity(m)
    return {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m.GetBonds()}
def trial(a):
    name, base, n, tg, seed = a; rng = np.random.default_rng(seed); meta = json.load(open(ROOT/'structures'/base/'meta.json')) if base else None
    atoms = read_xyz(ROOT/'structures'/base/'xtb.xyz') if base else []; X = [np.array(p) for _, p in atoms]
    w = np.array([[0, 0, 0], [0.9572, 0, 0], [-0.24, 0.9266, 0]])
    for k in range(n):
        for _ in range(2000):
            c = (X[tg[k % len(tg)]] if tg else np.zeros(3)) + rng.normal(size=3)*1.0; v = rng.normal(size=3); v /= np.linalg.norm(v); o = c + v*(2.8 if tg else 1.6*k**0.5)
            Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]; ww = w @ Rm.T + o
            if all(np.linalg.norm(x - y) > 1.9 for x in X for y in ww): break
        atoms += [('O', tuple(ww[0])), ('H', tuple(ww[1])), ('H', tuple(ww[2]))]; X += list(ww)
    d = ROOT/'structures'/name/f'trial{seed:02d}'; d.mkdir(parents=True, exist_ok=True); write_xyz(d/'in.xyz', atoms)
    q, mult = (meta['charge'], meta['mult']) if meta else (0, 1)
    out = run_xtb(d/'in.xyz', d, q, mult, ['--opt', 'tight']); e = re.findall(r'TOTAL ENERGY\s+(-?\d+\.\d+)', out)
    if not e or not (d/'xtbopt.xyz').exists(): return None
    ok = bonds(d/'in.xyz') == bonds(d/'xtbopt.xyz')
    return (float(e[-1]), seed, ok, q, mult, len(atoms))
if __name__ == '__main__':
    name, base, n, tg = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(',') if x != '']
    base = None if base == '-' else base
    with ProcessPoolExecutor(4) as ex: res = sorted(r for r in ex.map(trial, [(name, base, n, tg, s) for s in range(16)]) if r)
    good = [r for r in res if r[2]]; d = ROOT/'structures'/name
    meta = dict(name=name, smiles=S[name][0], note=S[name][2], n_trials=16, n_intact=len(good), trial_energies=[(round(r[0], 6), r[2]) for r in res])
    if not good: meta['status'] = 'FAILED_no_intact_cluster'; json.dump(meta, open(d/'meta.json', 'w'), indent=1); print(meta); sys.exit()
    e, seed, _, q, mult, nat = good[0]; shutil.copy(d/f'trial{seed:02d}'/'xtbopt.xyz', d/'xtb.xyz')
    out = run_xtb(d/'xtb.xyz', d/'hess', q, mult, ['--hess']); g = re.search(r'G\(RRHO\) contrib\.\s+(-?\d+\.\d+)', out)
    fr = [float(x) for l in re.findall(r'eigval :(.*)', out) for x in l.split()]
    meta.update(status='ok', charge=q, mult=mult, natoms=nat, E_xtb=e, G_rrho_xtb=float(g.group(1)), min_freq=min(f for f in fr if abs(f) > 1e-3))
    json.dump(meta, open(d/'meta.json', 'w'), indent=1); print(name, meta['status'], e, 'intact', len(good), 'minfreq', meta['min_freq'])

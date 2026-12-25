"""Benchmark AIMNet2-NSE (charge- and spin-aware neural potential, trained on wB97M-D3/def2-TZVPP) against our own gas-phase
wB97X-D3BJ/def2-TZVPD and PBE0-D3BJ/def2-TZVPD single points, on identical (GFN2-xTB) geometries. Run with .venv-ml/bin/python.
Output: results/aimnet_bench.json (per-species energies, per-reaction gas-phase dE for the three methods, error statistics)."""
import json, sys, pathlib, numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from reactions import R
from aimnet.calculators import AIMNet2Calculator
ROOT = pathlib.Path(__file__).resolve().parent.parent; EV = 27.211386; K = 627.5095
Z = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'S': 16}
calc = AIMNet2Calculator('aimnet2-nse', device='cpu')
sp = {}
names = sorted({s for _, st in R.values() for s in st if s != 'H+'})
for n in names:
    d = ROOT/'calc/sp/xtb'/n; mf = ROOT/'structures'/n/'meta.json'
    if not mf.exists(): continue
    meta = json.load(open(mf)); L = [l.split() for l in open(ROOT/'structures'/n/'xtb.xyz').read().split('\n')[2:] if l.strip()]
    r = dict(charge=meta['charge'], mult=meta['mult'], natoms=len(L))
    for tag, key in (('wb97x-d3bj_def2-tzvpd_gas', 'wb97x'), ('pbe0-d3bj_def2-tzvpd_gas', 'pbe0')):
        if (d/f'{tag}.json').exists():
            j = json.load(open(d/f'{tag}.json'))
            if j.get('converged'): r[key] = j['E']; r[key+'_S2'] = j.get('S2')
    try:
        out = calc({'coord': torch.tensor([[float(x) for x in l[1:4]] for l in L]).unsqueeze(0), 'numbers': torch.tensor([[Z[l[0]] for l in L]]),
                    'charge': torch.tensor([float(meta['charge'])]), 'mult': torch.tensor([float(meta['mult'])])}, forces=True)
        r['aimnet'] = float(out['energy'][0])/EV; r['aimnet_fmax_eV_A'] = float(out['forces'].abs().max())
        if 'spin_charges' in out: r['aimnet_spin'] = [round(float(x), 3) for x in out['spin_charges'][0]]
    except Exception as e: r['aimnet_error'] = repr(e)[:200]
    sp[n] = r
rows = []
for rid, (desc, st) in R.items():
    if 'H+' in st or any(s not in sp for s in st): continue
    row = dict(id=rid, description=desc, radical=any(sp[s]['mult'] > 1 for s in st), ionic=sum(abs(sp[s]['charge']) for s in st) > 0)
    for m in ('wb97x', 'pbe0', 'aimnet'):
        if all(m in sp[s] for s in st): row[m] = round(sum(c*sp[s][m] for s, c in st.items())*K, 2)
    rows.append(row)
def stats(a, b, sel=lambda r: True):
    d = np.array([r[a]-r[b] for r in rows if a in r and b in r and sel(r)])
    return dict(n=len(d), mae=round(float(abs(d).mean()), 2), rmse=round(float((d**2).mean()**.5), 2), max=round(float(abs(d).max()), 2), mean_signed=round(float(d.mean()), 2)) if len(d) else dict(n=0)
res = dict(species=sp, reactions=rows, stats={
    'AIMNet2-NSE vs wB97X-D3BJ/TZVPD (all)': stats('aimnet', 'wb97x'),
    'AIMNet2-NSE vs wB97X-D3BJ/TZVPD (closed-shell reactions)': stats('aimnet', 'wb97x', lambda r: not r['radical']),
    'AIMNet2-NSE vs wB97X-D3BJ/TZVPD (radical reactions)': stats('aimnet', 'wb97x', lambda r: r['radical']),
    'PBE0-D3BJ vs wB97X-D3BJ (all, for scale)': stats('pbe0', 'wb97x'),
    'PBE0-D3BJ vs wB97X-D3BJ (radical reactions)': stats('pbe0', 'wb97x', lambda r: r['radical'])})
(ROOT/'results').mkdir(exist_ok=True); json.dump(res, open(ROOT/'results/aimnet_bench.json', 'w'), indent=1)
for k, v in res['stats'].items(): print(k, v)
for r in sorted((r for r in rows if 'aimnet' in r and 'wb97x' in r), key=lambda r: -abs(r['aimnet']-r['wb97x']))[:10]: print(r['id'], r['wb97x'], r['aimnet'], r['description'][:60])
print('failed:', [(n, r['aimnet_error'][:80]) for n, r in sp.items() if 'aimnet_error' in r])

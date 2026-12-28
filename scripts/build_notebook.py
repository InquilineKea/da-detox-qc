"""Collect everything on disk into notebook/data.json for the HTML lab notebook. Re-run any time."""
import json, glob, os, csv, subprocess, time, re
import numpy as np
from common import *
from species import S
from reactions import R
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
def svg(smi, spin=None, w=230, h=150):
    m = Chem.MolFromSmiles(smi)
    if m is None: return ''
    d = rdMolDraw2D.MolDraw2DSVG(w, h); d.drawOptions().padding = 0.12
    if spin:
        hl = [i for i, v in enumerate(spin) if abs(v) >= 0.03]; rad = {i: 0.15 + 0.9*abs(spin[i]) for i in hl}
        col = {i: ((1, 0.55, 0.2) if spin[i] > 0 else (0.3, 0.6, 1)) for i in hl}
        d.DrawMolecule(m, highlightAtoms=hl, highlightAtomColors=col, highlightAtomRadii=rad, highlightBonds=[])
    else: d.DrawMolecule(m)
    d.FinishDrawing(); s = d.GetDrawingText(); return s[s.find('<svg'):]
species = []; jobs = []; spin = []
for name, (smi, mult, note) in S.items():
    meta = jl(ROOT/'structures'/name/'meta.json') or {}; m = Chem.MolFromSmiles(smi)
    row = dict(name=name, smiles=smi, mult=mult, note=note, charge=meta.get('charge', Chem.GetFormalCharge(m) if m else None), status=meta.get('status', 'not built'),
               natoms=meta.get('natoms'), nconf=meta.get('nconf'), min_freq=meta.get('min_freq'), n_imag=meta.get('n_imag'),
               formula=rdMolDescriptors.CalcMolFormula(m) if m else '', inchikey=Chem.MolToInchiKey(m) if m else '', svg=svg(smi), group=note)
    done = 0
    for f in sorted(glob.glob(str(ROOT/'calc/sp/xtb'/name/'*.json'))):
        r = jl(f)
        if not r: continue
        done += 1
        jobs.append(dict(name=name, xc=r.get('xc'), basis=r.get('basis'), solvent=r.get('solvent'), converged=r.get('converged'), wall=r.get('wall_s') or r.get('wall'), rss=r.get('rss_gb') or r.get('maxrss_gb'),
                         S2=r.get('S2'), nao=r.get('nao'), natm=r.get('natm'), stable=r.get('stable', r.get('stability'))))
        if r.get('spin_pop_lowdin') and r.get('basis') == 'def2-tzvpd':
            pops = r['spin_pop_lowdin']; nh = m.GetNumAtoms(); heavy = [p[1] for p in pops[:nh]]
            ok = [p[0] for p in pops[:nh]] == [a.GetSymbol() for a in m.GetAtoms()]
            top = sorted([(f"{p[0]}{i+1}", p[1]) for i, p in enumerate(pops)], key=lambda x: -abs(x[1]))[:5]
            spin.append(dict(name=name, xc=r['xc'], S2=r.get('S2'), top=top, svg=svg(smi, heavy) if ok else '', order_ok=ok))
    row['n_sp'] = done; species.append(row)
rx = []
p = ROOT/'results/reaction_energies.csv'
if p.exists():
    for r in csv.DictReader(open(p)):
        rx.append({k: (float(v) if k not in ('id', 'description') and v not in ('', None) else v) for k, v in r.items()})
done_ids = {r['id'] for r in rx}
rx_inc = [dict(id=k, description=v[0], missing=[s for s in v[1] if s not in ('H+',) and not glob.glob(str(ROOT/'calc/sp/xtb'/s/'*tzvpd*.json'))]) for k, v in R.items() if k not in done_ids]
ts_xtb = [jl(f) for f in sorted(glob.glob(str(ROOT/'calc/ts_xtb/*/result.json')))]
def _chk(r):
    e = r.get('ends', {}); d = sorted(v['dist'] for v in e.values()) if len(e) == 2 else None
    ok = r.get('ts_n_imag') == 1 and d is not None and d[1]-d[0] > 0.3 and d[0] < 2.1
    return dict(end_short=d and round(d[0], 2), end_long=d and round(d[1], 2), ts_imag1=(r.get('ts_imag') or [None])[0],
                verdict='one imaginary mode, endpoints bonded / separated' if ok else ('%s imaginary modes' % r.get('ts_n_imag') if r.get('ts_n_imag') != 1 else 'endpoints do not connect adduct and complex: not an addition saddle point'))
ts_xtb = [{**{k: v for k, v in r.items() if not isinstance(v, (list, dict))}, **_chk(r)} for r in ts_xtb if r]
gpu = []
for d in sorted(glob.glob(str(ROOT/'calc/gpu_opt/*/*'))):
    for fn in ('result.json', 'result_grid99-590.json', 'failed.json', 'failed_strict.json', 'result_imag.json', 'result_firstpass_imag.json'):
        r = jl(os.path.join(d, fn))
        if r: r['file'] = fn; r['level'] = os.path.basename(os.path.dirname(d)); gpu.append(r)
# quasi-RRHO (Grimme 2012, w0 = 50 cm-1 as in xtb) entropy correction on the DFT frequencies, so DFT and xTB thermal terms use the same low-mode treatment
def _qrrho(d, g):
    c = os.path.join(d, 'qrrho.json')
    if os.path.exists(c) and os.path.getmtime(c) > os.path.getmtime(os.path.join(d, 'hess.npy')): return json.load(open(c))['dG']
    import numpy as np
    from pyscf import gto
    from pyscf.hessian import thermo
    mol = gto.M(atom=os.path.join(d, 'opt.xyz'), basis='sto-3g', charge=g['charge'], spin=g['mult']-1, verbose=0)
    fi = thermo.harmonic_analysis(mol, np.load(os.path.join(d, 'hess.npy')), imaginary_freq=False)
    nu = np.array([x for x in np.atleast_1d(fi['freq_wavenumber']).real if x > 1.0])
    kB, h, cc, T, Rg = 1.380649e-23, 6.62607015e-34, 2.99792458e10, 298.15, 0.0019872
    x = h*cc*nu/(kB*T); Sv = Rg*(x/np.expm1(x) - np.log1p(-np.exp(-x)))
    mu = h/(8*np.pi**2*cc*nu); mup = mu*1e-44/(mu+1e-44); Sr = Rg*(0.5 + np.log(np.sqrt(8*np.pi**3*mup*kB*T/h**2)))
    w = 1/(1+(50.0/nu)**4); dG = float(-T*((1-w)*(Sr-Sv)).sum())   # kcal/mol added to the harmonic G
    json.dump(dict(dG=dG, n_low=int((nu < 100).sum())), open(c, 'w')); return dG
for g in gpu:
    if g['file'] == 'result.json' and g.get('status') == 'ok' and g.get('kind') not in ('scan', 'sp', 'irc') and 'G_tot' in g:
        try: g['dG_qrrho'] = round(_qrrho(str(ROOT/'calc/gpu_opt'/g['level']/g['name']), g), 3); g['G_q'] = g['G_tot'] + g['dG_qrrho']/627.5095
        except Exception as e: g['G_q'] = g['G_tot']; g['qrrho_error'] = repr(e)[:100]
gpu_extra = []; K = 627.5095
thermal = []
for g in gpu:
    m = jl(ROOT/'structures'/g['name']/'meta.json')
    if g['file'] == 'result.json' and g.get('kind') == 'min' and m and m.get('G_rrho_xtb') is not None:
        thermal.append(dict(name=g['name'], natoms=g.get('natoms'), dft=round(g['G_corr']*K, 2), dftq=round(g['G_corr']*K + g.get('dG_qrrho', 0), 2), xtb=round(m['G_rrho_xtb']*K, 2), diff=round((g['G_corr']-m['G_rrho_xtb'])*K + g.get('dG_qrrho', 0), 2), loose=bool(g.get('opt_criteria'))))
names = {'R8': 'DAQ (free amine) cyclisation, N -> C6', 'S5': 'MeS- addition at C5 of DAQ', 'S6': 'MeS- addition at C6 of DAQ', 'S2': 'MeS- addition at C2 of DAQ', 'N6': 'MeNH2 (Lys model) addition at C6 of DAQ', 'D6': 'MeS- addition at C6 of DOPAL quinone'}
for fam in names:
    g = {k: next((x for x in gpu if x['name'] == f'{fam}_{k}' and x['file'] == 'result.json'), None) for k in ('TS', 'rev', 'fwd', 'p', 'm')}
    row = dict(family=fam, description=names[fam], status={k: ('done' if v else next(('failed' for x in gpu if x['name'] == f'{fam}_{k}' and x['file'] == 'failed.json'), 'pending')) for k, v in g.items() if k in ('TS', 'rev', 'fwd')})
    if g['TS']: row.update(ts_n_imag=g['TS']['n_imag'], ts_imag=g['TS']['freqs_low'][0])
    xl = {'R8': 'R8_cyc', 'N6': 'INT6_MeN_add', 'D6': 'DQINT6_MeS_add'}.get(fam, fam.replace('S', 'INT') + '_MeS_add')
    x = next((t for t in ts_xtb if t['label'] == xl), None)
    xr = jl(ROOT/'calc/ts_xtb'/xl/'result.json') or {}
    # reactant = endpoint with the longer forming bond (separated complex / open chain), product = bonded endpoint; same rule for DFT and xTB
    def _d(k):
        import numpy as np
        L = open(ROOT/'calc/gpu_opt'/g[k]['level']/g[k]['name']/'opt.xyz').read().split('\n')[2:]
        X = np.array([l.split()[1:4] for l in L if l.strip()], float); a, b = xr['bond']
        return round(float(np.linalg.norm(X[a-1]-X[b-1])), 3)
    if xr.get('bond'):
        row['dist'] = {k: _d(k) for k in g if g[k]}
        # prefer endpoints obtained by displacing the DFT saddle point along its imaginary mode (DFT-level connectivity) over the xTB path ends
        pair = ('p', 'm') if g['p'] and g['m'] else ('rev', 'fwd'); row['endpoints'] = 'DFT mode displacement' if pair[0] == 'p' else 'xTB path ends'
        ends = sorted((k for k in pair if g[k]), key=lambda k: -row['dist'][k])
        if len(ends) == 2:
            R, Pd = (g[e] for e in ends)
            row.update(d_reac=row['dist'][ends[0]], d_prod=row['dist'][ends[1]], dE_rxn=round((Pd['E']-R['E'])*K, 2), dG_rxn=round((Pd['G_q']-R['G_q'])*K, 2))
            if g['TS']:
                row['d_ts'] = row['dist']['TS']
                row.update(dE_act=round((g['TS']['E']-R['E'])*K, 2), dG_act=round((g['TS']['G_q']-R['G_q'])*K, 2), dG_act_harm=round((g['TS']['G_tot']-R['G_tot'])*K, 2),
                           dG_act_rev=round((g['TS']['G_q']-Pd['G_q'])*K, 2),
                           connected=bool(g['TS']['n_imag'] == 1 and row['d_prod'] < row['d_ts'] < row['d_reac'] and R['n_imag'] == 0 and Pd['n_imag'] == 0))
        e = xr.get('ends', {})
        if len(e) == 2:
            xe = sorted(e.values(), key=lambda v: -v['dist']); GR, GP, GT = (v['E']+v['Grrho'] for v in xe), None, xr['ts_E']+xr['ts_Grrho']
            GR, GP = [v['E']+v['Grrho'] for v in xe]
            row.update(xtb_dG_act=round((GT-GR)*K, 2), xtb_dG_rxn=round((GP-GR)*K, 2), xtb_d_reac=round(xe[0]['dist'], 2), xtb_d_prod=round(xe[1]['dist'], 2))
    if row.get('d_reac') is not None and row['d_reac'] - row['d_prod'] < 0.3:   # both endpoints relaxed to the same state: no reaction energy or barrier can be quoted
        for k in ('dE_rxn', 'dG_rxn', 'dE_act', 'dG_act', 'dG_act_harm', 'dG_act_rev'): row.pop(k, None)
        row['connected'] = False; row['endpoints'] += ' (both relaxed to the same state)'
    gpu_extra.append(row)
# fully-DFT reaction free energies: G(SMD, PBE0-D3BJ/def2-SVPD optimised + analytic Hessian), same standard-state and proton conventions as analyze.py
import analyze as _A
from reactions import R as _R
gmin = {g['name']: g for g in gpu if g['file'] == 'result.json' and g.get('kind') == 'min' and g.get('n_imag') == 0}
xr = {r['id']: r for r in rx}
gpu_rx = []
for k, (desc, st) in _R.items():
    sp_ = [n for n in st if n != 'H+']
    if not all(n in gmin for n in sp_): continue
    nH = st.get('H+', 0); nW = st.get('H2O', 0)
    g0 = sum(c*gmin[n]['G_q'] for n, c in st.items() if n != 'H+')*K + _A.SS*sum(c for n, c in st.items() if n != 'H+') + nW*_A.W + nH*_A.G_H
    e0 = sum(c*gmin[n]['E'] for n, c in st.items() if n != 'H+')*K
    x = xr.get(k, {})
    gpu_rx.append(dict(id=k, description=desc, nH=nH, dE=round(e0, 2), dG0=round(g0, 2), dG74=round(g0 - nH*1.364*7.4, 2),
                       sp_PBE0=x.get('dG0_PBE0'), sp_wB97X=x.get('dG0_wB97X')))
sched = open(ROOT/'logs/sched.log', errors='replace').read()
walls = [float(x) for x in re.findall(r'done rc=\d+ .* wall=(\d+)s', sched)]; bad = re.findall(r'done rc=([1-9]\d*) (.*) wall', sched)
du = subprocess.run(['du', '-sm', str(ROOT)], capture_output=True, text=True).stdout.split()[0]
du_calc = subprocess.run(['du', '-sm', str(ROOT/'calc')], capture_output=True, text=True).stdout.split()[0]
res = dict(sp_jobs=len(jobs), sp_cpu_core_h=round(sum(j['wall'] or 0 for j in jobs)/3600, 2), sp_max_rss=max([j['rss'] or 0 for j in jobs] or [0]), sp_unconverged=[f"{j['name']} {j['xc']} {j['basis']} {j['solvent']}" for j in jobs if not j['converged']],
           sched_nonzero=[' '.join(b) for b in bad], disk_mb=int(du), disk_calc_mb=int(du_calc),
           gpu_h=round(sum((g.get('wall_opt_s', 0)+g.get('wall_hess_s', 0)+g.get('wall_s', 0)) for g in gpu)/3600, 2))
# thiolate additions share one stoichiometry (DAQ + MeS-), so every stationary point can sit on one free-energy scale
_g = {x['name']: x for x in gpu if x['file'] == 'result.json' and x.get('G_q') and x.get('kind') != 'scan'}
_site = {'S5': 'C5', 'S6': 'C6', 'S2': 'C2'}; _role = {'TS': 'saddle search', 'rev': 'from xTB path end', 'fwd': 'from xTB path end', 'p': 'from DFT saddle displacement', 'm': 'from DFT saddle displacement'}
profile = []
_k = [k for k in _g if k.split('_')[0] in _site]
if _k:
    _ref = min(_g[k]['G_q'] for k in _k); _eref = min(_g[k]['E'] for k in _k)
    def _sc(fam, k):
        try:
            L = open(ROOT/'calc/gpu_opt'/_g[k]['level']/k/'opt.xyz').read().split('\n')[2:]; X = np.array([l.split()[1:4] for l in L if l.strip()], float)
            a, b = (jl(ROOT/'calc/ts_xtb'/{'S5': 'INT5_MeS_add', 'S6': 'INT6_MeS_add', 'S2': 'INT2_MeS_add'}[fam]/'result.json') or {})['bond']; return round(float(np.linalg.norm(X[a-1]-X[b-1])), 3)
        except Exception: return None
    for k in sorted(_k, key=lambda k: _g[k]['G_q']):
        fam, r = k.split('_')
        profile.append(dict(name=k, site=_site[fam], origin=_role[r], n_imag=_g[k]['n_imag'], d=_sc(fam, k), dG=round((_g[k]['G_q']-_ref)*K, 2), dE=round((_g[k]['E']-_eref)*K, 2)))
    if 'DAQ_cat' in _g and 'MeS_an' in _g:
        profile.append(dict(name='DAQ + MeS- (separated, 1 M)', site='-', origin='separate optimisations', n_imag=0, d=None, dG=round((_g['DAQ_cat']['G_q']+_g['MeS_an']['G_q']-_ref)*K + 1.89, 2), dE=round((_g['DAQ_cat']['E']+_g['MeS_an']['E']-_eref)*K, 2)))
scans = [x for x in gpu if x.get('kind') == 'scan' and x['file'] == 'result.json']
failed = [dict(name=s['name'], status=s['status'], note=s['note']) for s in species if s['status'] != 'ok']
json.dump(dict(generated=time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), journal=jl(ROOT/'notebook/journal.json'), species=species, jobs=jobs, spin=spin, reactions=rx, incomplete=rx_inc,
               ts_xtb=ts_xtb, gpu=gpu, gpu_barriers=gpu_extra, profile=profile, scans=scans, gpu_rx=gpu_rx, thermal=thermal, resources=res, failed=failed, validation=jl(ROOT/'results/validation.json'), network=jl(ROOT/'results/network.json'), aimnet={k: v for k, v in (jl(ROOT/'results/aimnet_bench.json') or {}).items() if k != 'species'}), open(ROOT/'notebook/data.json', 'w'))
print('species', len(species), 'jobs', len(jobs), 'spin', len(spin), 'rx', len(rx), 'incomplete', len(rx_inc), 'gpu', len(gpu), res)

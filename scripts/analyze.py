"""Reaction free energies. G(aq,1M,298K) = E_gas(DFT/def2-TZVPD) + dGsolv[SMD, PBE0-D3BJ/def2-SVPD] + G_RRHO(GFN2-xTB/ALPB) + 1.89 kcal/mol."""
import json, sys, csv
from common import *
from reactions import R
H2K = 627.5095; RT = 0.0019872*298.15; SS = RT*__import__('math').log(24.465)   # 1 atm -> 1 M = 1.894
G_H = -6.28 + (-265.9) + SS            # aqueous proton, 1 M (Tissandier/Kelly dGsolv = -265.9 kcal/mol)
W = RT*__import__('math').log(55.34)   # liquid water standard state
XC = ['pbe0-d3bj', 'wb97x-d3bj']
def load(n, tag, geom='xtb'):
    p = ROOT/'calc/sp'/geom/n/f'{tag}.json'
    return json.load(open(p)) if p.exists() else None
def parts(n, geom='xtb'):
    m = json.load(open(ROOT/'structures'/n/'meta.json'))
    g = load(n, 'pbe0-d3bj_def2-svpd_gas', geom); s = load(n, 'pbe0-d3bj_def2-svpd_smd', geom)
    d = dict(grrho=m['G_rrho_xtb']*H2K, dgsolv=(s['E']-g['E'])*H2K if g and s else None)
    for x in XC:
        r = load(n, f'{x}_def2-tzvpd_gas', geom); d[x] = r['E']*H2K if r else None
        d[x+'_conv'] = r['converged'] if r else None
    return d
def rxn(st, pH=7.4):
    out = {}; P = {n: parts(n) for n in st if n != 'H+'}
    if any(v['dgsolv'] is None for v in P.values()): return None
    nH = st.get('H+', 0); nW = st.get('H2O', 0)
    out['dGsolv'] = sum(c*P[n]['dgsolv'] for n, c in st.items() if n != 'H+')
    out['dGrrho'] = sum(c*P[n]['grrho'] for n, c in st.items() if n != 'H+')
    dn = sum(c for n, c in st.items()) - nW          # change in solute mole number (water handled by W)
    ss = SS*(sum(c for n, c in st.items() if n != 'H+')) + nW*W - nW*0
    for x in XC:
        if any(P[n][x] is None for n in P): out[x] = None; continue
        dE = sum(c*P[n][x] for n, c in st.items() if n != 'H+'); out[x+'_dEgas'] = dE
        g0 = dE + out['dGsolv'] + out['dGrrho'] + ss + nH*G_H   # pH 0 standard state, 1 M solutes, 55.34 M water
        out[x] = g0; out[x+'_pH7.4'] = g0 - nH*1.364*7.4*(RT/0.5925); out[x+'_pH5'] = g0 - nH*1.364*5.0*(RT/0.5925)
    out['nH'] = nH
    return out
if __name__ == '__main__':
    rows = []
    print(f"{'id':16s} {'dE(PBE0)':>9s} {'dE(wB97X)':>9s} {'ddGsolv':>8s} {'dGrrho':>7s} | {'dG PBE0':>8s} {'dG wB97X':>8s} {'spread':>6s} | {'pH7.4 mean':>10s} {'pH5 mean':>8s}  description")
    for k, (desc, st) in R.items():
        try: o = rxn(st)
        except FileNotFoundError: o = None
        if not o or o.get(XC[0]) is None or o.get(XC[1]) is None: print(f"{k:16s} (incomplete)  {desc}"); continue
        a, b = o[XC[0]], o[XC[1]]; m74 = (o[XC[0]+'_pH7.4']+o[XC[1]+'_pH7.4'])/2; m5 = (o[XC[0]+'_pH5']+o[XC[1]+'_pH5'])/2
        print(f"{k:16s} {o[XC[0]+'_dEgas']:9.1f} {o[XC[1]+'_dEgas']:9.1f} {o['dGsolv']:8.1f} {o['dGrrho']:7.1f} | {a:8.1f} {b:8.1f} {abs(a-b):6.1f} | {m74:10.1f} {m5:8.1f}  {desc}")
        rows.append(dict(id=k, description=desc, dE_gas_PBE0=o[XC[0]+'_dEgas'], dE_gas_wB97X=o[XC[1]+'_dEgas'], ddGsolv=o['dGsolv'], dG_rrho_xtb=o['dGrrho'],
            dG0_PBE0=a, dG0_wB97X=b, xc_spread=abs(a-b), nH=o['nH'], dG_pH7p4_mean=m74, dG_pH5_mean=m5))
    if rows:
        with open(ROOT/'results/reaction_energies.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            for r in rows: w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})

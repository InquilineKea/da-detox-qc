"""pH- and concentration-dependent fate model for dopamine o-quinone (DAQ) and dopamine semiquinone (DASQ).
Channels: thiol trapping (GSH, Cys, NAC), protein adduction (Cys, Lys), ascorbate reduction, cyclisation to aminochrome,
radical interception, O2 reoxidation, adduct reoxidation by DAQ.
Rate constants are ANCHORED TO EXPERIMENT where a measurement exists; our computed free energies enter only where none exists
(radical interception, O2 reoxidation, adduct reoxidation), through k = k_ref * min(1, exp(-dG/RT)), an explicit upper-bound estimate.
Every parameter carries its source in P. Output: results/network.json"""
import json, pathlib, numpy as np
from scipy.integrate import solve_ivp
ROOT = pathlib.Path(__file__).resolve().parent.parent; RT = 0.0019872*298.15
dG = {r['id']: r['dG_pH7p4_mean'] for r in json.load(open(ROOT/'notebook/data.json'))['reactions']}
frac = lambda pH, pKa: 1/(1+10**(pKa-pH))            # deprotonated fraction
P = {  # value, source
 'k_cyc_7.4': (0.15, 'expt: Tse, McCreery, Adams, J. Med. Chem. 1976, 19, 37 (s-1, pH 7.4); reported as 0.147 s-1 / 18.5 kcal-mol-1 by Umek et al. 2018, measured with Mg2+ present. Primary paper not read'),
 'pKa_DAQ_amine': (9.6, 'expt: 9.58 for dopamine o-quinone, Young & Babbitt, J. Org. Chem. 1983, 48, 562 (via Umek et al., Front. Mol. Neurosci. 2018, 11, 467). Kept at 9.6 so published outputs do not shift; our continuum value is 11.0 and known to be biased'),
 'k_Cys_7.4': (6.0e6, 'expt-derived: Jameson et al. 2004 (50 uM Cys reacts 2000x faster than cyclisation => 2000*0.15/50e-6 M-1 s-1)'),
 'k_GSH_7.4': (6.0e6*1400/2100, 'expt-derived: Tse 1976 relative rates Cys 2100 : GSH 1400 (assumes equal nucleophile concentrations)'),
 'k_Lys_7.4': (6.0e6*0.47/2100, 'expt-derived: Tse 1976 relative rate 0.47 (same assumption)'),
 'k_Asc_7.4': (6.0e6*1400/2100/1.2, 'ASSUMED from review statement that GSH addition is "a little faster" than ascorbate reduction (Ito, Sugumaran, Wakamatsu 2020)'),
 'pKa': ({'Cys': 8.3, 'GSH': 8.8, 'NAC': 9.5, 'ProtCys': 8.5, 'Lys': 10.5, 'AscH2': 4.1}, 'expt pKa values (thiol / ammonium / ascorbic acid)'),
 'k_NAC_thiolate': (None, 'ASSUMED equal intrinsic thiolate rate constant as Cys; differs only by thiolate fraction'),
 'k_exchange': (5.3e6, 'expt: cyclodopa + dopaquinone redox exchange, Land et al. 2003 (M-1 s-1), used as k_ref for catechol/quinone exchange'),
 'k_ref_HAT': (1.0e7, 'ASSUMED ceiling for semiquinone + H-donor'),
 'k_ref_O2': (1.0e9, 'ASSUMED diffusion ceiling for semiquinone + O2'),
 'k_SQdisp': (1.0e8, 'ASSUMED typical o-semiquinone disproportionation (M-1 s-1)'),
}
v = lambda k: P[k][0]
def kq(pH):
    """pseudo-second-order (or first-order for cyc) DAQ rate constants at this pH; thiolate / free amine taken as the reactive form"""
    pk = v('pKa'); s = lambda n, ref: frac(pH, pk[n])/frac(7.4, pk[ref])
    kCys_thiolate = v('k_Cys_7.4')/frac(7.4, pk['Cys'])
    return {'cyc': v('k_cyc_7.4')*frac(pH, v('pKa_DAQ_amine'))/frac(7.4, v('pKa_DAQ_amine')),
            'GSH': v('k_GSH_7.4')*s('GSH', 'GSH'), 'Cys': v('k_Cys_7.4')*s('Cys', 'Cys'), 'NAC': kCys_thiolate*frac(pH, pk['NAC']),
            'ProtCys': kCys_thiolate*frac(pH, pk['ProtCys']), 'ProtLys': v('k_Lys_7.4')*s('Lys', 'Lys'),
            'Asc': v('k_Asc_7.4')*frac(pH, pk['AscH2'])/frac(7.4, pk['AscH2'])}
kest = lambda kref, g: kref*min(1.0, float(np.exp(-g/RT)))
def branching(pH, c):
    k = kq(pH); r = {n: k[n]*(c.get(n, 0) if n != 'cyc' else 1) for n in k}; t = sum(r.values())
    return {n: r[n]/t for n in r}, 0.693/t
BASE = dict(GSH=2e-3, Cys=50e-6, NAC=0, Asc=1e-3, ProtCys=100e-6, ProtLys=5e-3, O2=30e-6)   # M; ASSUMED cytosol-like pools
out = {'parameters': {k: {'value': a, 'source': b} for k, (a, b) in P.items()}, 'base_concentrations_M': BASE, 'dG_used': {}}
# 1. DAQ branching vs pH and GSH
out['branching'] = []
for pH in (5.6, 6.5, 7.4, 8.0):
    for gsh in (0, 1e-5, 1e-4, 1e-3, 2e-3, 5e-3):
        c = dict(BASE, GSH=gsh); b, t12 = branching(pH, c)
        out['branching'].append(dict(pH=pH, GSH_M=gsh, t_half_s=t12, **{n: round(x, 6) for n, x in b.items()}))
# 2. protectant dose needed to hold protein adduction (Cys+Lys) below 1 % of DAQ flux, no GSH/Cys/ascorbate present
out['dose_for_1pct_protein'] = {}
for pH in (5.6, 7.4):
    k = kq(pH); prot = k['ProtCys']*BASE['ProtCys']+k['ProtLys']*BASE['ProtLys']
    out['dose_for_1pct_protein'][str(pH)] = {n: (99*prot - k['cyc'])/k[n] for n in ('GSH', 'Cys', 'NAC', 'Asc')}
# 3. semiquinone fates (computed dG -> upper-bound k)
don = {'Asc': ('R3_HAT2', 1e-3), 'caffeate': ('R4_CA', 1e-5), 'chlorogenate': ('R4_CGA', 1e-5), 'urate': ('R4_Urate', 3e-4), 'resveratrol': ('R4_RSV', 1e-6),
       'GSH': ('R4_GSH', 2e-3), 'Cys': ('R4_Cys', 50e-6), 'NAC': ('R4_NAC', 1e-3), 'melatonin': ('R4_MLT', 1e-6), 'ergothioneine': ('R4_EGT', 1e-4)}
sq = {}
for n, (rid, conc) in don.items():
    if rid in dG: sq[n] = dict(reaction=rid, dG=dG[rid], k_est=kest(v('k_ref_HAT'), dG[rid]), conc_M=conc, rate_s=kest(v('k_ref_HAT'), dG[rid])*conc)
sq['O2 (-> DAQ + HO2.)'] = dict(reaction='O_DASQ', dG=dG['O_DASQ'], k_est=kest(v('k_ref_O2'), dG['O_DASQ']), conc_M=BASE['O2'], rate_s=kest(v('k_ref_O2'), dG['O_DASQ'])*BASE['O2'])
out['semiquinone_fates'] = sq
# 4. reoxidation of products by DAQ: equilibrium constant and estimated k
out['reoxidation'] = {rid: dict(dG=dG[rid], K=float(np.exp(-dG[rid]/RT)), k_est=kest(v('k_exchange'), dG[rid]))
                      for rid in ('C_5SMeQ', 'C_5SNACQ', 'C_5SGSHQ', 'C_6NMeQ', 'C_AC4SMeQ', 'C_CAQ', 'C_CGAQ', 'C_DOPALQ', 'C_IQ', 'R8_ox') if rid in dG}
# 5. time course: constant DAQ production flux, depleting pools; tracks GSH consumption, protein adducts, aminochrome, ascorbate use, adduct reoxidation
def run(pH, flux, c0, t_end=600.0):
    k = kq(pH); names = ['GSH', 'Cys', 'NAC', 'ProtCys', 'ProtLys', 'Asc']
    kre_S = out['reoxidation'].get('C_5SMeQ', {}).get('k_est', 0.0); kre_N = out['reoxidation'].get('C_6NMeQ', {}).get('k_est', 0.0)
    # y: DAQ, 6 pools, 6 products (adducts / DA regenerated by Asc), aminochrome, thiol-adduct quinone, amine-adduct quinone
    def f(t, y):
        q = y[0]; pool = y[1:7]; r = np.array([k[n]*pool[i]*q for i, n in enumerate(names)]); rc = k['cyc']*q
        sadd = float(np.clip(y[7:11], 0, None).sum()); nadd = y[11]
        rs = kre_S*sadd*q; rn = kre_N*nadd*q                                   # adduct + DAQ -> adduct quinone + DA (second oxidation)
        d = np.zeros_like(y); d[0] = flux - r.sum() - rc - rs - rn; d[1:7] = -r; d[7:13] = r; d[7:11] -= rs*np.clip(y[7:11], 0, None)/max(sadd, 1e-30); d[11] -= rn; d[13] = rc; d[14] = rs; d[15] = rn
        return d
    y0 = np.zeros(16); y0[1:7] = [c0[n] for n in names]
    s = solve_ivp(f, (0, t_end), y0, method='LSODA', rtol=1e-8, atol=1e-14, t_eval=np.linspace(0, t_end, 61))
    lab = ['DAQ'] + names + ['GS-adduct', 'Cys-adduct', 'NAC-adduct', 'protein-Cys adduct', 'protein-Lys adduct', 'DA regenerated by ascorbate', 'aminochrome', 'thiol-adduct quinone', 'amine-adduct quinone']
    return dict(pH=pH, flux_M_s=flux, t=s.t.tolist(), **{l: s.y[i].tolist() for i, l in enumerate(lab)})
out['timecourses'] = [run(7.4, 1e-6, BASE), run(7.4, 1e-5, BASE), run(7.4, 1e-5, dict(BASE, GSH=1e-4, Asc=1e-4)), run(5.6, 1e-5, BASE), run(7.4, 1e-5, dict(BASE, GSH=1e-4, Asc=1e-4, NAC=1e-3))]
for n, c in zip(('base 1 uM/s', 'base 10 uM/s', 'depleted GSH+Asc 0.1 mM', 'pH 5.6', 'depleted + 1 mM NAC'), out['timecourses']): c['label'] = n
json.dump(out, open(ROOT/'results/network.json', 'w'), indent=1)
print('branching (fraction of DAQ flux):')
for b in out['branching']:
    if b['GSH_M'] in (0, 1e-4, 2e-3): print(' pH %.1f GSH %.0e  t1/2 %.2e s ' % (b['pH'], b['GSH_M'], b['t_half_s']), {n: '%.2e' % b[n] for n in ('GSH', 'Cys', 'Asc', 'ProtCys', 'ProtLys', 'cyc')})
print('dose for <1% protein adduction (M):', {p: {n: '%.1e' % x for n, x in d.items()} for p, d in out['dose_for_1pct_protein'].items()})
print('semiquinone:'); [print('  %-22s dG %6.2f  k<= %.2e  rate %.2e s-1' % (n, d['dG'], d['k_est'], d['rate_s'])) for n, d in sq.items()]
print('reoxidation:'); [print('  %-10s dG %6.2f K %.2e k<= %.2e' % (n, d['dG'], d['K'], d['k_est'])) for n, d in out['reoxidation'].items()]
for c in out['timecourses']:
    print(c['label'], 'after 600 s (uM):', {l: round(c[l][-1]*1e6, 3) for l in ('GSH', 'Asc', 'GS-adduct', 'DA regenerated by ascorbate', 'protein-Cys adduct', 'protein-Lys adduct', 'aminochrome', 'thiol-adduct quinone', 'amine-adduct quinone')})

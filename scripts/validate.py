"""Cross-level validation of the DFT barriers on identical PBE0-D3BJ/def2-SVPD/SMD geometries, and comparison with experiment.
G(level) = E(level, SMD) + G_corr(PBE0-D3BJ/def2-SVPD quasi-RRHO). Barriers are given (a) from the encounter complex / reactive conformer and
(b) for thiolate addition from separated DAQ + MeS- at 1 M (1 atm -> 1 M: +1.89 kcal/mol per species), then (c) with the thiol deprotonation
free energy at pH 7.4 taken from the EXPERIMENTAL pKa (continuum pKa is off by ~7 kcal/mol). Output: results/validation.json"""
import json, pathlib, math
ROOT = pathlib.Path(__file__).resolve().parent.parent; D = ROOT/'calc/gpu_opt/pbe0-d3bj_def2-svpd'; K = 627.5095; RT = 0.0019872*298.15; SS = RT*math.log(24.465)
LV = ['pbe0-d3bj/def2-svpd', 'pbe0-d3bj/def2-tzvpd', 'wb97x-d3bj/def2-svpd', 'wb97x-d3bj/def2-tzvpd']
def sp(n):
    r = json.load(open(D/n/'result.json')); f = D/f'spval@{n}'/'result.json'
    if not f.exists(): return None
    lv = json.load(open(f))['levels']; e = {LV[0]: r['E']}; e.update({k: v['E'] for k, v in lv.items() if v.get('converged')})
    return dict(E=e, Gc=r['G_corr'], n_imag=r['n_imag'])
eyr = lambda k: RT*math.log(1.380649e-23*298.15/6.62607e-34/k)     # dG‡ from a first-order rate constant
out = {'levels': LV, 'barriers': [], 'notes': []}
for lab, ts, rc, pc, sep in (('DAQ cyclisation (free amine)', 'R8_TS', 'R8_p', 'R8_m', None), ('MeS- addition at C5', 'S5_TS', 'S5_fwd', 'S5_rev', ('DAQ_cat', 'MeS_an')),
                             ('MeS- addition at C2', 'S2_TS', 'S2_m', 'S2_p', ('DAQ_cat', 'MeS_an'))):
    t, r, p = sp(ts), sp(rc), sp(pc)
    if not (t and r and p): out['notes'].append(f'{lab}: validation single points incomplete'); continue
    if t['E'][LV[0]] < r['E'][LV[0]]: pass
    s = [sp(x) for x in sep] if sep else None
    row = dict(reaction=lab, ts=ts, reactant=rc, product=pc, n_imag_ts=t['n_imag'], levels={})
    for l in LV:
        if not all(l in x['E'] for x in (t, r, p)): continue
        g = lambda x: x['E'][l] + x['Gc']
        d = dict(dE_act=(t['E'][l]-r['E'][l])*K, dG_act_complex=(g(t)-g(r))*K, dG_rxn_complex=(g(p)-g(r))*K)
        if s and all(x and l in x['E'] for x in s):
            gs = sum(g(x) for x in s)*K + 2*SS          # two species at 1 M
            d['dG_complexation_1M'] = g(r)*K + SS - gs; d['dG_act_separated_1M'] = g(t)*K + SS - gs
        row['levels'][l] = {k: round(v, 2) for k, v in d.items()}
    out['barriers'].append(row)
# experiment
pKa_amine = 9.6; dep = RT*math.log(1+10**(pKa_amine-7.4))
out['experiment'] = {
 'cyclisation': dict(k_s=0.15, pH=7.4, dG_act_apparent=round(eyr(0.15), 2), amine_deprotonation_at_pH7p4=round(dep, 2), pKa_amine_assumed=pKa_amine,
                     dG_act_intrinsic_free_amine=round(eyr(0.15)-dep, 2), source='Tse, McCreery, Adams, J. Med. Chem. 1976, 19, 37 (via Zucca et al. 2017 review; same measurement quoted as 0.147 s-1, t-half 4.7 s, 18.5 kcal-mol-1 at pH 7.4 by Umek et al., Front. Mol. Neurosci. 2018, 11, 467, which notes Mg2+ was present)',
                     pH_trend='base-catalysed: dopaquinone 0.20 s-1 at pH 5.6 vs 7.6 s-1 at pH 7.6 (Thompson et al. 1985, dopaquinone not dopamine quinone)'),
 'cysteine': dict(K_complex=1.09e-3, k_decomp_s=1830, dG_act_from_complex=round(eyr(1830), 2), k2_app_M_s=6.0e6, source='Jameson et al., Org. Biomol. Chem. 2004, 2, 777; reversible complex then first-order decay to 5-S-Cys-DA'),
 'relative_rates_pH7p4': dict(Cys=2100, GSH=1400, Lys=0.47, cyclisation=1, source='Tse 1976 as quoted by Ito, Sugumaran, Wakamatsu, Int. J. Mol. Sci. 2020, 21, 6080'),
 'regiochemistry': dict(Cys_DA={'5-S': 83, '2-S': 16, '6-S': 1}, GSH_dopa={'5-S': 76, '2-S': 12, '6-S': 5}, Cys_dopa={'5-S': 74, '2-S': 14, '6-S': 1},
                        source='Ito et al. reviews; cysteinyl-DA isomer ratio 83:16:1'),
 'adduct_oxidisability': 'expt: 5-S-cysteinyl-DA is MORE easily oxidised than dopamine (Shen & Dryhurst, Bioorg. Chem. 1995)'}
rx = {r['id']: r for r in json.load(open(ROOT/'notebook/data.json'))['reactions']}
g = lambda i: rx[i]['dG_pH7p4_mean'] if i in rx else None
# computed regiochemistry indicators, relative to C5
prof = {p['name']: p for p in json.load(open(ROOT/'notebook/data.json')).get('profile', {}).get('rows', [])} if isinstance(json.load(open(ROOT/'notebook/data.json')).get('profile'), dict) else {}
out['regiochemistry_computed'] = {
 'thiolate_adduct_dG (composite, kcal/mol)': {'C5': g('R1_INT5'), 'C2': g('R1_INT2'), 'C6': g('R1_INT6')},
 'final_thioether_dG (MeSH)': {'C5': g('R1m_5S'), 'C2': g('R1m_2S'), 'C6': g('R1m_6S')},
 'thiyl_radical_adduct_dG': {'C5': g('V_RAD5'), 'C2': g('V_RAD2'), 'C6': g('V_RAD6')},
 'amine_vs_thiolate_adduct_dG': {'MeS- C5': g('R1_INT5'), 'MeNH2 C6': g('R1_INT6N'), 'MeNH2 C5': g('R1_INT5N')},
 'adduct_reoxidation_by_DAQ_dG': {'5-S-Me': g('C_5SMeQ'), '5-S-NAC': g('C_5SNACQ'), '6-NHMe': g('C_6NMeQ')}}
json.dump(out, open(ROOT/'results/validation.json', 'w'), indent=1)
for r in out['barriers']:
    print(r['reaction'], 'n_imag', r['n_imag_ts'])
    for l, d in r['levels'].items(): print('   %-22s' % l, d)
print(out['notes']); print(json.dumps(out['experiment']['cyclisation'])); print(out['experiment']['cysteine']); print(json.dumps(out['regiochemistry_computed'], indent=0))

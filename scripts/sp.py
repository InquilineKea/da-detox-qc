"""DFT single point. Usage: sp.py NAME XC BASIS SOLV(gas|smd) [geom=xtb] [stab]
Writes calc/sp/<geom>/<NAME>/<XC>_<BASIS>_<SOLV>.json (+ .chk, .log). Skips if json exists."""
import sys, os, json, time, resource
import numpy as np
from pyscf import gto, dft, lib
from common import *
def run(name, xc, basis, solvent='gas', geom='xtb', stab=''):
    meta = json.load(open(ROOT/'structures'/name/'meta.json'))
    xyz = ROOT/'structures'/name/f'{geom}.xyz'
    out = ROOT/'calc/sp'/geom/name; out.mkdir(parents=True, exist_ok=True)
    tag = f"{xc}_{basis}_{solvent}" + ('_stab' if stab else ''); jf = out/f'{tag}.json'
    if jf.exists(): return json.load(open(jf))
    t0 = time.time(); q, mult = meta['charge'], meta['mult']
    mol = gto.M(atom=read_xyz(xyz), basis=basis, charge=q, spin=mult-1, verbose=4, output=str(out/f'{tag}.log'), max_memory=3000)
    mf = (dft.RKS(mol) if mult == 1 else dft.UKS(mol)); mf.xc = 'pbe0' if xc.startswith('pbe0') else xc
    if xc == 'pbe0-d3bj': mf.disp = 'd3bj'
    mf.grids.level = 3; mf = mf.density_fit()
    if solvent == 'smd': mf = mf.SMD(); mf.with_solvent.solvent = 'water'; mf.with_solvent.lebedev_order = 17
    mf.chkfile = str(out/f'{tag}.chk'); mf.max_cycle = 120; mf.conv_tol = 1e-8
    r = dict(name=name, xc=xc, basis=basis, geom=geom, solvent=solvent, nao=int(mol.nao), natm=mol.natm)
    e = mf.kernel(); r['converged'] = bool(mf.converged)
    if not mf.converged:
        r['first_pass_failed'] = True
        mf.level_shift = 0.3; mf.damp = 0.3; mf.max_cycle = 300; e = mf.kernel(mf.make_rdm1()); r['converged'] = bool(mf.converged)
    if stab:
        try:
            st = mf.stability(return_status=True); r['stable'] = bool(st[2])
            if not st[2]:
                e2 = mf.kernel(mf.make_rdm1(st[0], mf.mo_occ)); r['restab_dE'] = float(e2 - e); e = e2
                r['stable_after'] = bool(mf.stability(return_status=True)[2])
        except Exception as ex: r['stable'] = 'err:' + repr(ex)[:100]
    r['E'] = float(e)
    if solvent == 'smd':
        try: r['E_cds'] = float(mf.with_solvent.e_cds if hasattr(mf.with_solvent,'e_cds') else np.nan)
        except Exception: pass
    if mult > 1:
        s2, _ = mf.spin_square(); r['S2'] = float(s2); r['S2_ideal'] = (mult-1)/2*((mult-1)/2+1)
        dm = mf.make_rdm1(); S = mf.get_ovlp(); w, v = np.linalg.eigh(S); Sh = (v*np.sqrt(w)) @ v.T
        sp = np.einsum('ij,ji->i', Sh @ (dm[0]-dm[1]), Sh); lab = mol.ao_labels(fmt=None)
        r['spin_pop_lowdin'] = [(mol.atom_symbol(a), round(float(sum(sp[i] for i, l in enumerate(lab) if l[0] == a)), 3)) for a in range(mol.natm)]
    else:
        r['homo'] = float(mf.mo_energy[mf.mo_occ > 0].max()); r['lumo'] = float(mf.mo_energy[mf.mo_occ == 0].min())
    r['wall_s'] = round(time.time()-t0, 1); r['threads'] = lib.num_threads(); r['maxrss_GB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6, 2)
    json.dump(r, open(jf, 'w'), indent=1); return r
if __name__ == '__main__':
    r = run(*sys.argv[1:])
    print({k: r.get(k) for k in ('name','xc','basis','solvent','nao','E','converged','stable','S2','wall_s','maxrss_GB')}, flush=True)

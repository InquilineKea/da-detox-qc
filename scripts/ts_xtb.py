"""GFN2-xTB/ALPB TS search: relaxed scan (guess only) -> Sella saddle optimisation -> xtb Hessian (1 imaginary mode?) -> IRC both ways -> endpoint optimisation.
Usage: ts_xtb.py LABEL XYZ CHARGE MULT i j d_start d_end nsteps   (i,j 1-based atoms defining the forming bond)"""
import sys, os, re, json, subprocess, time, shutil
import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree, Bohr
from common import *
class XTBCLI(Calculator):
    implemented_properties = ['energy', 'forces']
    def __init__(self, charge, mult, wd, **kw): super().__init__(**kw); self.q, self.m, self.wd = charge, mult, str(wd); os.makedirs(self.wd, exist_ok=True)
    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        write(os.path.join(self.wd, 'g.xyz'), atoms)
        for f in ('gradient', 'energy', 'xtbrestart'):
            if f != 'xtbrestart' and os.path.exists(os.path.join(self.wd, f)): os.remove(os.path.join(self.wd, f))
        run_xtb(os.path.join(self.wd, 'g.xyz'), self.wd, self.q, self.m, ['--grad', '--acc', '0.2'])
        L = open(os.path.join(self.wd, 'gradient')).read().splitlines(); n = len(atoms)
        e = float(L[1].split()[6]); g = np.array([[float(x.replace('D', 'E')) for x in l.split()] for l in L[2+n:2+2*n]])
        self.results = dict(energy=e*Hartree, forces=-g*Hartree/Bohr)
def hess(xyz, wd, q, m):
    out = run_xtb(xyz, wd, q, m, ['--hess'])
    fr = [float(x) for l in re.findall(r'eigval :(.*)', out) for x in l.split()]; fr = fr[:len(fr)//2] if len(fr) % 2 == 0 and fr[:len(fr)//2] == fr[len(fr)//2:] else fr
    g = re.search(r'G\(RRHO\) contrib\.\s+(-?\d+\.\d+)', out); e = re.findall(r'total energy\s+(-?\d+\.\d+)', out)
    return fr, float(g.group(1)) if g else None, float(e[-1]) if e else None
if __name__ == '__main__':
    label, xyz, q, m, i, j, d0, d1, ns = sys.argv[1:10]; q, m, i, j, ns = int(q), int(m), int(i), int(j), int(ns); d0, d1 = float(d0), float(d1)
    wd = ROOT/'calc/ts_xtb'/label; wd.mkdir(parents=True, exist_ok=True); res = dict(label=label, charge=q, mult=m, bond=(i, j)); t0 = time.time()
    # 1. relaxed scan
    open(wd/'scan.inp', 'w').write(f"$constrain\n force constant=1.0\n distance: {i}, {j}, {d0}\n$scan\n 1: {d0}, {d1}, {ns}\n$end\n")
    run_xtb(xyz, wd/'scan', q, m, ['--opt', '--input', str(wd/'scan.inp')])
    fr = read(str(wd/'scan/xtbscan.log'), index=':', format='xyz'); txt = open(wd/'scan/xtbscan.log').read()
    es = [float(x) for x in re.findall(r'energy:\s+(-?\d+\.\d+)', txt)]; ds = [a.get_distance(i-1, j-1) for a in fr]
    res['scan'] = [(round(d, 3), round((e-es[0])*627.51, 2)) for d, e in zip(ds, es)]
    inner = [k for k in range(1, len(es)-1) if es[k] > es[k-1] and es[k] > es[k+1]]
    if not inner:
        res['status'] = 'no_interior_maximum_on_scan (monotonic profile: no barrier located at this level)'; json.dump(res, open(wd/'result.json', 'w'), indent=1); print(res); sys.exit()
    k = inner[-1]; guess = fr[k]; res['scan_max'] = res['scan'][k]
    # 2. Sella saddle search
    from sella import Sella, IRC
    guess.calc = XTBCLI(q, m, wd/'sella'); opt = Sella(guess, order=1, internal=True, logfile=str(wd/'sella.log'), trajectory=str(wd/'sella.traj'))
    conv = opt.run(fmax=0.005, steps=300); write(str(wd/'ts.xyz'), guess); res['sella_converged'] = bool(conv); res['ts_dist'] = float(guess.get_distance(i-1, j-1))
    f, g, e = hess(wd/'ts.xyz', wd/'ts_hess', q, m); im = [x for x in f if x < -10]
    res.update(ts_E=e, ts_Grrho=g, ts_imag=im, ts_n_imag=len(im))
    # 3. IRC
    ends = {}
    for direction in ('forward', 'reverse'):
        a = read(str(wd/'ts.xyz')); a.calc = XTBCLI(q, m, wd/f'irc_{direction}')
        try:
            irc = IRC(a, trajectory=str(wd/f'irc_{direction}.traj'), logfile=str(wd/f'irc_{direction}.log'), dx=0.1, eta=1e-4, gamma=0.4)
            irc.run(fmax=0.05, steps=150, direction=direction)
        except Exception as ex: res[f'irc_{direction}_error'] = repr(ex)[:200]
        write(str(wd/f'irc_{direction}_end.xyz'), a)
        out = run_xtb(wd/f'irc_{direction}_end.xyz', wd/f'end_{direction}', q, m, ['--opt', 'tight'])
        fe, ge, ee = hess(wd/f'end_{direction}/xtbopt.xyz', wd/f'end_{direction}/hess', q, m)
        b = read(str(wd/f'end_{direction}/xtbopt.xyz')); ends[direction] = dict(E=ee, Grrho=ge, dist=float(b.get_distance(i-1, j-1)), min_freq=min(x for x in fe if abs(x) > 1e-3))
    res['ends'] = ends; res['wall_s'] = round(time.time()-t0, 1)
    r = min(ends.values(), key=lambda v: -v['dist'])  # reactant side = longer forming bond
    res['dE_act_kcal'] = (e - r['E'])*627.51; res['dG_act_kcal'] = (e + g - r['E'] - r['Grrho'])*627.51
    p = max(ends.values(), key=lambda v: -v['dist']); res['dG_rxn_kcal'] = (p['E'] + p['Grrho'] - r['E'] - r['Grrho'])*627.51
    json.dump(res, open(wd/'result.json', 'w'), indent=1); print(json.dumps(res, indent=1))

"""GPU DFT intrinsic reaction coordinate (Sella IRC, mass-weighted) from a converged GPU saddle point, PBE0-D3BJ/def2-SVPD/SMD water.
  gpu_irc.py FAM_IRC:CHARGE:MULT irc [xc basis] I,J     (I,J 1-based atoms of the forming bond; saddle point read from ../FAM_TS)
Output: calc/gpu_opt/<xc>_<basis>/FAM_IRC/{forward,reverse}.json (path), {forward,reverse}_end.xyz, result.json"""
import sys, json, time, numpy as np
from common import *
from ase import Atoms
from ase.io import read, write
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree, Bohr
from pyscf import gto
from gpu4pyscf import dft
name, q, mult = sys.argv[1].split(':'); q, mult = int(q), int(mult)
xc, basis = sys.argv[3], sys.argv[4]; i, j = [int(x)-1 for x in sys.argv[5].split(',')]
base = ROOT/'calc/gpu_opt'/f'{xc}_{basis}'; ts = base/name.replace('_IRC', '_TS'); wd = base/name; wd.mkdir(exist_ok=True)
if (wd/'result.json').exists(): print('done', name); sys.exit()
rts = json.load(open(ts/'result.json')); assert rts['n_imag'] == 1
class G4(Calculator):
    implemented_properties = ['energy', 'forces']
    dm = None
    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)], basis=basis, charge=q, spin=mult-1, verbose=3, output=str(wd/'log'))
        mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
        mf.xc = 'pbe0'; mf.disp = 'd3bj'; mf.grids.atom_grid = (75, 302); mf = mf.density_fit().SMD(); mf.with_solvent.solvent = 'water'; mf.conv_tol = 1e-10; mf.max_cycle = 150
        e = mf.kernel(dm0=self.dm); assert mf.converged
        self.dm = mf.make_rdm1()
        g = mf.nuc_grad_method().kernel()
        self.results = dict(energy=float(e)*Hartree, forces=-np.asarray(g)*Hartree/Bohr)
n = rts['natoms']; H0 = np.load(ts/'hess.npy').transpose(0, 2, 1, 3).reshape(3*n, 3*n)*Hartree/Bohr**2
from sella import IRC
res = dict(name=name, kind='irc', xc=xc, basis=basis, charge=q, mult=mult, solvent='SMD water', bond=[i+1, j+1], E_ts=rts['E'], dx=0.1, ends={}); t0 = time.time()
for d in ('forward', 'reverse'):
    if (wd/f'{d}.json').exists(): res['ends'][d] = json.load(open(wd/f'{d}.json')); continue
    a = read(str(ts/'opt.xyz')); a.calc = G4(); path = []; err = None; conv = False
    irc = IRC(a, logfile=str(wd/f'{d}.log'), trajectory=str(wd/f'{d}.traj'), dx=0.1, eta=1e-4, gamma=0.4, H0=H0.copy())
    # start from the analytic DFT Hessian of the saddle point instead of Sella's iterative diagonalisation
    irc.pes.kick(0); irc.H0 = H0.copy(); w, vecs = np.linalg.eigh(H0/np.outer(irc.sqrtm, irc.sqrtm)); irc.v0ts = irc.dx*vecs[:, 0]/irc.sqrtm
    if irc.v0ts[np.nonzero(irc.v0ts)[0][0]] < 0: irc.v0ts *= -1
    irc.pescurr = irc.pes.curr.copy(); irc.peslast = irc.pes.last.copy()
    try:
        for k, c in enumerate(irc.irun(fmax=0.03, steps=80, direction=d)):
            path.append(dict(step=k, dist=float(a.get_distance(i, j)), dE_kcal=(a.get_potential_energy()/Hartree - rts['E'])*627.5095, fmax=float(np.abs(a.get_forces()).max())))
            json.dump(path, open(wd/f'{d}_partial.json', 'w')); conv = bool(c)
    except Exception as ex:
        import traceback; err = traceback.format_exc()[-1500:]; print(err, flush=True)
    write(str(wd/f'{d}_end.xyz'), a)
    r = dict(converged=conv, error=err, nsteps=len(path), end_dist=path[-1]['dist'], end_dE_kcal=path[-1]['dE_kcal'], end_fmax=path[-1]['fmax'], path=path)
    json.dump(r, open(wd/f'{d}.json', 'w')); res['ends'][d] = r
res.update(status='ok', wall_s=round(time.time()-t0)); json.dump(res, open(wd/'result.json', 'w'), indent=1)
print(json.dumps({k: ({d: {x: y for x, y in v.items() if x != 'path'} for d, v in res['ends'].items()} if k == 'ends' else v) for k, v in res.items()}))

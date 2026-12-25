"""DFT stationary-point work at PBE0-D3BJ/def2-SVP(or BASIS)/CPCM(water) with PySCF + Sella.
  dft_ts.py opt  LABEL XYZ CHARGE MULT ORDER(0|1) [basis]     -> calc/dft_ts/LABEL/opt.xyz
  dft_ts.py hess LABEL CHARGE MULT NPROC [basis]              -> numerical Hessian (central differences of analytic gradients, checkpointed), freqs, thermo
  dft_ts.py qirc LABEL CHARGE MULT [basis]                    -> displace +/- along imaginary mode, minimise (quasi-IRC connectivity check)"""
import sys, os, json, time
import numpy as np
from ase import Atoms
from ase.io import read, write
from ase.calculators.calculator import Calculator, all_changes
from ase.units import Hartree, Bohr
from common import *
def make_mf(atoms, q, mult, basis, log=None):
    from pyscf import gto, dft
    mol = gto.M(atom=[(s, tuple(p)) for s, p in zip(atoms.get_chemical_symbols(), atoms.positions)], basis=basis, charge=q, spin=mult-1, verbose=0, max_memory=3000)
    mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol); mf.xc = 'pbe0'; mf.disp = 'd3bj'; mf.grids.level = 3; mf = mf.density_fit().PCM()
    mf.with_solvent.method = 'C-PCM'; mf.with_solvent.eps = 78.3553; mf.with_solvent.lebedev_order = 17; mf.conv_tol = 1e-9
    return mf
class PySCFCalc(Calculator):
    implemented_properties = ['energy', 'forces']
    def __init__(self, q, mult, basis, **kw): super().__init__(**kw); self.q, self.m, self.b, self.dm, self.n = q, mult, basis, None, 0
    def calculate(self, atoms=None, properties=['energy'], system_changes=all_changes):
        super().calculate(atoms, properties, system_changes); t = time.time()
        mf = make_mf(atoms, self.q, self.m, self.b); e = mf.kernel(self.dm)
        if not mf.converged: mf.level_shift = 0.3; e = mf.kernel(mf.make_rdm1())
        self.dm = mf.make_rdm1(); g = mf.nuc_grad_method().kernel(); self.n += 1
        self.results = dict(energy=e*Hartree, forces=-g*Hartree/Bohr)
        print(f"  grad#{self.n} E={e:.8f} |g|max={abs(g).max():.5f} t={time.time()-t:.0f}s", flush=True)
def disp_grad(args):
    wd, q, m, basis, k, sgn, h = args; f = os.path.join(wd, 'fd', f'g_{k}_{"p" if sgn > 0 else "m"}.npy')
    if os.path.exists(f): return
    a = read(os.path.join(wd, 'opt.xyz')); p = a.positions.copy(); p[k//3, k % 3] += sgn*h; a.positions = p
    mf = make_mf(a, q, m, basis); dm0 = np.load(os.path.join(wd, 'dm0.npy')); mf.kernel(dm0); g = mf.nuc_grad_method().kernel(); np.save(f, g)
def freqs_from_hess(a, H):
    from ase.units import _amu, _me
    mass = np.repeat(a.get_masses(), 3)*_amu/_me; Hm = H/np.sqrt(np.outer(mass, mass))
    # project translations/rotations
    x = a.positions - a.get_center_of_mass(); n = len(a); D = np.zeros((3*n, 6)); sm = np.sqrt(a.get_masses())
    for i in range(n):
        for c in range(3): D[3*i+c, c] = sm[i]
        D[3*i:3*i+3, 3] = sm[i]*np.cross([1, 0, 0], x[i]); D[3*i:3*i+3, 4] = sm[i]*np.cross([0, 1, 0], x[i]); D[3*i:3*i+3, 5] = sm[i]*np.cross([0, 0, 1], x[i])
    Qm, _ = np.linalg.qr(D); P = np.eye(3*n) - Qm @ Qm.T; w, v = np.linalg.eigh(P @ Hm @ P)
    cm = np.sign(w)*np.sqrt(abs(w))*219474.63; idx = np.argsort(abs(cm))[6:]; idx = idx[np.argsort(cm[idx])]
    return cm[idx], v[:, idx]/np.sqrt(mass)[:, None]
if __name__ == '__main__':
    mode, label = sys.argv[1:3]; wd = ROOT/'calc/dft_ts'/label; wd.mkdir(parents=True, exist_ok=True)
    if mode == 'opt':
        xyz, q, m, order = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); basis = sys.argv[7] if len(sys.argv) > 7 else 'def2-svp'
        from sella import Sella
        a = read(xyz); a.calc = PySCFCalc(q, m, basis); t0 = time.time()
        opt = Sella(a, order=order, internal=True, logfile=str(wd/'sella.log'), trajectory=str(wd/'sella.traj'))
        conv = opt.run(fmax=0.01, steps=150); write(str(wd/'opt.xyz'), a); np.save(wd/'dm0.npy', a.calc.dm)
        json.dump(dict(label=label, order=order, basis=basis, converged=bool(conv), E=a.get_potential_energy()/Hartree, ngrad=a.calc.n, wall_s=round(time.time()-t0)), open(wd/'opt.json', 'w'), indent=1)
        print('converged', conv, a.get_potential_energy()/Hartree)
    elif mode == 'hess':
        q, m, nproc = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); basis = sys.argv[6] if len(sys.argv) > 6 else 'def2-svp'
        from multiprocessing import Pool
        os.environ['OMP_NUM_THREADS'] = '1'; (wd/'fd').mkdir(exist_ok=True); a = read(str(wd/'opt.xyz')); n3 = 3*len(a); h = 0.005; t0 = time.time()
        with Pool(nproc) as p: p.map(disp_grad, [(str(wd), q, m, basis, k, s, h) for k in range(n3) for s in (1, -1)], chunksize=1)
        H = np.array([(np.load(wd/'fd'/f'g_{k}_p.npy') - np.load(wd/'fd'/f'g_{k}_m.npy')).ravel()/(2*h/Bohr) for k in range(n3)]); asym = abs(H-H.T).max(); H = (H+H.T)/2; np.save(wd/'hess.npy', H)
        fr, modes = freqs_from_hess(a, H); np.save(wd/'modes.npy', modes)
        from ase.thermochemistry import IdealGasThermo
        real = fr[fr > 0]; th = IdealGasThermo(vib_energies=real*1.23984198e-4, potentialenergy=0.0, atoms=a, geometry='nonlinear', symmetrynumber=1, spin=(m-1)/2)
        G = th.get_gibbs_energy(298.15, 101325., verbose=False)/Hartree
        r = dict(label=label, freqs=[round(float(x), 1) for x in fr[:8]], n_imag=int((fr < -20).sum()), G_corr_Eh=G, ZPE_Eh=float(real.sum()*1.23984198e-4/2/Hartree), hess_asym_max=float(asym), wall_s=round(time.time()-t0))
        json.dump(r, open(wd/'hess.json', 'w'), indent=1); print(r)
    elif mode == 'qirc':
        q, m = int(sys.argv[3]), int(sys.argv[4]); basis = sys.argv[5] if len(sys.argv) > 5 else 'def2-svp'
        from sella import Sella
        a0 = read(str(wd/'opt.xyz')); mode0 = np.load(wd/'modes.npy')[:, 0].reshape(-1, 3); mode0 /= np.linalg.norm(mode0); out = {}
        for tag, s in (('plus', 1), ('minus', -1)):
            a = a0.copy(); a.positions += s*0.25*mode0; a.calc = PySCFCalc(q, m, basis)
            opt = Sella(a, order=0, internal=True, logfile=str(wd/f'qirc_{tag}.log')); conv = opt.run(fmax=0.02, steps=80); write(str(wd/f'qirc_{tag}.xyz'), a)
            out[tag] = dict(converged=bool(conv), E=a.get_potential_energy()/Hartree)
        json.dump(out, open(wd/'qirc.json', 'w'), indent=1); print(out)

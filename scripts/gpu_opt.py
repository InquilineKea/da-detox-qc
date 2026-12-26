"""GPU (gpu4pyscf) DFT geometry optimisation + analytic Hessian + thermochemistry, SMD water throughout.
  gpu_opt.py NAME [min|ts] [xc=pbe0-d3bj] [basis=def2-svpd] [start_xyz]
NAME is a species in structures/ (start = xtb.xyz), or LABEL:CHARGE:MULT with start_xyz given.
Output: calc/gpu_opt/<xc>_<basis>/NAME/{opt.xyz,result.json,hess.npy,modes.npy,log}; failures -> failed.json"""
import sys, json, time
if len(sys.argv) > 2 and sys.argv[2] == 'sp':     # validation single points share the queue and worker
    import os; os.execv(sys.executable, [sys.executable, 'gpu_sp.py'] + sys.argv[1:])
if len(sys.argv) > 2 and sys.argv[2] == 'irc':    # IRC path following shares the queue and worker
    import os; os.execv(sys.executable, [sys.executable, 'gpu_irc.py'] + sys.argv[1:])
if len(sys.argv) > 2 and sys.argv[2] == 'scan':   # relaxed distance scans share the queue and worker
    import os; os.execv(sys.executable, [sys.executable, 'gpu_scan.py'] + sys.argv[1:])
import numpy as np
from common import *
from pyscf import gto
from pyscf.geomopt.geometric_solver import optimize
from pyscf.hessian import thermo
from gpu4pyscf import dft
import cupy
# two jobs share the T4: gpu4pyscf sizes work arrays from the free device memory, so report 6.5 GB less than is free to leave room for the other job
_mgi = cupy.cuda.runtime.memGetInfo
cupy.cuda.runtime.memGetInfo = lambda: (max(_mgi()[0] - int(6.5*2**30), 2**30), _mgi()[1])
name = sys.argv[1]; kind = sys.argv[2] if len(sys.argv) > 2 else 'min'
xc = sys.argv[3] if len(sys.argv) > 3 else 'pbe0-d3bj'; basis = sys.argv[4] if len(sys.argv) > 4 else 'def2-svpd'
if ':' in name:
    name, q, mult = name.split(':'); q, mult = int(q), int(mult); start = sys.argv[5]
else:
    meta = json.load(open(ROOT/'structures'/name/'meta.json')); q, mult = meta['charge'], meta['mult']
    start = sys.argv[5] if len(sys.argv) > 5 else str(ROOT/'structures'/name/'xtb.xyz')
wd = ROOT/'calc/gpu_opt'/f'{xc}_{basis}'/name; wd.mkdir(parents=True, exist_ok=True)
if (wd/'result.json').exists(): print('done', name); sys.exit()
if (wd/'opt.xyz').exists(): start = str(wd/'opt.xyz')      # restart from checkpointed geometry
t0 = time.time()
mol = gto.M(atom=start, basis=basis, charge=q, spin=mult-1, verbose=4, output=str(wd/'log'))
def make(mol):
    mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
    if xc == 'pbe0-d3bj': mf.xc = 'pbe0'; mf.disp = 'd3bj'
    else: mf.xc = xc
    mf.grids.atom_grid = (75, 302); mf = mf.density_fit().SMD(); mf.with_solvent.solvent = 'water'; mf.conv_tol = 1e-10; mf.max_cycle = 150
    return mf
def hess(mf):
    # Hessians size their work arrays from the free device memory, so two at once (or one next to a growing job) run out of memory:
    # serialise them with a file lock and retry after an out-of-memory error
    import fcntl, cupy
    with open(ROOT/'calc/gpu_hess.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for attempt in range(4):
            try:
                cupy.get_default_memory_pool().free_all_blocks()
                h = mf.Hessian(); h.auxbasis_response = 2; return h.kernel()
            except Exception as e:
                if 'emory' not in repr(e) or attempt == 3: raise
                print('hessian out of memory, retry', attempt+1, flush=True); time.sleep(120)
res = dict(name=name, kind=kind, xc=xc, basis=basis, charge=q, mult=mult, solvent='SMD water')
mf = make(mol); params = dict(maxsteps=150 if mol.natm > 12 else 40, convergence_drms=1e-2, convergence_dmax=2e-2)
import os
if os.environ.get('GOPT_LOOSE'):  # residual SMD gradient noise (~4e-4 Eh/bohr rms, energy flat to 1e-8 Eh) stalls some small solutes
    params.update(convergence_grms=6e-4, convergence_gmax=1e-3); res['opt_criteria'] = 'loose gradient: grms 6e-4, gmax 1e-3'
def cb(env): open(wd/'opt.xyz', 'w').write(env['mol'].tostring('xyz'))
try:
    if kind == 'ts':
        if (not (wd/'h0.txt').exists() or (wd/'opt.xyz').exists()) and mol.natm <= 34:   # reuse the initial Hessian only when restarting from the same starting geometry
            mf.kernel(); H = hess(mf); n = mol.natm; np.savetxt(wd/'h0.txt', H.transpose(0, 2, 1, 3).reshape(3*n, 3*n))
        # pyscf would otherwise recompute the Hessian (unlocked) and overwrite the file passed as hessian='file:...'
        from pyscf.geomopt import geometric_solver as _gs; _gs._make_hessian = lambda g, opt, tmp: opt
        params.update(transition=True, hessian=f'file:{wd}/h0.txt', trust=0.05, tmax=0.1)
    mol_eq = optimize(mf, callback=cb, **params)
except Exception as e:
    if 'emory' in repr(e): print('GPU out of memory in optimisation (job will be requeued):', repr(e)[:200]); sys.exit(2)   # no failed.json: not a chemistry failure
    res.update(status='OPT_FAILED', error=repr(e)[:400], wall_s=round(time.time()-t0)); json.dump(res, open(wd/'failed.json', 'w'), indent=1); print(res); sys.exit(1)
open(wd/'opt.xyz', 'w').write(mol_eq.tostring('xyz')); mol_eq.output = str(wd/'log'); mol_eq.build()
mf = make(mol_eq); e = mf.kernel(); t1 = time.time()
if mol.natm > 34:
    # analytic UKS/SMD Hessians of this size run out of memory on the 15 GB T4 even alone (41 atoms: two attempts, see crash records):
    # no full frequencies or thermochemistry. Saddle points get a partial finite-difference Hessian instead: rows for the transferring H and
    # its two nearest heavy atoms (central differences of analytic gradients, 0.01 A). A negative eigenvalue of that mass-weighted block
    # proves at least one imaginary mode of the full Hessian (interlacing); it cannot exclude a second one elsewhere.
    res.update(status='ok_nohess', converged=bool(mf.converged), E=float(e), n_imag=None, natoms=mol.natm, wall_opt_s=round(t1-t0),
               hessian='not computed: analytic Hessian exceeds GPU memory')
    if mult > 1:
        res['S2'] = float(mf.spin_square()[0]); dm = cupy.asnumpy(cupy.asarray(mf.make_rdm1())); S = mol_eq.intor('int1e_ovlp')
        pop = np.einsum('ij,ji->i', dm[0]-dm[1], S); sp = np.zeros(mol_eq.natm)
        for i, lab in enumerate(mol_eq.ao_labels(fmt=None)): sp[lab[0]] += pop[i]
        res['spin_mulliken'] = {f'{mol_eq.atom_symbol(i)}{i}': round(float(x), 3) for i, x in enumerate(sp) if abs(x) > 0.05}
    if kind == 'ts':
        X = mol_eq.atom_coords(unit='Ang'); sym = [mol_eq.atom_symbol(i) for i in range(mol_eq.natm)]; heavy = [i for i in range(mol_eq.natm) if sym[i] != 'H']
        best = None
        for h in range(mol_eq.natm):
            if sym[h] != 'H': continue
            d = sorted((np.linalg.norm(X[h]-X[k]), k) for k in heavy)
            if best is None or d[1][0] < best[0]: best = (d[1][0], h, d[0][1], d[1][1], d[0][0])
        act = [best[1], best[2], best[3]]; gs = mf.nuc_grad_method().as_scanner(); rows = []
        for a_ in act:
            for c in range(3):
                g = []
                for sgn in (1, -1):
                    Y = X.copy(); Y[a_, c] += sgn*0.01; g.append(gs(mol_eq.set_geom_(Y, unit='Ang', inplace=False))[1])
                rows.append(((g[0]-g[1])/(2*0.01/0.529177210903)).ravel())
        R = np.array(rows); np.save(wd/'phess_rows.npy', R)
        idx = [3*a_+c for a_ in act for c in range(3)]; B = R[:, idx]; B = (B+B.T)/2; m = np.repeat(mol_eq.atom_mass_list(isotope_avg=True)[act], 3)*1822.888486
        w = np.linalg.eigvalsh(B/np.sqrt(np.outer(m, m))); fr = np.sign(w)*np.sqrt(np.abs(w))*219474.63
        res.update(partial_hessian=dict(atoms=act, transferring_H=best[1], d_H_heavy=[round(float(best[4]), 3), round(float(best[0]), 3)],
                   block_freqs_cm=[round(float(x), 1) for x in fr], n_neg_block=int((fr < -20).sum())), wall_phess_s=round(time.time()-t1))
    json.dump(res, open(wd/'result.json', 'w'), indent=1); print(json.dumps(res)); sys.exit()
H = hess(mf); np.save(wd/'hess.npy', H)
fi = thermo.harmonic_analysis(mol_eq, H, imaginary_freq=True)
fr = np.array([(-abs(x.imag) if abs(x.imag) > 1e-6 else x.real) for x in np.atleast_1d(fi['freq_wavenumber'])]); np.save(wd/'modes.npy', fi['norm_mode'])
th = thermo.thermo(mf, fi['freq_au'], 298.15, 101325)
res.update(status='ok', converged=bool(mf.converged), E=float(e), n_imag=int((fr < -20).sum()), freqs_low=[round(float(x), 1) for x in sorted(fr)[:6]],
           G_tot=float(th['G_tot'][0]), H_tot=float(th['H_tot'][0]), ZPE=float(th['ZPE'][0]), G_corr=float(th['G_tot'][0]-e),
           wall_opt_s=round(t1-t0), wall_hess_s=round(time.time()-t1), natoms=mol.natm)
if mult > 1: res['S2'] = float(mf.spin_square()[0])
json.dump(res, open(wd/'result.json', 'w'), indent=1); print(json.dumps(res))
# a "minimum" with an imaginary mode is a saddle point: keep the record, displace along the mode and re-optimise once
if kind == 'min' and res['n_imag'] > 0 and not (wd/'result_imag.json').exists():
    import os
    os.replace(wd/'result.json', wd/'result_imag.json')
    v = fi['norm_mode'][int(np.argmin(fr))]; v = v/np.abs(v).max()
    x = (mol_eq.atom_coords() + 0.25/0.529177*v)*0.529177
    open(wd/'opt.xyz', 'w').write(f'{mol_eq.natm}\ndisplaced along imaginary mode\n' + ''.join(f'{mol_eq.atom_symbol(i)} {x[i,0]:.8f} {x[i,1]:.8f} {x[i,2]:.8f}\n' for i in range(mol_eq.natm)))
    os.execv(sys.executable, [sys.executable] + sys.argv)

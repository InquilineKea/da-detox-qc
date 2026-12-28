"""Cross-engine check against the ORCA 6.1.1 campaign (github.com/InquilineKea/cga-dopamine-semiquinone-hat):
single points with GPU4PySCF on the ORCA r2SCAN-3c geometries (reactant complex, saddle point, product complex) of
chlorogenate -> dopamine-semiquinone H transfer, 64 atoms, charge 0, doublet. No geometry is changed.
  orca_xcheck.py XC BASIS gas|smd [structures=re,ts,pr]
Output: calc/orca_xcheck/<xc>_<basis>_<solv>.json (energies, <S2>, Mulliken spin on chlorogenate (atoms 1-42) / dopamine (43-64))"""
import sys, json, time
import os, numpy as np
from common import *
from pyscf import gto
CPU = os.environ.get('XCHECK_CPU') == '1'   # CPU PySCF (same settings) so the T4 stays free for the saddle searches
if CPU:
    from pyscf import dft, lib; lib.num_threads(8)
    class cupy:
        asnumpy = staticmethod(np.asarray); asarray = staticmethod(np.asarray)
else:
    import cupy
    from gpu4pyscf import dft
xc, basis, solv = sys.argv[1:4]; which = (sys.argv[4] if len(sys.argv) > 4 else 're,ts,pr').split(',')
src = ROOT.parent/'cga-dopamine-semiquinone-hat/data/hybrid_checks/smd'; names = dict(re='reactant.xyz', ts='ts.xyz', pr='product.xyz')
out = ROOT/'calc/orca_xcheck'/f'{xc}_{basis}_{solv}.json'; res = json.load(open(out)) if out.exists() else {}
GAS0 = os.environ.get('XCHECK_GUESS') == 'gas'   # start the solvated SCF from the converged gas-phase density; stored under <k>_gasguess
for k0 in which:
    k = k0 + '_gasguess' if GAS0 else k0
    if k in res: continue
    t0 = time.time(); mol = gto.M(atom=str(src/names[k0]), basis=basis, charge=0, spin=1, verbose=4, output=str(out).replace('.json', f'_{k}.log'))
    mf = dft.UKS(mol)
    if xc.endswith('-d3bj'): mf.xc = xc[:-5]; mf.disp = 'd3bj'
    else: mf.xc = xc
    mf.grids.atom_grid = (75, 302); mf.nlcgrids.atom_grid = (50, 194); mf = mf.density_fit()
    dm0 = None
    if GAS0:
        mf.conv_tol = 1e-7; mf.kernel(); dm0 = cupy.asnumpy(cupy.asarray(mf.make_rdm1())); mf = mf.reset()
        if not CPU: cupy.get_default_memory_pool().free_all_blocks()
    if solv == 'smd': mf = mf.SMD(); mf.with_solvent.solvent = 'water'
    mf.conv_tol = 1e-9; mf.max_cycle = 200; e = float(mf.kernel(dm0=None if dm0 is None else cupy.asarray(dm0)))
    dm = cupy.asnumpy(cupy.asarray(mf.make_rdm1())); pop = np.einsum('ij,ji->i', dm[0]-dm[1], mol.intor('int1e_ovlp')); sp = np.zeros(mol.natm)
    for i, lab in enumerate(mol.ao_labels(fmt=None)): sp[lab[0]] += pop[i]
    res[k] = dict(E=e, converged=bool(mf.converged), S2=float(mf.spin_square()[0]), spin_CGA=round(float(sp[:42].sum()), 3), spin_DA=round(float(sp[42:].sum()), 3),
                  nao=int(mol.nao), engine='pyscf-cpu' if CPU else 'gpu4pyscf', wall_s=round(time.time()-t0)); json.dump(res, open(out, 'w'), indent=1); print(k, res[k], flush=True)
    del mf
    if not CPU: cupy.get_default_memory_pool().free_all_blocks()

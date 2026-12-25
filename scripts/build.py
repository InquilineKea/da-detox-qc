"""WP1/WP2: build, conformer-screen (ETKDG -> GFN2-xTB/ALPB), verify, xTB RRHO. Usage: build.py [names...]"""
import sys, os, json, re, time, shutil
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdDetermineBonds
from common import *
from species import S
NCONF = 24
def xtb_energy(out):
    m = re.findall(r'TOTAL ENERGY\s+(-?\d+\.\d+)', out); return float(m[-1]) if m else None
def one(name):
    smi, mult, note = S[name]; t0 = time.time()
    d = ROOT/'structures'/name; d.mkdir(parents=True, exist_ok=True)
    if (d/'meta.json').exists(): return json.load(open(d/'meta.json'))
    mol = Chem.AddHs(Chem.MolFromSmiles(smi)); q = Chem.GetFormalCharge(mol)
    nrot = rdMolDescriptors.CalcNumRotatableBonds(mol)
    n = 1 if mol.GetNumHeavyAtoms() <= 2 else min(NCONF, 6 + 4*nrot)
    cids = list(AllChem.EmbedMultipleConfs(mol, n, randomSeed=7))
    try: AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
    except Exception: pass
    res = []
    for c in cids:
        atoms = [(a.GetSymbol(), tuple(mol.GetConformer(c).GetAtomPosition(a.GetIdx()))) for a in mol.GetAtoms()]
        w = d/f'conf{c:02d}'; w.mkdir(exist_ok=True); write_xyz(w/'in.xyz', atoms)
        out = run_xtb(w/'in.xyz', w, q, mult, ['--opt','tight'])
        e = xtb_energy(out)
        if e is not None and (w/'xtbopt.xyz').exists(): res.append((e, c))
    res.sort(); meta = dict(name=name, smiles=smi, charge=q, mult=mult, note=note, nconf=len(cids), nconv=len(res))
    ref = Chem.MolToInchi(Chem.MolFromSmiles(smi)) if mult == 1 else None
    refcan = Chem.MolToSmiles(Chem.RemoveHs(mol))
    chosen = None; rejected = []
    for e, c in res:   # lowest conformer whose connectivity+stereo survived optimization
        w = d/f'conf{c:02d}'
        m2 = Chem.MolFromXYZFile(str(w/'xtbopt.xyz'))
        ok = False
        try:
            rdDetermineBonds.DetermineConnectivity(m2)
            # compare heavy-atom + H connectivity graph with the template (atom order preserved)
            b1 = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()}
            b2 = {tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in m2.GetBonds()}
            ok = b1 == b2
            if ok:  # stereo check: assign template bond orders onto optimized coords
                m3 = Chem.Mol(mol); m3.RemoveAllConformers(); m3.AddConformer(m2.GetConformer(), assignId=True)
                Chem.AssignStereochemistryFrom3D(m3)
                unspec = any(c[1] == '?' for c in Chem.FindMolChiralCenters(Chem.MolFromSmiles(smi), includeUnassigned=True, useLegacyImplementation=False))
                ok = (Chem.MolToSmiles(Chem.RemoveHs(m3), isomericSmiles=not unspec) == Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=not unspec))
                if not ok: rejected.append((c, 'stereo'))
            else: rejected.append((c, 'connectivity:' + str(sorted(b1 ^ b2))))
        except Exception as ex: rejected.append((c, repr(ex)))
        if ok: chosen = (e, c); break
    meta['rejected'] = rejected
    if chosen is None: meta['status'] = 'FAILED_no_valid_conformer'; json.dump(meta, open(d/'meta.json','w'), indent=1); return meta
    e, c = chosen; shutil.copy(d/f'conf{c:02d}'/'xtbopt.xyz', d/'xtb.xyz')
    meta['conf_energies_Eh'] = [round(x[0],6) for x in res]
    h = d/'hess'; out = run_xtb(d/'xtb.xyz', h, q, mult, ['--hess'], threads=1)
    g = re.search(r'G\(RRHO\) contrib\.\s+(-?\d+\.\d+)', out); zp = re.search(r'zero point energy\s+(-?\d+\.\d+)', out)
    hc = re.search(r'H\(0\)-H\(T\)\+PV\s+(-?\d+\.\d+)', out)
    imag = re.findall(r'significant imaginary frequenc', out)
    fr = [float(x) for l in re.findall(r'eigval :(.*)', out) for x in l.split()]; fr = fr[:len(fr)//2] if len(fr) % 2 == 0 and fr[:len(fr)//2] == fr[len(fr)//2:] else fr
    mm = Chem.MolFromSmiles(smi)
    nel = sum(a.GetAtomicNum() for a in mol.GetAtoms()) - q
    meta.update(status='ok', conf=c, E_xtb=e, G_rrho_xtb=float(g.group(1)) if g else None, ZPE_xtb=float(zp.group(1)) if zp else None,
        min_freq=min([f for f in fr if abs(f) > 1e-3], default=None), n_imag=sum(1 for f in fr if f < -20),
        formula=rdMolDescriptors.CalcMolFormula(mm), inchikey=Chem.MolToInchiKey(mm), n_electrons=nel,
        parity_ok=(nel % 2 == 0) == (mult % 2 == 1), natoms=mol.GetNumAtoms(), n_stereocenters=len(Chem.FindMolChiralCenters(mm, includeUnassigned=True, useLegacyImplementation=False)),
        cip=Chem.FindMolChiralCenters(mm, includeUnassigned=True, useLegacyImplementation=False), wall_s=round(time.time()-t0,1))
    json.dump(meta, open(d/'meta.json','w'), indent=1); return meta
if __name__ == '__main__':
    names = sys.argv[1:] or list(S)
    with ProcessPoolExecutor(8) as ex:
        for m in ex.map(one, names):
            print(m['name'], m.get('status'), m.get('formula'), 'q', m['charge'], 'mult', m['mult'], 'conf', m.get('nconv'), 'E', m.get('E_xtb'), 'nimag', m.get('n_imag'), 'minfreq', m.get('min_freq'), 'rej', len(m.get('rejected',[])), m.get('wall_s'), flush=True)

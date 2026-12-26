"""Build H-bonded encounter complexes donor-O-H ... O(.)-semiquinone for H-atom-transfer saddle searches (GFN2-xTB/ALPB pre-optimisation).
  build_hat.py DONOR DONOR_RADICAL [ACCEPTOR=DASQ_cat]
The transferred H is the O-H that the donor loses on going to DONOR_RADICAL; the acceptor oxygen is the ring O without H.
Output: calc/hat/<DONOR>__<ACCEPTOR>/{start.xyz, complex.xyz, meta.json (1-based atoms: O_acc, H, O_don)}"""
import sys, json, numpy as np
from rdkit import Chem
from ase.io import read, write
from ase import Atoms
from common import *
don, donr = sys.argv[1], sys.argv[2]; acc = sys.argv[3] if len(sys.argv) > 3 else 'DASQ_cat'
M = lambda s: json.load(open(ROOT/'structures'/s/'meta.json'))
md, mr, ma = M(don), M(donr), M(acc)
D = read(str(ROOT/'structures'/don/'xtb.xyz')); A = read(str(ROOT/'structures'/acc/'xtb.xyz'))
m1, m2 = Chem.MolFromSmiles(md['smiles']), Chem.MolFromSmiles(mr['smiles'])
od = [a.GetIdx() for a, b in zip(m1.GetAtoms(), m2.GetAtoms()) if a.GetSymbol() == 'O' and a.GetTotalNumHs() == 1 and b.GetTotalNumHs() == 0]; assert len(od) == 1, od
od = od[0]; assert [a.GetSymbol() for a in m1.GetAtoms()] == D.get_chemical_symbols()[:m1.GetNumAtoms()]
dd = D.get_all_distances(); h = [k for k in range(len(D)) if D[k].symbol == 'H' and dd[od, k] < 1.1]; assert len(h) == 1; h = h[0]
da = A.get_all_distances()
oa = [k for k in range(len(A)) if A[k].symbol == 'O' and not any(A[j].symbol == 'H' and da[k, j] < 1.1 for j in range(len(A)))]; assert len(oa) == 1, oa
oa = oa[0]; ca = [k for k in range(len(A)) if A[k].symbol == 'C' and da[oa, k] < 1.5][0]
# target H position: 1.6 A from O_acc, C-O...H angle ~120 deg, tried at several azimuths around the C-O axis; donor rotated about its O-H axis; keep the least crowded pose
u = A.positions[oa] - A.positions[ca]; u /= np.linalg.norm(u); best = None
def rot(axis, t):
    axis = axis/np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]); return np.eye(3) + np.sin(t)*K + (1-np.cos(t))*K@K
p = np.cross(u, [1, 0, 0]); p = p/np.linalg.norm(p) if np.linalg.norm(p) > 0.1 else np.cross(u, [0, 1, 0])
for az in np.arange(0, 360, 30):
    w = rot(u, np.radians(az)) @ (np.cos(np.radians(60))*u + np.sin(np.radians(60))*p)     # O_acc -> H direction
    hpos = A.positions[oa] + 1.6*w
    v = D.positions[h] - D.positions[od]; v /= np.linalg.norm(v)                               # donor O->H must point along -w
    ax = np.cross(v, -w); R0 = rot(ax, np.arccos(np.clip(v @ -w, -1, 1))) if np.linalg.norm(ax) > 1e-6 else np.eye(3)
    for t in np.arange(0, 360, 30):
        R = rot(w, np.radians(t)) @ R0; X = (D.positions - D.positions[h]) @ R.T + hpos
        dmin = min(np.linalg.norm(X[i] - A.positions[j]) for i in range(len(D)) for j in range(len(A)) if not (i in (h, od) and j == oa))
        if best is None or dmin > best[0]: best = (dmin, X.copy())
C = Atoms(A.get_chemical_symbols() + D.get_chemical_symbols(), positions=np.vstack([A.positions, best[1]]))
q = ma['charge'] + md['charge']; wd = ROOT/'calc/hat'/f'{don}__{acc}'; wd.mkdir(parents=True, exist_ok=True); write(str(wd/'start.xyz'), C)
iO, iH, iD = oa+1, len(A)+h+1, len(A)+od+1
open(wd/'c.inp', 'w').write(f"$constrain\n force constant=0.5\n distance: {iO}, {iH}, 1.6\n$end\n")
run_xtb(wd/'start.xyz', wd/'pre', q, 2, ['--opt', '--input', str(wd/'c.inp')])
run_xtb(wd/'pre/xtbopt.xyz', wd/'free', q, 2, ['--opt'])
F = read(str(wd/'free/xtbopt.xyz')); P = read(str(wd/'pre/xtbopt.xyz'))
meta = dict(donor=don, donor_radical=donr, acceptor=acc, charge=q, mult=2, O_acc=iO, H=iH, O_don=iD, start_min_contact=round(float(best[0]), 2),
            constrained=dict(OaccH=float(P.get_distance(iO-1, iH-1)), OdonH=float(P.get_distance(iD-1, iH-1))),
            free=dict(OaccH=float(F.get_distance(iO-1, iH-1)), OdonH=float(F.get_distance(iD-1, iH-1))))
write(str(wd/'complex.xyz'), F if meta['free']['OaccH'] < 2.2 else P); meta['complex_from'] = 'free optimisation' if meta['free']['OaccH'] < 2.2 else 'constrained optimisation (free optimisation lost the hydrogen bond)'
json.dump(meta, open(wd/'meta.json', 'w'), indent=1); print(json.dumps(meta))

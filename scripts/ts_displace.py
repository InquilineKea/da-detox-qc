"""DFT-level connectivity check: displace a converged GPU DFT saddle point by +/- AMP angstrom (largest atomic displacement) along its
imaginary mode and queue the two geometries as minimisations (FAM_p, FAM_m) on the standing GPU queue.
  ts_displace.py FAM CHARGE [AMP=0.3]"""
import sys, json, numpy as np, fcntl
from common import *
fam, q = sys.argv[1], sys.argv[2]; amp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
d = ROOT/'calc/gpu_opt/pbe0-d3bj_def2-svpd'/f'{fam}_TS'
r = json.load(open(d/'result.json')); assert r['n_imag'] == 1, r['n_imag']
L = [l.split() for l in open(d/'opt.xyz').read().split('\n')[2:] if l.strip()]
sym = [l[0] for l in L]; X = np.array([l[1:4] for l in L], float)
v = np.load(d/'modes.npy')[0]; v = v/np.linalg.norm(v, axis=1).max()
out = ROOT/'calc/ts_dft_disp'/fam; out.mkdir(parents=True, exist_ok=True); lines = []
for tag, s in (('p', 1), ('m', -1)):
    Y = X + s*amp*v
    open(out/f'{tag}.xyz', 'w').write(f'{len(sym)}\n{fam} TS displaced {s*amp:+.2f} A along imaginary mode\n' + ''.join(f'{a} {y[0]:.8f} {y[1]:.8f} {y[2]:.8f}\n' for a, y in zip(sym, Y)))
    lines.append(f'{fam}_{tag}:{q}:1 min ../calc/ts_dft_disp/{fam}/{tag}.xyz')
Q = ROOT/'calc/gpu_queue.txt'
with open(str(Q)+'.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX); old = open(Q).read(); open(Q, 'w').write('\n'.join(lines) + '\n' + old)
print('\n'.join(lines))

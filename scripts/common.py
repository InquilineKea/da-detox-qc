import os, subprocess, json, time, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
XTB = str(ROOT/'opt/xtb-dist/bin/xtb'); CREST = str(ROOT/'opt/crest/crest')
def read_xyz(p):
    L = open(p).read().splitlines(); n = int(L[0])
    return [(l.split()[0], tuple(float(x) for x in l.split()[1:4])) for l in L[2:2+n]]
def write_xyz(p, atoms, comment=''):
    with open(p,'w') as f:
        f.write(f"{len(atoms)}\n{comment}\n")
        for s,(x,y,z) in atoms: f.write(f"{s:2s} {x:16.8f} {y:16.8f} {z:16.8f}\n")
def run_xtb(xyz, workdir, charge, mult, args, threads=1, timeout=3600):
    os.makedirs(workdir, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), OMP_STACKSIZE='2G')
    cmd = [XTB, os.path.abspath(xyz), '--gfn','2','--alpb','water','--chrg',str(charge),'--uhf',str(mult-1)] + args
    r = subprocess.run(cmd, cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
    open(os.path.join(workdir,'xtb.out'),'w').write(r.stdout + r.stderr)
    return r.stdout

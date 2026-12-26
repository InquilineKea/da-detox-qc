#!/bin/bash
# queue status: remaining jobs, worker activity, IRC progress
cd "$(dirname "$0")/.."; echo "queue: $(wc -l < calc/gpu_queue.txt)  $(date +%T)"; grep -h -E "start|end|requeue|retry" logs/gpu_w1.log logs/gpu_w2.log | tail -n 6
.venv/bin/python - <<'P'
import json, glob, os
for d in sorted(glob.glob('calc/gpu_opt/pbe0-d3bj_def2-svpd/*_IRC')):
    for s in ('forward', 'reverse'):
        f = f'{d}/{s}.json'; g = f'{d}/{s}_partial.json'
        if os.path.exists(f): r = json.load(open(f)); print(os.path.basename(d), s, 'DONE', r['converged'], r['nsteps'], round(r['end_dist'], 2), round(r['end_dE_kcal'], 2), round(r['end_fmax'], 3), (r['error'] or '')[-150:])
        elif os.path.exists(g): p = json.load(open(g)); print(os.path.basename(d), s, len(p), [round(p[-1][k], 2) for k in ('dist', 'dE_kcal', 'fmax')])
P

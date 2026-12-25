#!/bin/bash
# second concurrent GPU stream: DFT opt + analytic Hessian (PBE0-D3BJ/def2-SVPD/SMD) for the species of the pilot reactions, smallest first
cd "$(dirname "$0")"; . ./gpu_env.sh; P=../.venv/bin/python
for n in "$@"; do echo "$(date +%T) start $n"; $P gpu_opt.py $n min 2>&1 | tail -1 | cut -c1-400; echo "$(date +%T) end $n"; done

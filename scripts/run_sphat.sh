#!/bin/bash
# range-separated checks of the H-transfer stationary points, started only after the GPU worker (pid $1) has finished: these jobs do not share the T4
. ./gpu_env.sh
while kill -0 $1 2>/dev/null; do sleep 60; done
for s in Asc CA; do ../.venv/bin/python gpu_sp_hat.py $s > ../logs/sphat_$s.log 2>&1; done

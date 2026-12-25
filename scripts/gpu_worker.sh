#!/bin/bash
# standing GPU worker: pops jobs (one per line: "NAME KIND [START_XYZ]") from calc/gpu_queue.txt under a lock; several workers can run side by side.
# usage: gpu_worker.sh LABEL [PID_TO_WAIT_FOR]
# a stalled/failed minimisation is retried once with the loose gradient criterion (strict failure record kept as failed_strict.json)
# a job that dies without result.json/failed.json (e.g. transient GPU out-of-memory while sharing the card) goes back to the end of the queue, at most 3 times
cd "$(dirname "$0")"; . ./gpu_env.sh; P=../.venv/bin/python; Q=../calc/gpu_queue.txt; W=${1:-w}; D=../calc/gpu_opt/pbe0-d3bj_def2-svpd
[ -n "$2" ] && tail --pid=$2 -f /dev/null
while true; do
  job=$(flock $Q.lock bash -c "head -1 $Q; sed -i 1d $Q")
  if [ -z "$job" ]; then sleep 60; continue; fi
  set -- $job; n=${1%%:*}
  echo "$(date +%T) $W start $job"
  $P gpu_opt.py $1 $2 pbe0-d3bj def2-svpd $3 2>&1 | tail -1 | cut -c1-500
  if [ -f $D/$n/failed.json ] && [ "$2" = min ]; then mv $D/$n/failed.json $D/$n/failed_strict.json; echo "$(date +%T) $W retry-loose $n"; GOPT_LOOSE=1 $P gpu_opt.py $1 $2 pbe0-d3bj def2-svpd $3 2>&1 | tail -1 | cut -c1-500; fi
  if [ ! -f $D/$n/result.json ] && [ ! -f $D/$n/failed.json ]; then
    echo crash >> $D/$n/crashes.txt
    if [ $(wc -l < $D/$n/crashes.txt) -le 3 ]; then echo "$(date +%T) $W requeue $n"; flock $Q.lock bash -c "echo '$job' >> $Q"; fi
  fi
  echo "$(date +%T) $W end $n"
done

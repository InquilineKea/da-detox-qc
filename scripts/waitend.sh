#!/bin/bash
# block until another GPU job ends (or the workers die), then print the status
cd "$(dirname "$0")/.."; n=$(cat logs/gpu_w1.log logs/gpu_w2.log | grep -c " end "); while [ $(cat logs/gpu_w1.log logs/gpu_w2.log | grep -c " end ") -eq $n ] && pgrep -f "[g]pu_worker.sh" >/dev/null; do sleep 30; done; scripts/status.sh

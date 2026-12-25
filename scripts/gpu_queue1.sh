#!/bin/bash
# sequential GPU queue: DFT TS + IRC-endpoint minima (PBE0-D3BJ/def2-SVPD/SMD), one job at a time on the T4
cd "$(dirname "$0")"; . ./gpu_env.sh; T=../calc/ts_xtb; P=../.venv/bin/python
run(){ echo "$(date +%T) start $*"; $P gpu_opt.py "$@" 2>&1 | tail -1; echo "$(date +%T) end $1"; }
run R8_TS:0:1 ts pbe0-d3bj def2-svpd $T/R8_cyc/ts.xyz
run R8_rev:0:1 min pbe0-d3bj def2-svpd $T/R8_cyc/irc_reverse_end.xyz
run R8_fwd:0:1 min pbe0-d3bj def2-svpd $T/R8_cyc/irc_forward_end.xyz
for k in 5 6 2; do
 run S${k}_TS:0:1 ts pbe0-d3bj def2-svpd $T/INT${k}_MeS_add/ts.xyz
 run S${k}_rev:0:1 min pbe0-d3bj def2-svpd $T/INT${k}_MeS_add/irc_reverse_end.xyz
 run S${k}_fwd:0:1 min pbe0-d3bj def2-svpd $T/INT${k}_MeS_add/irc_forward_end.xyz
done
run N6_TS:1:1 ts pbe0-d3bj def2-svpd $T/INT6_MeN_add/ts.xyz
run N6_rev:1:1 min pbe0-d3bj def2-svpd $T/INT6_MeN_add/irc_reverse_end.xyz
run N6_fwd:1:1 min pbe0-d3bj def2-svpd $T/INT6_MeN_add/irc_forward_end.xyz
run D6_TS:-1:1 ts pbe0-d3bj def2-svpd $T/DQINT6_MeS_add/ts.xyz
run D6_rev:-1:1 min pbe0-d3bj def2-svpd $T/DQINT6_MeS_add/irc_reverse_end.xyz
run D6_fwd:-1:1 min pbe0-d3bj def2-svpd $T/DQINT6_MeS_add/irc_forward_end.xyz

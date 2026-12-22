#!/bin/bash
# : S2a, S2b( exp4 S2a). ( 9 ), S2 K 10000.
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
exec nice -n 10 $PY run_sim.py --full --procs 8 --only S2a,S2b

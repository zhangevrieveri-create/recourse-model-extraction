#!/bin/bash
# : (S1 , S3 ; S1_d8 ).
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
exec nice -n 10 $PY run_sim.py --full --procs 6 --only S1_d4,S1_d8,S1_d20,S3,S3_w,S3_top3

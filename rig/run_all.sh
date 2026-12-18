#!/bin/bash
# The whole chain of the proofs, from the certificate data/disc_0142.json.gz and data/bounds_disc_0142.json:
# writes every result to data/ and the output of every step to data/logs/.
# Run from the repository root:   rig/run_all.sh [nproc]     (default nproc = 2)
# On a laptop (Apple M4) with two processes it takes about 35 minutes and at most 1.5 GB of memory.
set -e -o pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
NP=${1:-2}
ROOT=$(pwd)
mkdir -p data/logs
n=0
run() {
    n=$((n + 1))
    name=$(printf '%02d' $n)_$(echo "$1" | sed 's|.*/||; s|\.py||')_$(echo "${*:2}" | tr ' ,' '__')
    log=data/logs/$name.log
    echo "$(date +%T) $*"
    if ! { echo "\$ python $*"; "$PY" "$@" 2>&1; } | sed "s|$ROOT/rig/\.\./|./|g; s|$ROOT/|./|g" > "$log"; then
        tail -20 "$log"; echo "failed: $*"; exit 1
    fi
}
run rig/table.py 6600 $NP
run rig/table.py 26400 $NP
run rig/table.py 105600 $NP
run rig/tube.py 6600 weights
run rig/rowsum.py 6600 0,0.6 $NP
run rig/tube.py 6600 final
run rig/deriv.py 6600 weights
run rig/rowsum.py 6600 0,0.6 $NP
run rig/deriv.py 6600 final
run rig/inner.py 6600 1e5
run rig/inner.py 26400 1e5 6600
run rig/inner.py 105600 1e5 6600
run rig/neck.py 6600 1e5 0.2
run rig/neck.py 6600 1e5 0.05 border
run rig/outer.py 6600 105600 0.2 0.004 $NP
run rig/outer.py 6600 105600 0.05 0.004 $NP border
run rig/fold.py 6600 1e5
run rig/general.py 6600
run rig/pair.py 6600
run paper/check_numbers.py
echo "$(date +%T) done"

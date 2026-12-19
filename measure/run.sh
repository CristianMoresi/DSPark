#!/usr/bin/env bash
# Hand the next turn to one binary per common row.
set -euo pipefail
sets=$(sed -n '1p' groups.txt)
layouts=$(sed -n '2p' groups.txt)
rotations=$(sed -n '3p' groups.txt)
python3 measure/turns.py
python3 measure/check.py "$sets" "$((rotations * layouts))" rows-*.txt

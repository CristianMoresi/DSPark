#!/usr/bin/env bash
# Alternate all families, then reverse the order. The third round
# starts in the middle. Preserve each reading and compare every hash.
set -euo pipefail
py=python3
suffix=""
if [ "$CXX" = cl ]; then py=python; suffix=.exe; fi
sets=$(sed -n '1p' groups.txt)
layouts=$(sed -n '2p' groups.txt)
rotations=$(sed -n '3p' groups.txt)
read -r -a keys <<< "$sets"
count=${#keys[@]}
status=0
for ((k=0; k<rotations; ++k)); do
    for ((i=1; i<=layouts; ++i)); do
        for ((j=0; j<count; ++j)); do
            p=$j
            if [ "$k" = 1 ]; then p=$((count - 1 - j)); fi
            if [ "$k" = 2 ]; then p=$(((j + count/2) % count)); fi
            name="${keys[$p]}-$i"
            echo "Reading $k $name"
            "./x_$name$suffix" > "rows-$name-$k.txt" || status=1
        done
    done
done
"$py" measure/check.py "$sets" "$((rotations * layouts))" rows-*.txt || status=1
exit "$status"

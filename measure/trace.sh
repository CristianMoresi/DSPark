#!/usr/bin/env bash
# Compare the three ramps which can finish the first interval on an edge.
set -eu
py=python3
if [ "$CXX" = cl ]; then py=python; fi
if [ ! -d trace ]; then "$py" measure/setup.py; fi
for f in trace table target; do
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -DTRACE -I "$f" measure/profiles.cpp -Feramp.exe
  else
    "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -DTRACE -I "$f" measure/profiles.cpp -o ramp.exe
  fi
  rc=0
  ./ramp.exe > "$f-ramp.txt" || rc=$?
  cat "$f-ramp.txt"
  test "$rc" = 0
  cp ramp.bin "$f-ramp.bin"
done
"$py" measure/proof.py

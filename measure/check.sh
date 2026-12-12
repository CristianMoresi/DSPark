#!/usr/bin/env bash
# The previous build is the control for all outputs, including changes
# of waveform and the previous pitch step.
set -eu
py=python3
if [ "$CXX" = cl ]; then py=python; fi
if [ ! -d vcold ]; then
  "$py" -m py_compile measure/*.py
  "$py" measure/forms.py
fi
for file in measure/*.sh; do bash -n "$file"; done
if [ ! -d old ]; then
  mkdir old
  git archive bdd4bdc4c205945bd39d9ce4c041fa110597983e Core | tar -x -C old
fi
cp -R tests old/
status=0
for variant in old . vcold vgate vwhole; do
  echo "Case $variant"
  for unit in profiles pulse; do
    if [ "$CXX" = cl ]; then
      cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$variant" "measure/$unit.cpp" -Feprobe.exe
    else
      "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$variant" "measure/$unit.cpp" -o probe.exe
    fi
    rc=0
    ./probe.exe > log.txt || rc=$?
    echo "$unit status $rc"
    if [ "$rc" != 0 ]; then status=1; fi
    if [ "$unit" = profiles ]; then
      test "$(wc -l < log.txt)" -eq 2040
      if [ "$variant" = old ]; then cp log.txt ref.txt; fi
      diff -u ref.txt log.txt || status=1
    else
      cat log.txt
      if [ "$variant" = old ]; then
        grep -Eq '^PULSE .*differences [1-9]' log.txt || status=1
      else
        if grep -Eq '(differences|states|order|flagged|invalid) [1-9]|^DIFF ' log.txt; then status=1; fi
        if [ "$variant" = . ]; then cp log.txt fixed.txt; fi
        diff -u fixed.txt log.txt || status=1
      fi
    fi
  done
  label=$variant
  if [ "$variant" = . ]; then label=tgt; fi
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -DCHECK_PULSE -DBUILD_WAVE=2 -DNO_REFS -DSET_ID=$label -I "$variant" measure/census.cpp -Fecontrols.exe
  else
    "$CXX" -std=gnu++20 -O2 $FLAGS -DCHECK_PULSE -DBUILD_WAVE=2 -DNO_REFS -DSET_ID=$label -I "$variant" measure/census.cpp -o controls.exe
  fi
  ./controls.exe >> sweep.txt
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$variant" "$variant/tests/main.cpp" "$variant/tests/TestCoreGenerators.cpp" -Fetest.exe
  else
    "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$variant" -pthread "$variant/tests/main.cpp" "$variant/tests/TestCoreGenerators.cpp" -o test.exe
  fi
  rc=0
  if [ "$variant" = old ]; then
    ./test.exe --prefix Oscillator_simultaneous_pitch_and_width_keep_the_incoming_step || rc=$?
    if [ "$rc" != 1 ]; then status=1; fi
  else
    ./test.exe || rc=$?
    if [ "$rc" != 0 ]; then status=1; fi
  fi
  echo "Status $rc"
done
"$py" measure/pulse_rows.py
exit "$status"

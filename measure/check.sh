#!/usr/bin/env bash
# The previous build is the control for all outputs, including changes
# of waveform outside the linear path.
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
  for unit in profiles line; do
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
      if grep -Eq '(differences|states) [1-9]|^(DIFF|SWITCH) ' log.txt; then status=1; fi
      if [ "$variant" != old ]; then
        if grep -Eq '^(LINE|SPANS|HISTORY|PAIRS) .*flagged [1-9]' log.txt; then status=1; fi
        if [[ "$TARGET" == clang-x64 || "$TARGET" == clang-v3 ]] && grep -Eq '^REVISIT .*flagged [1-9]' log.txt; then status=1; fi
      fi
      sed -E '/^CURVE /d;s/flagged [0-9]+/flagged X/g' log.txt > samples.txt
      if [ "$variant" = old ]; then
        cp samples.txt original.txt
        cp log.txt old_curves.txt
      else
        "$py" measure/returns.py old_curves.txt log.txt || status=1
      fi
      diff -u original.txt samples.txt || status=1
    fi
  done
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$variant" "$variant/tests/main.cpp" "$variant/tests/TestCoreGenerators.cpp" -Fetest.exe
  else
    "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$variant" -pthread "$variant/tests/main.cpp" "$variant/tests/TestCoreGenerators.cpp" -o test.exe
  fi
  rc=0
  if [ "$variant" = old ]; then
    ./test.exe --prefix Oscillator_stopped_linear_triangle_avoids_division_by_zero || rc=$?
    if [ "$TARGET" = clang-x64 ] && [ "$rc" != 1 ]; then status=1; fi
    echo "Old stop status $rc"
    rc=0
    ./test.exe --prefix Oscillator_linear_pitch_blocks_keep_the_next_analog_anchor || rc=$?
    if [ "$rc" != 1 ]; then status=1; fi
  else
    ./test.exe || rc=$?
    if [ "$rc" != 0 ]; then status=1; fi
  fi
  echo "Status $rc"
done
exit "$status"

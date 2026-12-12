#!/usr/bin/env bash
# The public branch has independent control issues under investigation.
# Check those exact results too and keep both sets of counts in the log.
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
# Exercise partial reads, slides and complete drains before timing.
seams_ok=1
for f in vprior . vcold vgate vwhole; do
  echo "Seams $f"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$f" measure/seams.cpp -Feseams.exe
  else
    "$CXX" -std=gnu++20 -O3 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$f" measure/seams.cpp -o seams.exe
  fi
  ./seams.exe || seams_ok=0
  if [ "$f" = vprior ]; then cp seams.bin prior.bin; fi
  cmp prior.bin seams.bin || seams_ok=0
  echo "Seam status $seams_ok"
done
test "$seams_ok" = 1
bash measure/trace.sh
for f in old . vcold vgate vwhole; do
  echo "Mode $f"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$f" "$f/tests/main.cpp" "$f/tests/TestCoreGenerators.cpp" -Fechecks.exe
  else
    "$CXX" -std=gnu++20 -O3 -Wall -Wextra -Wpedantic -Werror $FLAGS -pthread -I "$f" "$f/tests/main.cpp" "$f/tests/TestCoreGenerators.cpp" -o checks.exe
  fi
  code=0
  if [ "$f" = old ]; then
    ./checks.exe --prefix Oscillator_table_keeps_transients_between_equal_crossing_steps > old-checks.txt 2>&1 || code=$?
    cat old-checks.txt
    test "$code" = 1
    grep -Eq '^  table between crossings, peak difference 1[.]' old-checks.txt
  else
    ./checks.exe > new-checks.txt 2>&1 || code=$?
    cat new-checks.txt
    test "$code" = 0
    grep -Eq '^  table between crossings, .*block or phase differences 0' new-checks.txt
  fi
  echo "Test status $code"
  for unit in profiles watch limits edge; do
    if [ "$CXX" = cl ]; then
      cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$f" "measure/$unit.cpp" -Fe"$unit.exe"
    else
      "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$f" "measure/$unit.cpp" -o "$unit.exe"
    fi
    rc=0
    ./"$unit.exe" > "$unit.txt" || rc=$?
    echo "$unit status $rc"
    if [ "$unit" = limits ] || [ "$unit" = edge ]; then cat "$unit.txt"; fi
    if [ "$unit" = profiles ]; then
      echo "profiles $(wc -l < profiles.txt)"
      test "$(wc -l < profiles.txt)" -eq 2040
    fi
    if [ "$unit" = watch ]; then
      echo "watch $(wc -l < watch.txt)"
      rows=$(wc -l < watch.txt)
      test "$rows" -eq 94 || test "$rows" -eq 188
    fi
    if [ "$f" = old ]; then
      cp "$unit.txt" "old-$unit.txt"
      if [ "$unit" = edge ]; then cp held.bin original.bin; fi
    elif [ "$unit" = profiles ]; then
      "$py" measure/proof.py "$f"
    elif [ "$unit" = watch ]; then
      if [ "$f" = . ]; then cp watch.txt first-watch.txt; fi
      diff -u first-watch.txt watch.txt
    elif [ "$unit" = edge ]; then
      "$py" measure/compare.py "$f"
    else
      diff -u "old-$unit.txt" "$unit.txt"
    fi
    test "$rc" = 0
    echo "checked $unit $f"
  done
done

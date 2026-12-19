#!/usr/bin/env bash
# Verify both the independently prepared source and the actual work commit.
set -euo pipefail
py=python3
ext=s
if [ "$CXX" = cl ]; then py=python; ext=asm; fi
mkdir matched combined listings
git archive 27a51aba22f00f837a285bb753760fcf1cc93dee Core | tar -x -C matched
git archive HEAD Core | tar -x -C combined
# Verify both independent failures on the published baseline.
cp -R tests matched/
if [ "$CXX" = cl ]; then
  cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I matched matched/tests/main.cpp matched/tests/TestCoreGenerators.cpp -Feoriginal.exe
else
  "$CXX" -std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror $FLAGS -pthread -I matched matched/tests/main.cpp matched/tests/TestCoreGenerators.cpp -o original.exe
fi
for name in Oscillator_pulse_resolves_the_falling_edge_between_adjacent_phases Oscillator_pulse_uses_the_incoming_step_at_an_off_grid_fall; do
  rc=0
  ./original.exe --prefix "$name" > "checks-original-$name.txt" 2>&1 || rc=$?
  echo "Baseline $name status $rc"
  grep -E '^  pulse (sides|step)' "checks-original-$name.txt"
  test "$rc" = 1
done
levels="2 3"
if [ "$CXX" = cl ]; then levels=2; fi
wide=0
clean=0
if [[ "$FLAGS" == *x86-64-v3* ]]; then wide=1; fi
if [ "$FORM" = gcc-v3 ]; then clean=1; fi
grids=0
refusal=0
if [[ "$CXX" == g++ && "$wide" == 1 ]]; then grids=1; fi
check_input() {
  local inputs=$1 opt=$2 label=$3
  local output=checks-input-"$label"-"$opt".txt
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$inputs" measure/status.cpp -Festatus.exe
  else
    "$CXX" -std=gnu++20 -O"$opt" -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$inputs" measure/status.cpp -o status.exe
  fi
  ./status.exe > "$output"
  echo "Pitch requests $label $opt"
  grep -E '^(REQUESTS|BY_INPUT|PRODUCTS) ' "$output"
  awk -v tag="$label" '/^TRACE / { seen[$2, $3]++ }
  /^REQUESTS / {
    groups++
    if ($4 != ($3 ? 20480 : 61440) || $5 != seen[$2, $3]+0 || $6) bad++
  }
  /^BY_INPUT / {
    samples++
    if ($4 != ($3 ? 2717696 : 8153088)) bad++
    if (tag != "original" && ($5 || $6 || $7 || $8 > 1e-14)) bad++
    if (!$3 && ($9 || $10 || $11)) bad++
  }
  END { if (samples != groups || (groups != 2 && groups != 4) || bad) exit 1 }' "$output"
  if [[ "$FLAGS" == *x86-64-v3* ]]; then
    local require=$clean
    awk -v tag="$label" -v clear="$require" '/^PRODUCTS / {
      n++
      if ($2 || $3 != 1048612 || $4 != 504 || $5 != 8268 || $6 || $7) bad++
      if ($8 != 0 && $8 != 1 && $8 != 16 && $8 != 17) bad++
      if (tag != "original" && clear && $8) bad++
    }
    END { if (n != 1 || bad) exit 1 }' "$output"
    if [ "$label" != original ]; then
      awk '/^PRODUCTS / {
        if (FILENAME == ARGV[1]) old = $8
        else if (($8 % 2 > old % 2) || (int($8 / 16) > int(old / 16))) bad++
      }
      END { if (bad) exit 1 }' "checks-input-original-$opt.txt" "$output"
    fi
  fi
  if [ "$label" != original ]; then
    # Compare each exception at the same request and processing stage.
    awk '/^TRACE / {
        if (FILENAME == ARGV[1]) {
            for (i = 5; i <= 7; ++i) previous[$2, $3, $4, i] = $i
        } else {
            for (i = 5; i <= 7; ++i) if ($i && $i != previous[$2, $3, $4, i]+0) bad++
        }
    }
    END { print "Additional request exceptions", bad+0; if (bad) exit 1 }' "checks-input-original-$opt.txt" "$output"
  fi
}
for level in $levels; do
  check_input matched "$level" original
done
git archive c44fd7607875c2758289b8ce9e1583ea83750a49 Core | tar -x -C matched
"$py" measure/forms.py "$FORM"
for level in $levels; do
for dir in matched combined; do
  check_input "$dir" "$level" "$dir"
  if [ "$dir" = combined ] && [ "$level" = 2 ]; then cp -R tests "$dir/"; fi
  echo "Source $dir-$level"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$dir" "$dir/tests/main.cpp" "$dir/tests/TestCoreGenerators.cpp" -Fechecks.exe
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$dir" measure/exceptional.cpp -Feedges.exe
  else
    "$CXX" -std=gnu++20 -O"$level" -Wall -Wextra -Wpedantic -Werror $FLAGS -pthread -I "$dir" "$dir/tests/main.cpp" "$dir/tests/TestCoreGenerators.cpp" -o checks.exe
    "$CXX" -std=gnu++20 -O"$level" -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$dir" measure/exceptional.cpp -o edges.exe
  fi
  ./checks.exe > "checks-tests-$dir-$level.txt" || { cat "checks-tests-$dir-$level.txt"; exit 1; }
  cat "checks-tests-$dir-$level.txt"
  grep -F "138 tests | 138 passed | 0 failed" "checks-tests-$dir-$level.txt" > /dev/null
  ./edges.exe > "checks-$dir-$level.txt"
  cat "checks-$dir-$level.txt"
  awk -v control="$dir" -v clear="$clean" -v wide="$wide" -v expected_grids="$grids" -v refusal="$refusal" '/^SIDES / {
    n++; if ($4 != 5712720) bad++
    if (control != "." && ($5 || $6 || $7 || $8 || $9 > 1e-14 || $10)) bad++
  }
  /^ORIGIN / {
    m++; if ($3 != 3500 || (control != "." && ($4 || $5 || $6 || $7))) bad++
  }
  /^INTERVALS / {
    v++; if ($3 != 4193280 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^MIDPOINTS / {
    r++; if ($3 != 10649600 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^ALIAS / {
    a++; if ($3 != 2662400 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^REPEATED / {
    z++; if ($3 != 11304960 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^LEVELS / {
    l++; if ($3 != 29362176 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^HALF_UNITS / {
    grids++
    if ($3 != 3145728 || $4 != refusal || $5 || $6 || $7) bad++
  }
  /^RATE_PRODUCTS / {
    rates++
    if ($3 != 786792 || $4 != 6324 || $5) bad++
    if (clear && $6) bad++
  }
  /^PRODUCTS / {
    products++
    if ($3 != 1048612 || $4 != 504 || $5 != 8268 || $6 || $7) bad++
    if (clear && $8) bad++
    if (!clear && $8 != 0 && $8 != 1 && $8 != 16 && $8 != 17) bad++
  }
  /^CYCLES / {
    cycles++; if ($3 != 14128560 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^CLEAR / {
    spans++; if ($3 != 11059200 || $4 || $5 || $6 || $7 > 1e-14 || $8) bad++
  }
  /^PAIRS / {
    pairs++; if ($3 != 32567172 || $4 || $5 || $6 || $7 > 1e-14 || $8) bad++
  }
  /^SHORT / {
    short_count++; if ($3 != 2558976 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^CLOSE / {
    close_count++; if ($3 != 9547776 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^SWITCH / {
    modes++; if ($3 != 21130200 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^ADJACENT / {
    q++; if ($3 != 15842304 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^CUTS / {
    h++; if ($3 != 18738000 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^FBOUNDS / {
    floats++; if ($3 != 14988240 || $4 || $5 || $6 || $7 > 6e-8 || $8) bad++
  }
  /^FPOINTS / {
    f++; if ($3 != 4163400 || (control != "." && ($4 || $5 || $6 || $7 > 6e-8 || $8))) bad++
  }
  /^MARKERS / {
    w++; if ($3 != 12490200 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  /^ENDPOINTS / {
    t++; if ($3 != 9732096 || (control != "." && ($4 || $5 || $6 || $7 > 1e-14 || $8))) bad++
  }
  END {
    print n, "pulse groups", bad+0, "issues";
    exit (m * expected_grids != grids || m * wide != rates || m * wide != products || m != cycles || m != spans || m != pairs || m != floats || m != short_count || m != close_count || m != modes || m != l || m != q || m != h || m != f || m != w || m != t || m != z || m != r || m != a || m != v || m * 4 != n || (n != 4 && n != 8) || bad > 0)
  }' "checks-$dir-$level.txt"
done
diff -q "checks-input-matched-$level.txt" "checks-input-combined-$level.txt"
diff -u "checks-matched-$level.txt" "checks-combined-$level.txt"
done
for kind in stream pulse; do
for dir in matched combined; do
  file="listings/$dir-$kind.$ext"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -Gy -bigobj -DCODE_SET=selected -DSOURCES=0 -DOSC_EXTRA_REF=0 -DROUNDS=8 -I "$dir" -c -FA -Fa"$file" -Folisting.obj measure/$kind.cpp
  else
    "$CXX" -std=gnu++20 -O2 $FLAGS -falign-functions=64 -DCODE_SET=selected -DSOURCES=0 -DOSC_EXTRA_REF=0 -DROUNDS=8 -I "$dir" -S measure/$kind.cpp -o "$file"
  fi
done
"$py" measure/order.py same "listings/matched-$kind.$ext" "listings/combined-$kind.$ext" > "listings/diff-$kind.txt"
grep '^SAME ' "listings/diff-$kind.txt"
done

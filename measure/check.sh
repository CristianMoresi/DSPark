#!/usr/bin/env bash
# The separate trees use the same relative file names in both listings.
set -eu
py=python3
ext=s
if [ "$CXX" = cl ]; then py=python; ext=asm; fi
mkdir matched combined listings
git archive 4fd6d4ce6bc919d2585d8f22a011129acce4eaba Core | tar -x -C matched
git archive HEAD Core | tar -x -C combined
"$py" measure/forms.py "$FORM"
for dir in matched combined; do
  cp -R tests "$dir/"
  echo "Source $dir"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$dir" "$dir/tests/main.cpp" "$dir/tests/TestCoreGenerators.cpp" -Fechecks.exe
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$dir" measure/limits.cpp -Febounds.exe
  else
    "$CXX" -std=gnu++20 -O3 -Wall -Wextra -Wpedantic -Werror $FLAGS -pthread -I "$dir" "$dir/tests/main.cpp" "$dir/tests/TestCoreGenerators.cpp" -o checks.exe
    "$CXX" -std=gnu++20 -O3 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$dir" measure/limits.cpp -o bounds.exe
  fi
  ./checks.exe
  ./bounds.exe > "limits-$dir.txt"
  awk '/^bound / {n++; calls+=$5; if ($7 || $9 || $11 || $13) {print; bad++}} END {print n, "limits", calls, "blocks"; exit (n != 56 || bad > 0)}' "limits-$dir.txt"
done
diff -u limits-matched.txt limits-combined.txt
for mode in poly table; do
  table=""
  if [ "$mode" = table ]; then table="-DBUILD_TABLE"; fi
  for wave in 0 1 2 3 4; do
    for source in census one; do
      label="$mode-$wave-$source"
      for dir in matched combined; do
        file="listings/$dir-$label.$ext"
        if [ "$CXX" = cl ]; then
          cl -nologo -std:c++20 -EHsc -O2 -Gy -bigobj -DNO_REFS -DBUILD_WAVE=$wave $table -I "$dir" -c -FA -Fa"$file" -Folisting.obj "measure/$source.cpp"
        else
          "$CXX" -std=gnu++20 -O2 $FLAGS -falign-functions=64 -DNO_REFS -DBUILD_WAVE=$wave $table -I "$dir" -S "measure/$source.cpp" -o "$file"
        fi
      done
      "$py" measure/order.py same "listings/matched-$label.$ext" "listings/combined-$label.$ext" > "listings/diff-$label.txt"
      grep '^SAME listings' "listings/diff-$label.txt"
      grep -E '^SAME +differs .*([mM]oving|[hH]eld|[sS]tep|[sS]ample|processBlock|[cC]orner|[tT]riangle|[cC]ross|[pP]eriod)' "listings/diff-$label.txt" || true
    done
  done
done

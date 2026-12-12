#!/usr/bin/env bash
# Keep the separate controls, the integrated code and the published
# source in the same compiler invocation pattern.
set -eu
mkdir published
git archive bdd4bdc4c205945bd39d9ce4c041fa110597983e Core | tar -x -C published
for dir in published matched combined; do
  echo "Exceptional source $dir"
  if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -I "$dir" measure/exceptional.cpp -Fepositions.exe
  else
    "$CXX" -std=gnu++20 -O3 -Wall -Wextra -Wpedantic -Werror $FLAGS -I "$dir" measure/exceptional.cpp -o positions.exe
  fi
  ./positions.exe > "positions-$dir.txt"
  cat "positions-$dir.txt"
done
diff -u positions-matched.txt positions-combined.txt
awk '
  /^exceptional / {
    if (NR == FNR) {
      invalid[FNR] = $11
      zero[FNR] = $13
      overflow[FNR] = $15
      single[FNR] = $17
    } else {
      n++
      if ($7 != 11200 || $9 != 0 || $11 > invalid[FNR] || $13 > zero[FNR] ||
          $15 > overflow[FNR] || $17 > single[FNR]) { print; bad++ }
    }
  }
  END { print n, "groups of exceptional pitches"; exit ((n != 18 && n != 36) || bad > 0) }
' positions-published.txt positions-combined.txt

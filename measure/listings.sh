#!/usr/bin/env bash
# The same translation units and defines used for timing, stopping before
# linking. Include callees after comparing the instructions of the loops.
set -eu
py=python3
ext=s
if [ "$CXX" = cl ]; then py=python; ext=asm; fi
for source in one census; do
  for spec in poly-0 poly-1 poly-2 poly-3 poly-4 table-0 table-1 table-2 table-3 table-4; do
    wave=${spec#*-}
    table=""
    if [[ "$spec" == table-* ]]; then table=-DBUILD_TABLE; fi
    echo "Target $source $spec"
    for variant in main tgt; do
      inc=.
      if [ "$variant" = main ]; then inc=old; fi
      out="$source-$spec-$variant"
      if [ "$CXX" = cl ]; then
        cl -nologo -std:c++20 -EHsc -O2 $table -DBUILD_WAVE=$wave -DSET_ID=$variant -I "$inc" -c -FA -Fa"$out.asm" -Fo"$out.obj" measure/"$source".cpp
      else
        "$CXX" -std=gnu++20 -O2 $FLAGS -falign-functions=64 $table -DBUILD_WAVE=$wave -DSET_ID=$variant -I "$inc" -S measure/"$source".cpp -o "$out.s"
      fi
    done
    a="$source-$spec-main.$ext"
    b="$source-$spec-tgt.$ext"
    report="$source-$spec.txt.diff"
    "$py" measure/order.py same "$a" "$b" > "$report"
    head -n 25 "$report"
    for fn in renderHeldSamples renderMovingSamples nextStepSample nextSyncSample nextLineSample lineValueStep renderMovingLine renderLinePoly renderMovingSine renderSine; do
      "$py" measure/fndiff.py "$a" "$b" "$fn" 100 >> "$report"
    done
    grep '^FN a ' "$report" | grep -v ' 0 lines' | cut -c1-144 || true
    grep '^FD ' "$report" | head -n 24 || true
  done
done

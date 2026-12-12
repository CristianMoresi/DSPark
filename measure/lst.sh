#!/usr/bin/env bash
# The listings of measure/one.cpp for main's headers (the folder old) and the
# tree's: the analog triangle (wave 0), the square (2) and the linear
# triangle (4) under PolyBLEP, and the linear triangle on the table; in the
# harness's two loops (one function each) the 64-bit constants, bit
# operations and shifts of each (measure/imm.py), then the diff of main
# against the tree; and the PolyBLEP triangle's blocks of measure/census.cpp
# (renderPolyTriangle(), or renderPoly() where the triangle's block is in
# line), main against the tree.
#   lst.sh gcc|clang|msvc
set -u
kind=$1
py=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) py=python ;;
esac
march="${MARCH:-}"
ext=s
if [ "$kind" = msvc ]; then ext=asm; fi
sets="main tgt"
for build in poly-0 poly-2 poly-4 table-4; do
  mode=${build%-*}
  wave=${build#*-}
  tdef=""
  if [ "$mode" = table ]; then tdef="-DBUILD_TABLE"; fi
  for set in $sets; do
    inc=old
    if [ "$set" = tgt ]; then inc=vtgt; fi
    out=l_${set}_${mode}_$wave
    if [ "$kind" = msvc ]; then
      cl -nologo -std:c++20 -EHsc -O2 -DNO_REFS $tdef -DBUILD_WAVE=$wave -DSET_ID=$set -I "$inc" -c -FA -Fa$out.asm -Fo$out.obj measure/one.cpp > $out.log 2>&1
      rc=$?
    else
      cxx=g++
      if [ "$kind" = clang ]; then cxx=clang++; fi
      $cxx -std=gnu++20 -O2 $march -falign-functions=64 -DNO_REFS $tdef -DBUILD_WAVE=$wave -DSET_ID=$set -I "$inc" -S measure/one.cpp -o $out.$ext > $out.log 2>&1
      rc=$?
    fi
    if [ $rc -ne 0 ]; then echo "$out: no listing (exit $rc)"; tail -5 $out.log; fi
  done
  for fn in renderHeldSamples renderMovingSamples; do
    $py measure/imm.py $fn l_main_${mode}_$wave.$ext l_tgt_${mode}_$wave.$ext || echo "imm failed"
  done
  for fn in renderHeldSamples renderMovingSamples; do
    echo "== $mode wave $wave $fn: main against the tree"
    $py measure/fndiff.py l_main_${mode}_$wave.$ext l_tgt_${mode}_$wave.$ext $fn 400 || echo "fndiff failed"
  done
done
for set in main tgt; do
  inc=old
  if [ "$set" = tgt ]; then inc=vtgt; fi
  out=k_$set
  if [ "$kind" = msvc ]; then
    cl -nologo -std:c++20 -EHsc -O2 -DNO_REFS -DBUILD_WAVE=0 -DSET_ID=$set -I "$inc" -c -FA -Fa$out.asm -Fo$out.obj measure/census.cpp > $out.log 2>&1
    rc=$?
  else
    cxx=g++
    if [ "$kind" = clang ]; then cxx=clang++; fi
    $cxx -std=gnu++20 -O2 $march -falign-functions=64 -DNO_REFS -DBUILD_WAVE=0 -DSET_ID=$set -I "$inc" -S measure/census.cpp -o $out.$ext > $out.log 2>&1
    rc=$?
  fi
  if [ $rc -ne 0 ]; then echo "$out: no listing (exit $rc)"; tail -5 $out.log; fi
done
for fn in 18renderPolyTriangle 10renderPolyE ?renderPolyTriangle@ ?renderPoly@; do
  echo "== census $fn: main against the tree"
  $py measure/fndiff.py k_main.$ext k_tgt.$ext "$fn" 400 || echo "fndiff failed"
done

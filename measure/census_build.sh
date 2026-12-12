#!/usr/bin/env bash
# Builds measure/census.cpp for every waveform (BUILD_WAVE 0 to 4) and
# correction (PolyBLEP, the table), once per code set.
#   census_build.sh gcc|clang|msvc "<code sets>"
# A set is a family and a layout: main, main2, main3, main4 are main's
# headers (the folder old) in layouts 1 to 4; mainc to mainc4 the same from
# a copy of the harness under another name (measure/census_c.cpp); tgt to
# tgt4 the tree's headers. Layouts: with MSVC 0, 16, 32 or 48 bytes of code
# linked ahead (BUILD_PAD, first in the link order); with GCC and Clang functions aligned to 64, 128,
# 32 or 256 bytes (and with GCC loops to 32 in layout 2 and 64 in layout 4).
# The sets of RAMP_SETS take the ramp row by processBlock() with a
# FrequencyRamp. The names built go to built.txt.
set -u
kind=$1
sets=${2:-main main2}
ramp_sets=" ${RAMP_SETS:-tgt tgt2 tgt3 tgt4} "
# A family that is not main, mainc or tgt is the folder v<family> that
# measure/cvar.py makes.
# APPEND keeps the builds of an earlier call (a second set of modes).
if [ -z "${APPEND:-}" ]; then : > built.txt; fi
march="${MARCH:-}"
echo "target: ${march:-the default of the compiler}"
refs=""
noref="-DNO_REFS"
if [ "$kind" = msvc ]; then
  if [ -s adapt.obj ]; then refs="adapt.obj"; noref=""; fi
else
  if [ -s adapt.o ]; then refs="adapt.o"; noref=""; fi
fi
if [ -n "$refs" ]; then echo "the reference is linked"; else echo "no reference in these builds"; fi
cp measure/census.cpp measure/census_c.cpp
py=python3
ext=s
cxx="${CENSUS_CXX:-g++}"
link=()
extra=""
if [ "$kind" = msvc ]; then py=python; ext=asm; fi
if [ "$kind" = clang ]; then cxx=clang++; link=(-Wl,-order_file,order.txt); fi
if [ "$kind" = gcc ]; then extra=-ffunction-sections; link=(-Wl,-T,order.lds); fi
listings=()
dir=order-census
mkdir -p "$dir"
for family in main mainc tgt cold gate whole; do
  inc=old
  src=measure/census.cpp
  if [ "$family" = mainc ]; then src=measure/census_c.cpp; fi
  if [ "$family" = tgt ]; then inc=.; fi
  if [ -d "v$family" ]; then inc="v$family"; fi
  asm="$dir/loop_$family.$ext"
  listings+=("$asm")
  rc=0
  if [ "$kind" = msvc ]; then
    cl -nologo -std:c++20 -EHsc -O2 -Gy -DNO_REFS -DBUILD_WAVE=4 -DSET_ID=$family -I "$inc" -c -FA -Fa"$asm" -Foloop_$family.obj "$src" > loop_$family.log 2>&1 || rc=$?
  else
    "$cxx" -std=gnu++20 -O2 $march -falign-functions=64 $extra -DNO_REFS -DBUILD_WAVE=4 -DSET_ID=$family -I "$inc" -S "$src" -o "$asm" > loop_$family.log 2>&1 || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$family listing failed ($rc)"
    grep -m8 error loop_$family.log
    exit 1
  fi
  asm="$dir/harm_$family.$ext"
  listings+=("$asm")
  rc=0
  if [ "$kind" = msvc ]; then
    cl -nologo -std:c++20 -EHsc -O2 -Gy -DNO_REFS -DBUILD_WAVE=2 -DBUILD_TABLE -DSET_ID=$family -I "$inc" -c -FA -Fa"$asm" -Foharm_$family.obj "$src" > harm_$family.log 2>&1 || rc=$?
  else
    "$cxx" -std=gnu++20 -O2 $march -falign-functions=64 $extra -DNO_REFS -DBUILD_WAVE=2 -DBUILD_TABLE -DSET_ID=$family -I "$inc" -S "$src" -o "$asm" > harm_$family.log 2>&1 || rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "$family harmonic listing failed ($rc)"
    grep -m8 error harm_$family.log
    exit 1
  fi
done
"$py" measure/order.py order "${listings[@]}" > order_base.txt || exit 1
"$py" measure/layout.py "$kind" census setup || exit 1
"$py" measure/order.py same "$dir/loop_main.$ext" "$dir/loop_tgt.$ext" > "$dir/summary.txt" || exit 1
cp order.txt "$dir/"
for fn in renderHeldSamples renderHeldBlocks renderMovingSamples renderLinePoly; do
  "$py" measure/fndiff.py "$dir/loop_main.$ext" "$dir/loop_tgt.$ext" "$fn" 1800 >> "$dir/summary.txt" || exit 1
done
for family in cold gate whole; do
  "$py" measure/order.py same "$dir/loop_main.$ext" "$dir/loop_$family.$ext" > "$dir/$family.txt" || exit 1
  for fn in renderHeldBlocks renderMovingSamples renderLinePoly; do
    "$py" measure/fndiff.py "$dir/loop_main.$ext" "$dir/loop_$family.$ext" "$fn" 1800 >> "$dir/$family.txt" || exit 1
  done
done
grep '^FN ' "$dir/summary.txt" | cut -c1-120 || true

one() {
  local name=$1 inc=$2 src=$3 rc=0
  shift 3
  if [ "$kind" = msvc ]; then
    cl -nologo -std:c++20 -EHsc -O2 -Gy $noref "$@" -I "$inc" $src $refs -Fex_$name.exe -Foo_$name.obj -link -ORDER:@order.txt -MAP:x_$name.map > b_$name.log 2>&1
    rc=$?
  else
    local cxx="${CENSUS_CXX:-g++}"
    if [ "$kind" = clang ]; then cxx=clang++; fi
    $cxx -std=gnu++20 -O2 $march $extra $noref "$@" -I "$inc" $src $refs "${link[@]}" -o x_$name > b_$name.log 2>&1
    rc=$?
  fi
  if [ $rc -ne 0 ]; then
    echo "x_$name not built"
    grep -m12 -E "error" b_$name.log
    return 1
  fi
}

# Build independent executables in groups of three. Timing always runs
# serially and the names stay in the specified order.
ids=""
pending=0
finish_builds() {
  local pid rc=0
  for pid in $ids; do
    wait "$pid" || rc=1
  done
  ids=""
  pending=0
  if [ $rc -ne 0 ]; then exit 1; fi
}

layout() {
  local n=$1
  if [ "$kind" = msvc ]; then
    case $n in
      1) echo "" ;;
      2) echo "-DBUILD_PAD=2" ;;
      3) echo "-DBUILD_PAD=1" ;;
      4) echo "-DBUILD_PAD=3" ;;
    esac
    return
  fi
  case $n in
    1) echo "-falign-functions=64" ;;
    2) if [ "$kind" = gcc ] && [ "$cxx" = g++ ]; then echo "-falign-functions=128 -falign-loops=32"; else echo "-falign-functions=128"; fi ;;
    3) echo "-falign-functions=32" ;;
    4) if [ "$kind" = gcc ] && [ "$cxx" = g++ ]; then echo "-falign-functions=256 -falign-loops=64"; else echo "-falign-functions=256"; fi ;;
  esac
}

for mode in ${MODES:-poly table}; do
  tdef=""
  if [ "$mode" = table ]; then tdef="-DBUILD_TABLE"; fi
  for wave in ${WAVES:-0 1 2 3 4}; do
    for set in $sets; do
      family=${set%[234]}
      n=${set#$family}
      n=${n:-1}
      rdef=""
      case "$ramp_sets" in
        *" $set "*) rdef="-DHAS_RAMP" ;;
      esac
      case $family in
        main) inc=old; src=measure/census.cpp ;;
        mainc) inc=old; src=measure/census_c.cpp ;;
        tgt) inc=.; src=measure/census.cpp ;;
        *)
          if [ -d "v$family" ]; then inc="v$family"; src=measure/census.cpp
          else echo "no family for $set"; continue; fi ;;
      esac
      one "$set-$mode-$wave" $inc $src $tdef $rdef -DBUILD_WAVE=$wave -DSET_ID=$set $(layout $n) &
      ids="$ids $!"
      pending=$((pending + 1))
      echo "$set-$mode-$wave" >> built.txt
      if [ "$pending" -eq 3 ]; then finish_builds; fi
    done
  done
done
finish_builds
echo "built $(wc -l < built.txt)"
"$py" measure/layout.py "$kind" census read || exit 1

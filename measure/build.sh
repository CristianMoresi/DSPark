#!/usr/bin/env bash
# Keep one link order in all families, including a separate build
# of the unmodified sources. Verify the linked addresses after building.
set -euo pipefail
py=python3
kind=gcc
ext=s
split=-ffunction-sections
link=()
if [ "$CXX" = cl ]; then py=python; kind=msvc; ext=asm; fi
if [ "$RUNNER_OS" = macOS ]; then
    kind=clang
    split=""
    link=(-Wl,-order_file,order.txt)
fi
test "$(git rev-parse HEAD^)" = 79e1c6c5cd317d4ba77152c0d5cd7cfff0031c88
git diff --exit-code HEAD^ -- Core tests tools
mkdir old published order-census
git archive 27a51aba22f00f837a285bb753760fcf1cc93dee Core | tar -x -C published
git archive bdd4bdc4c205945bd39d9ce4c041fa110597983e Core | tar -x -C old
cp measure/stream.cpp measure/control.cpp
mkdir vprior
git archive 58b1a3d2700aef93e31db026e51109754b8b0f91 Core | tar -x -C vprior
sets="main prior prev combined mainc ref"
layouts=4
rotations=3
rounds=8
if [ "$kind" = msvc ]; then rotations=2; fi
if [ "$kind" = clang ]; then layouts=2; rotations=2; fi
if [ "$PILOT" = 1 ]; then layouts=1; rotations=1; rounds=2; fi
printf '%s\n' "$sets" "$layouts" "$rotations" > groups.txt
echo "Groups $sets layouts $layouts rotations $rotations trials $rounds"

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
    2) if [ "$CXX" = g++ ]; then echo "-falign-functions=128 -falign-loops=32"; else echo "-falign-functions=128"; fi ;;
    3) echo "-falign-functions=32" ;;
    4) if [ "$CXX" = g++ ]; then echo "-falign-functions=256 -falign-loops=64"; else echo "-falign-functions=256"; fi ;;
  esac
}


compile() {
    local setid=$1 number=$2 inc=. source=measure/stream.cpp extra=0 status=0
    local name="$1-$2" aim flags lib=""
    if [ "$kind" = gcc ]; then link=(-Wl,-T,order-"$number".lds); fi
    case "$setid" in
        main) inc=published ;;
        mainc) inc=published; source=measure/control.cpp ;;
        prev) inc=old ;;
        combined) inc=. ;;
        ref)
            inc=published
            extra=1
            lib="first.o second.o third.o fourth.o"
            if [ "$CXX" = cl ]; then lib="first.obj second.obj third.obj fourth.obj"; fi
            ;;
        *) inc="v$setid"; test -f "$inc/Core/Oscillator.h" ;;
    esac
    aim="order-census/loop_$setid.$ext"
    flags="-DSOURCES=$extra -DCODE_SET=$setid -DROUNDS=$rounds"
    if [ "$CXX" = cl ]; then
        local options=(-nologo -std:c++20 -EHsc -O2 -bigobj -W4 -WX -wd4324 -Gy)
        if [ "$number" = 0 ]; then
            cl "${options[@]}" -I "$inc" $flags -c -FA -Fa"$aim" -Fol_$name.obj "$source" > "build-$name.log" 2>&1 || status=$?
        else
            cl "${options[@]}" -I "$inc" $flags $(layout "$number") "$source" $lib -Fox_$name.obj -Fex_$name.exe -link -ORDER:@order.txt -MAP:x_$name.map > "build-$name.log" 2>&1 || status=$?
        fi
    else
        local options=(-std=gnu++20 -O2 -Wall -Wextra -Wpedantic -Werror)
        if [ "$number" = 0 ]; then
            "$CXX" "${options[@]}" $FLAGS $split -I"$inc" $flags -falign-functions=64 -S "$source" -o "$aim" > "build-$name.log" 2>&1 || status=$?
        else
            "$CXX" "${options[@]}" $FLAGS $split -I"$inc" $flags $(layout "$number") -c "$source" -o x_$name.o > "build-$name.log" 2>&1 || status=$?
            if [ "$status" -eq 0 ]; then
                "$CXX" x_$name.o $lib "${link[@]}" -o x_$name >> "build-$name.log" 2>&1 || status=$?
            fi
        fi
    fi
    if [ "$status" -ne 0 ]; then
        echo "Build error $name ($status)"
        grep -m8 -Ei 'error|undefined|failed' "build-$name.log" | cut -c1-180 || true
        return 1
    fi
}
pids=""
pending=0
flush_builds() {
    local pid status=0
    for pid in $pids; do wait "$pid" || status=1; done
    pids=""
    pending=0
    if [ "$status" -ne 0 ]; then exit 1; fi
}
queue_build() {
    compile "$1" "$2" &
    pids="$pids $!"
    pending=$((pending + 1))
    if [ "$pending" -eq 2 ]; then flush_builds; fi
}
listings=()
for family in $sets; do
    listings+=("order-census/loop_$family.$ext")
    queue_build "$family" 0
done
flush_builds
"$py" measure/order.py order "${listings[@]}" > order_base.txt
"$py" measure/layout.py "$kind" census setup
cp order.txt order-census/
for family in $sets; do
    "$py" measure/order.py same order-census/loop_main.$ext order-census/loop_$family.$ext >> order-census/summary.txt
done
grep '^SAME order-' order-census/summary.txt
for ((i=1; i<=layouts; ++i)); do
    for family in $sets; do
        echo "$family-$i" >> built.txt
        queue_build "$family" "$i"
    done
done
flush_builds
if [ "$kind" = clang ]; then "$py" measure/locations.py; fi
if [ "$kind" = msvc ]; then "$py" measure/positions.py; fi
if [ "$kind" = gcc ]; then "$py" measure/inside.py; fi
"$py" measure/layout.py "$kind" census read
echo "Built $(wc -l < built.txt)"

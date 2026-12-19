#!/usr/bin/env bash
# Retrieve the exact revisions. Only revision IDs and numeric results
# are included in the public output.
set -euo pipefail
decode() { printf '%s' "$1" | base64 -d; }
library() {
    local folder="$1" source="$2" rev="$3"
    git init -q "$folder"
    git -C "$folder" fetch --quiet --depth 1 "$(decode "$source")" "$rev" >> fetch.log 2>&1
    git -C "$folder" checkout -q --detach FETCH_HEAD >> fetch.log 2>&1
    test "$(git -C "$folder" rev-parse HEAD)" = "$rev"
    echo "source $rev"
}
mkdir rb
library ra "$REF_A" f4cfa7697095a28d292bff758beb51deb49b5a86
library "rb/$(decode "$REF_LD")" "$REF_L" d18def816c51d1da0c108236928b2bbd25c17481
library rc "$REF_B" 77bf9866b705ddffe4870b40020411cf9192cf3b
library rd "$REF_C" b813c798bd0c12e02c7b8f0abe4944fb17cb8458
library re "$REF_D" 62a88cab2278ac843765c986edfd4d7393ae3db2
decode "$ADAPT_A" > first.cpp
decode "$ADAPT_B" > second.cpp
decode "$ADAPT_C" > third.cpp
echo "Compiling interface 1"
if [ "$CXX" = cl ]; then
    cl -nologo -std:c++17 -EHsc -O2 -DTEST -D_USE_MATH_DEFINES -Ira -Irb -c first.cpp -Fofirst.obj > first.log 2>&1
    echo "Compiling interface 2"
    cl -nologo -std:c++20 -EHsc -O2 -Irc -c second.cpp -Fosecond.obj > second.log 2>&1
    echo "Compiling interface 3"
    cl -nologo -std:c++20 -EHsc -O2 -I"rd/$(decode "$REF_CD")" -Ire/include -c third.cpp -Fothird.obj > third.log 2>&1
else
    "$CXX" -std=c++17 -O2 $FLAGS -DTEST -Ira -Irb -c first.cpp -o first.o > first.log 2>&1
    echo "Compiling interface 2"
    "$CXX" -std=c++20 -O2 $FLAGS -Irc -c second.cpp -o second.o > second.log 2>&1
    echo "Compiling interface 3"
    "$CXX" -std=c++20 -O2 $FLAGS -I"rd/$(decode "$REF_CD")" -Ire/include -c third.cpp -o third.o > third.log 2>&1
fi
echo "Three interfaces built"
library rf "$REF_F" 442aacb3b993358e93074d3a7f704dac25de356c
decode "$ADAPT_F" > fourth.cpp
echo "Compiling interface 4"
if [ "$CXX" = cl ]; then
    cl -nologo -std:c++20 -EHsc -O2 -c fourth.cpp -Fofourth.obj > fourth.log 2>&1
else
    "$CXX" -std=c++20 -O2 $FLAGS -c fourth.cpp -o fourth.o > fourth.log 2>&1
fi
decode "$ADAPT_G" > fifth.cpp
"$CXX" -std=c++20 -O2 $FLAGS -ffp-exception-behavior=maytrap -c fifth.cpp -o fifth.o > fifth.log 2>&1
echo "Interface ready"

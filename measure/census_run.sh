#!/usr/bin/env bash
# Runs every build of built.txt, the given number of passes in turn, and
# prints the tables.
#   census_run.sh [passes]
set -u
exe=""
py=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) exe=.exe; py=python ;;
esac
passes=${1:-3}
for pass in $(seq 1 $passes); do
  ./poles$exe >> poles.txt || exit 1
  for x in $(cat built.txt); do
    ./x_$x$exe >> rows.txt || exit 1
  done
done
echo "rows $(grep -c '^CE ' rows.txt), builds ended $(grep -c '^CEND' rows.txt)"
grep "^SZ " rows.txt | sort -u
grep '^INIT ' poles.txt

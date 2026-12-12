#!/usr/bin/env bash
# Runs every build of built.txt, the given number of passes in turn, and
# leaves the complete rows for verify.py.
#   census_run.sh [passes]
set -eu
exe=""
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) exe=.exe ;;
esac
passes=${1:-3}
for pass in $(seq 1 $passes); do
  for x in $(cat built.txt); do
    ./x_$x$exe >> rows.txt
  done
done
echo "rows $(grep -c '^CE ' rows.txt), builds ended $(grep -c '^CEND' rows.txt)"
grep "^SZ " rows.txt | sort -u

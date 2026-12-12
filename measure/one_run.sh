#!/usr/bin/env bash
# Runs every build of built_one.txt, the given number of passes in turn, and
# prints the tables.
#   one_run.sh [passes]
set -u
exe=""
py=python3
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) exe=.exe; py=python ;;
esac
passes=${1:-3}
for pass in $(seq 1 $passes); do
  for x in $(cat built_one.txt); do
    ./y_$x$exe >> ones.txt || echo "y_$x failed"
  done
done
echo "rows $(grep -c '^ON ' ones.txt), builds ended $(grep -c '^ONEND' ones.txt)"
grep "^SZ " ones.txt | sort -u
$py measure/one_agg.py ones.txt

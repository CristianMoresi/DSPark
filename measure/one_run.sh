#!/usr/bin/env bash
# Runs every build of built_one.txt, the given number of passes in turn, and
# leaves the complete rows for verify.py.
#   one_run.sh [passes]
set -eu
exe=""
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) exe=.exe ;;
esac
passes=${1:-3}
for pass in $(seq 1 $passes); do
  for x in $(cat built_one.txt); do
    ./y_$x$exe >> ones.txt
  done
done
echo "rows $(grep -c '^ON ' ones.txt), builds ended $(grep -c '^ONEND' ones.txt)"
grep "^SZ " ones.txt | sort -u

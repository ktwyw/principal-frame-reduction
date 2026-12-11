#!/bin/bash
# Run every independent check in this folder and write the output to recheck_log.txt (about 30-40 min on 2 cores).
cd "$(dirname "$0")"
: > recheck_log.txt
for f in check_*.py; do
  echo "===== $f" | tee -a recheck_log.txt
  python3 -W ignore "$f" 2>&1 | tee -a recheck_log.txt
done

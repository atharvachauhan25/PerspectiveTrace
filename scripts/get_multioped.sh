#!/usr/bin/env bash
# Downloads MultiOpEd into data/raw/ (gitignored). The upstream repo has no license file:
# never commit or redistribute the CSV.
set -euo pipefail
mkdir -p data/raw
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/CogComp/MultiOpEd.git "$tmp/MultiOpEd"
cp "$tmp/MultiOpEd/data/MultiOpEd.csv" data/raw/
rm -rf "$tmp"
echo "expected SHA-1: 154970e842cf257390d26fd9f86a84efde9be089"
python - <<'PY'
import hashlib; print("actual   SHA-1:", hashlib.sha1(open("data/raw/MultiOpEd.csv","rb").read()).hexdigest())
PY

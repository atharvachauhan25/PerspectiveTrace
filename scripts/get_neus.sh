#!/usr/bin/env bash
# Downloads the NeuS / AllSides article file into data/raw/ (gitignored) for the 3-way protocol (E5).
# Source: HLTCHKUST/framing-bias-metric (Lee et al., NAACL 2022). Never commit or redistribute the JSON.
set -euo pipefail
mkdir -p data/raw
curl -fsSL -o data/raw/neus_allsides.json \
  https://raw.githubusercontent.com/HLTCHKUST/framing-bias-metric/main/data/naacl2022_filtered_allsides_article.json
echo "expected SHA-1: 8f31da936ce5434100c504c34959eb5ebfc3afcd"
python - <<'PY'
import hashlib; print("actual   SHA-1:", hashlib.sha1(open("data/raw/neus_allsides.json","rb").read()).hexdigest())
PY

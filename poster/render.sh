#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
google-chrome --headless --disable-gpu --no-pdf-header-footer --print-to-pdf=poster/PerspectiveTrace_Poster_A0.pdf poster/index.html
pdftoppm -png -r 90 -singlefile poster/PerspectiveTrace_Poster_A0.pdf poster/preview_a0

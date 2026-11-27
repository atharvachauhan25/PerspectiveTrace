# Windows version of get_neus.sh. Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\get_neus.ps1
# Source: HLTCHKUST/framing-bias-metric (Lee et al., NAACL 2022). Never commit or redistribute the JSON.
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path data\raw | Out-Null
$url = "https://raw.githubusercontent.com/HLTCHKUST/framing-bias-metric/main/data/naacl2022_filtered_allsides_article.json"
Invoke-WebRequest -Uri $url -OutFile data\raw\neus_allsides.json
Write-Host "expected SHA-1: 8f31da936ce5434100c504c34959eb5ebfc3afcd"
Write-Host ("actual   SHA-1: " + (Get-FileHash data\raw\neus_allsides.json -Algorithm SHA1).Hash.ToLower())

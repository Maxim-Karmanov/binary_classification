param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$siteCacheDir = Join-Path $repoRoot ".dvc\\site-cache"

New-Item -ItemType Directory -Force -Path $siteCacheDir | Out-Null
$env:DVC_SITE_CACHE_DIR = (Resolve-Path $siteCacheDir).Path

& python -m dvc @Args

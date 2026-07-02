param(
    [string]$EnvFile = ".env"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $EnvFile)) {
    throw "Missing $EnvFile. Copy .env.example to .env first."
}

$envMap = @{}
Get-Content -LiteralPath $EnvFile | ForEach-Object {
    if ($_ -match '^\s*#' -or $_ -match '^\s*$') {
        return
    }

    $parts = $_ -split '=', 2
    if ($parts.Length -eq 2) {
        $envMap[$parts[0].Trim()] = $parts[1].Trim()
    }
}

if (-not $envMap.ContainsKey("DVC_BUCKET")) {
    throw "DVC_BUCKET is missing in $EnvFile."
}

if (-not $envMap.ContainsKey("DVC_ENDPOINT_URL")) {
    throw "DVC_ENDPOINT_URL is missing in $EnvFile."
}

if (-not $envMap.ContainsKey("MINIO_ROOT_USER")) {
    throw "MINIO_ROOT_USER is missing in $EnvFile."
}

if (-not $envMap.ContainsKey("MINIO_ROOT_PASSWORD")) {
    throw "MINIO_ROOT_PASSWORD is missing in $EnvFile."
}

$dvcScript = Join-Path $PSScriptRoot "dvc.ps1"

& $dvcScript remote add -f minio "s3://$($envMap['DVC_BUCKET'])"
& $dvcScript remote default minio
& $dvcScript remote modify minio endpointurl $envMap["DVC_ENDPOINT_URL"]
& $dvcScript remote modify --local minio access_key_id $envMap["MINIO_ROOT_USER"]
& $dvcScript remote modify --local minio secret_access_key $envMap["MINIO_ROOT_PASSWORD"]

Write-Host "DVC remote 'minio' configured."

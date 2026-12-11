# Packs what the pod needs (server + pod scripts + docs) into livepersona-pod.tar.gz.
# Run from anywhere:  powershell -ExecutionPolicy Bypass -File pod\pack.ps1
# Then upload it to the pod and unpack into /workspace/livepersona (see README.md).
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$out = Join-Path $root "livepersona-pod.tar.gz"
if (-not (Test-Path (Join-Path $root "server\web\index.html"))) {
    Write-Warning "server\web is missing; run 'npm run build' in client\ first to include the /debug/ browser client."
}
# Shell scripts must have Unix (LF) line endings or bash fails with errors like
# "set: pipefail\r: invalid option". Normalise them before packing.
$utf8NoBom = New-Object System.Text.UTF8Encoding $false
Get-ChildItem (Join-Path $root "pod") -Filter *.sh | ForEach-Object {
    $text = [System.IO.File]::ReadAllText($_.FullName)
    if ($text.Contains("`r")) {
        [System.IO.File]::WriteAllText($_.FullName, $text.Replace("`r`n", "`n").Replace("`r", "`n"), $utf8NoBom)
        Write-Host "Fixed Windows line endings in pod\$($_.Name)"
    }
}
Push-Location $root
try {
    # Windows' bsdtar explicitly: Git's GNU tar (if first on PATH) reads "C:\…" (drive-letter paths) as a remote host.
    $tar = Join-Path $env:SystemRoot "System32\tar.exe"
    if (Test-Path $out) { Remove-Item $out }
    & $tar -czf $out --exclude=.venv --exclude=__pycache__ --exclude=.pytest_cache --exclude=*.pyc `
        --exclude=*memory*.json* --exclude=livepersona-files `
        server pod docs/ARCHITECTURE.md docs/CONFIGURATION.md docs/PROTOCOL.md README.md LICENSE
} finally {
    Pop-Location
}
Write-Host "Created $out ($([math]::Round((Get-Item $out).Length / 1KB)) KB)"

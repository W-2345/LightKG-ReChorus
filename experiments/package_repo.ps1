$ErrorActionPreference = 'Stop'

$workspace = Split-Path -Parent $PSScriptRoot
$repo = Join-Path $workspace 'deliverables\LightKG-ReChorus'
if (Test-Path -LiteralPath $repo) {
    throw "Refusing to overwrite existing generated repository: $repo"
}

New-Item -ItemType Directory -Force -Path $repo | Out-Null

$source = Join-Path $workspace 'work\ReChorus1.0\src'
$sourceTarget = Join-Path $repo 'src'
& robocopy.exe $source $sourceTarget /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP | Out-Null
if ($LASTEXITCODE -ge 8) {
    throw "robocopy failed while copying ReChorus source (exit $LASTEXITCODE)"
}

Copy-Item -LiteralPath (Join-Path $workspace 'deliverables\README.md') -Destination (Join-Path $repo 'README.md')
Copy-Item -LiteralPath (Join-Path $workspace 'deliverables\requirements.txt') -Destination (Join-Path $repo 'requirements.txt')
Copy-Item -LiteralPath (Join-Path $workspace 'work\ReChorus1.0\LICENSE') -Destination (Join-Path $repo 'LICENSE')
Copy-Item -LiteralPath (Join-Path $workspace 'deliverables\report') -Destination (Join-Path $repo 'report') -Recurse
Copy-Item -LiteralPath (Join-Path $workspace 'deliverables\提交说明.md') -Destination (Join-Path $repo '提交说明.md')

New-Item -ItemType Directory -Force -Path (Join-Path $repo 'experiments'), (Join-Path $repo 'results') | Out-Null
Get-ChildItem -LiteralPath (Join-Path $workspace 'experiments') -File |
    Where-Object { $_.Extension -in @('.py', '.ps1') } |
    Copy-Item -Destination (Join-Path $repo 'experiments')
Copy-Item -Path (Join-Path $workspace 'deliverables\results\*') -Destination (Join-Path $repo 'results') -Recurse

@'
__pycache__/
*.pyc
*.pyo
data/**/*.pkl
work/
log/
model/
.lo_profile_*/
'@ | Set-Content -Encoding UTF8 (Join-Path $repo '.gitignore')

$zip = Join-Path $workspace 'deliverables\LightKG-ReChorus.zip'
if (Test-Path -LiteralPath $zip) {
    throw "Refusing to overwrite existing archive: $zip"
}
Compress-Archive -LiteralPath $repo -DestinationPath $zip

Write-Host "Prepared repository: $repo"
Write-Host "Prepared archive:    $zip"

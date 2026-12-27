$ErrorActionPreference = "Stop"

$ZipUrl = if ($env:SAIL_ZIP_URL) { $env:SAIL_ZIP_URL } else { "https://github.com/madhyn/sail/archive/refs/heads/main.zip" }
$InstallDir = if ($env:SAIL_HOME) { $env:SAIL_HOME } else { Join-Path $env:LOCALAPPDATA "sail" }
$BinDir = Join-Path $InstallDir "bin"

$PyCmd = $null
foreach ($cand in @("python", "py")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd -and ($cmd.Source -notlike "*WindowsApps*")) {
        $ver = & $cand -c "import sys; print(sys.version_info[0])" 2>$null
        if ($LASTEXITCODE -eq 0 -and "$ver".Trim() -eq "3") {
            $PyCmd = $cand
            break
        }
    }
}
if (-not $PyCmd) {
    Write-Host "[sail] Python 3 nao encontrado (ignorando atalho da Microsoft Store). Instalando via winget..."
    winget install -e --id Python.Python.3.12 --accept-source-agreements --accept-package-agreements
    Write-Host "[sail] reabra o PowerShell e rode o comando novamente."
    return
}

Write-Host "[sail] baixando $ZipUrl (sem precisar de git)..."
$TmpZip = Join-Path $env:TEMP "sail-main.zip"
$TmpExtract = Join-Path $env:TEMP "sail-extract"
if (Test-Path $TmpZip) { Remove-Item -Force $TmpZip }
if (Test-Path $TmpExtract) { Remove-Item -Recurse -Force $TmpExtract }

Invoke-WebRequest -Uri $ZipUrl -OutFile $TmpZip -UseBasicParsing
Expand-Archive -Path $TmpZip -DestinationPath $TmpExtract -Force

$SrcDir = Get-ChildItem -Path $TmpExtract -Directory | Select-Object -First 1
if (-not $SrcDir) { throw "Falha ao extrair arquivo ZIP." }

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Get-ChildItem -Path $SrcDir.FullName -Force | ForEach-Object {
    $Dest = Join-Path $InstallDir $_.Name
    if (Test-Path $Dest) { Remove-Item -Recurse -Force $Dest }
    Copy-Item -Recurse -Force $_.FullName $Dest
}
Remove-Item -Force $TmpZip
Remove-Item -Recurse -Force $TmpExtract

Write-Host "[sail] criando venv..."
& $PyCmd -m venv (Join-Path $InstallDir ".venv")
$VenvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
$VenvPip = Join-Path $InstallDir ".venv\Scripts\pip.exe"
& $VenvPy -m pip install -q --upgrade pip
& $VenvPy -m pip install -q -e $InstallDir

New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
$CmdName = "sail"
if ((Get-Command sail -ErrorAction SilentlyContinue) -and ((Get-Command sail).Source -notlike "*$InstallDir*")) {
    $CmdName = "sail-ai"
    Write-Host "[sail] 'sail' ja existe -> instalando como 'sail-ai'"
}

$WrapperPath = Join-Path $BinDir "$CmdName.cmd"
"@echo off`r`n`"$VenvPy`" -m sail_cli.main %*" | Set-Content -Path $WrapperPath -Encoding ASCII

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$BinDir*") {
    [Environment]::SetEnvironmentVariable("Path", "$UserPath;$BinDir", "User")
    $env:Path = "$env:Path;$BinDir"
    Write-Host "[sail] adicionado ao PATH: $BinDir"
}

Write-Host "[sail] pronto! execute: $CmdName  (ou: $CmdName --yolo)"

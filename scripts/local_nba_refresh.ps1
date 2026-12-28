param(
    [switch]$NoPush
)

# Runs on a residential-IP Windows machine because stats.nba.com blocks
# GitHub-hosted runner IPs. Schedule with Task Scheduler a few times per day;
# it refreshes nba_api snapshots, records cache_snapshot_meta.json, commits,
# and pushes to origin/main. The GitHub workflow skips nba_api and keeps
# refreshing ESPN/SDV plus closing lines.

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $repo

$logDir = Join-Path $env:TEMP 'nba_local_refresh'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir 'refresh.log'

function Write-Log([string]$Message) {
    $line = "{0} {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'), $Message
    Add-Content -Path $logFile -Value $line -Encoding utf8
    Write-Output $line
}

function Invoke-LoggedExternal {
    param(
        [string]$FilePath,
        [string[]]$Arguments
    )
    # Python logging writes to stderr. Windows PowerShell 5.1 treats native
    # stderr as a terminating error when ErrorActionPreference is Stop, so
    # relax it only around external commands and check the exit code ourselves.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $FilePath @Arguments *>> $logFile
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previous
    }
    return $code
}

try {
    Write-Log "Starting local nba_api refresh"
    $code = Invoke-LoggedExternal -FilePath 'python' -Arguments @(
        'main.py', 'refresh', '--advanced-stats-only'
    )
    if ($code -ne 0) {
        throw "python main.py refresh --advanced-stats-only failed with exit code $code"
    }
    Write-Log "Local nba_api refresh completed"

    if ($NoPush) {
        Write-Log "NoPush set; not committing or pushing"
        exit 0
    }

    $tracked = @(
        'data/raw/nba_api_base.csv',
        'data/raw/nba_api_advanced.csv',
        'data/raw/nba_api_four_factors.csv',
        'data/raw/nba_api_players.csv',
        'data/raw/nba_api_game_logs.csv',
        'data/raw/cache_snapshot_meta.json'
    )
    $code = Invoke-LoggedExternal -FilePath 'git' -Arguments (@('add', '--') + $tracked)
    if ($code -ne 0) {
        throw "git add failed with exit code $code"
    }
    $code = Invoke-LoggedExternal -FilePath 'git' -Arguments @(
        'diff', '--cached', '--quiet'
    )
    if ($code -eq 0) {
        Write-Log "No nba_api changes to commit"
        exit 0
    }

    $code = Invoke-LoggedExternal -FilePath 'git' -Arguments @(
        '-c', 'user.name=NBA Local Refresh',
        '-c', 'user.email=local-refresh@users.noreply.github.com',
        'commit', '-m', 'chore: local refresh nba_api stats [skip ci]'
    )
    if ($code -ne 0) {
        throw "git commit failed with exit code $code"
    }
    Write-Log "Committed refreshed nba_api stats"

    $pushed = $false
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $code = Invoke-LoggedExternal -FilePath 'git' -Arguments @(
            'pull', '--rebase', '--autostash', 'origin', 'main'
        )
        if ($code -ne 0) {
            [void](Invoke-LoggedExternal -FilePath 'git' -Arguments @(
                'rebase', '--abort'
            ))
            Start-Sleep -Seconds 5
            continue
        }
        $code = Invoke-LoggedExternal -FilePath 'git' -Arguments @(
            'push', 'origin', 'main'
        )
        if ($code -eq 0) {
            $pushed = $true
            break
        }
        Start-Sleep -Seconds 5
    }
    if (-not $pushed) {
        throw "git push failed after 3 attempts"
    }
    Write-Log "Pushed refreshed nba_api stats to origin/main"
    exit 0
}
catch {
    Write-Log ("FAILED: " + $_.Exception.Message)
    exit 1
}

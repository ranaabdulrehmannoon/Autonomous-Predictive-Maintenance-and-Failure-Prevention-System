<#
.SYNOPSIS
    Operate the PredMaint Docker Compose stack from Windows PowerShell.

.DESCRIPTION
    Thin wrapper around `docker compose`; every command it runs is printed first,
    so you can also type it yourself. Works in Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
    .\scripts\stack.ps1 init        # create/complete .env (secrets)
    .\scripts\stack.ps1 build       # build all images
    .\scripts\stack.ps1 up          # start everything and wait until healthy
    .\scripts\stack.ps1 status      # containers and health
    .\scripts\stack.ps1 logs backend
    .\scripts\stack.ps1 admin you@example.com "Your Name"
    .\scripts\stack.ps1 simulate    # stream simulated machines into the API
    .\scripts\stack.ps1 rebuild frontend
    .\scripts\stack.ps1 migrate
    .\scripts\stack.ps1 test        # Python regression suite against the dev database
    .\scripts\stack.ps1 down
    .\scripts\stack.ps1 reset       # DELETE all container data (asks for confirmation)
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("init", "build", "up", "down", "status", "logs", "migrate", "admin", "simulate",
                 "rebuild", "test", "reset", "urls", "help")]
    [string]$Command = "help",
    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Rest = @()
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step([string]$Exe, [string[]]$Arguments) {
    Write-Host "> $Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "'$Exe $($Arguments -join ' ')' failed with exit code $LASTEXITCODE" }
}

function Show-Urls {
    Write-Host ""
    Write-Host "Dashboard   http://localhost:3000"
    Write-Host "API         http://localhost:8000/docs   (health: /api/v1/health/ready, metrics: /metrics)"
    Write-Host "Grafana     http://localhost:3001        (GRAFANA_ADMIN_USER / GRAFANA_ADMIN_PASSWORD)"
    Write-Host "n8n         http://localhost:5678        (N8N_OWNER_EMAIL / N8N_OWNER_PASSWORD)"
    Write-Host "MLflow      http://localhost:5000"
    Write-Host "Mock sink   http://localhost:8025/_messages  (notifications 'sent' in development)"
}

switch ($Command) {
    "init"     { Invoke-Step "uv" @("run", "python", "scripts/init_env.py") }
    "build"    { Invoke-Step "docker" (@("compose", "build") + $Rest) }
    "up"       { Invoke-Step "docker" @("compose", "up", "-d", "--wait"); Show-Urls }
    "down"     { Invoke-Step "docker" @("compose", "--profile", "simulator", "down") }
    "status"   { Invoke-Step "docker" @("compose", "ps", "--all") }
    "logs"     { Invoke-Step "docker" (@("compose", "logs", "--follow", "--tail", "200") + $Rest) }
    "migrate"  { Invoke-Step "docker" @("compose", "run", "--rm", "migrate") }
    "admin"    {
        if ($Rest.Count -lt 2) { throw "usage: .\scripts\stack.ps1 admin <email> <full name>" }
        Invoke-Step "docker" @("compose", "run", "--rm", "-it", "backend",
                               "predmaint-api", "create-admin", "--email", $Rest[0], "--name", $Rest[1])
    }
    "simulate" { Invoke-Step "docker" @("compose", "--profile", "simulator", "up", "-d", "simulator")
                 Write-Host "Follow it with: .\scripts\stack.ps1 logs simulator" }
    "rebuild"  {
        if ($Rest.Count -lt 1) { throw "usage: .\scripts\stack.ps1 rebuild <service>" }
        Invoke-Step "docker" (@("compose", "build") + $Rest)
        Invoke-Step "docker" (@("compose", "up", "-d", "--no-deps", "--wait") + $Rest)
    }
    "test"     {
        # The Python suite runs on the host against PostgreSQL published by the dev override.
        Invoke-Step "docker" @("compose", "-f", "docker-compose.yml", "-f", "docker-compose.dev.yml",
                               "up", "-d", "--wait", "postgres")
        Invoke-Step "uv" @("run", "python", "scripts/check.py")
    }
    "reset"    {
        Write-Host "This deletes the database, n8n, MLflow, Prometheus and Grafana volumes." -ForegroundColor Yellow
        Write-Host "Trained models, datasets and reports on disk (ml/artifacts, datasets, reports) are kept."
        $answer = Read-Host "Type RESET to continue"
        if ($answer -ne "RESET") { Write-Host "Cancelled."; break }
        Invoke-Step "docker" @("compose", "--profile", "simulator", "down", "--volumes", "--remove-orphans")
        Write-Host "Done. Start again with: .\scripts\stack.ps1 up"
    }
    "urls"     { Show-Urls }
    default    { Get-Help $PSCommandPath -Detailed }
}

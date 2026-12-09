# Печатает URL UI/API после docker compose -f docker-compose.web.yml up -d
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Get-PublishedPort([string]$service, [int]$containerPort) {
  $raw = docker compose -f docker-compose.web.yml port $service $containerPort 2>$null
  if (-not $raw) { return $null }
  # формат 0.0.0.0:54321 или [::]:54321
  if ($raw -match ":(\d+)\s*$") { return [int]$Matches[1] }
  return $null
}

$ui = Get-PublishedPort "ui" 80
$api = Get-PublishedPort "api" 8000

if (-not $ui) {
  Write-Host "UI не запущен. Сначала: docker compose -f docker-compose.web.yml up -d"
  exit 1
}

Write-Host "UI:  http://127.0.0.1:$ui"
if ($api) { Write-Host "API: http://127.0.0.1:$api/api/health" }
Write-Host "Открой UI в браузере — /api проксируется nginx."

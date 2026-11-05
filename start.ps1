
$ErrorActionPreference = "Stop"

$root = $PSScriptRoot

$aiDir = Join-Path $root "ai-service"
$backendDir = Join-Path $root "backend"
$frontendDir = Join-Path $root "frontend"

# Check required files
$required = @(
    "$aiDir\.venv\Scripts\Activate.ps1",
    "$aiDir\main.py",
    "$backendDir\package.json",
    "$frontendDir\package.json"
)

foreach ($file in $required) {
    if (-not (Test-Path $file)) {
        throw "Required file not found: $file"
    }
}

Write-Host "Starting QuantAI..." -ForegroundColor Green

# 1. AI Service
$aiCommand = "& '.\.venv\Scripts\Activate.ps1'; uvicorn main:app --port 8000"

Start-Process powershell.exe `
    -WorkingDirectory $aiDir `
    -ArgumentList "-NoExit -ExecutionPolicy Bypass -Command `"$aiCommand`""

# 2. Backend
$backendCommand = "npm run dev"

Start-Process powershell.exe `
    -WorkingDirectory $backendDir `
    -ArgumentList "-NoExit -ExecutionPolicy Bypass -Command `"$backendCommand`""

# 3. Frontend
$frontendCommand = "npm run dev"

Start-Process powershell.exe `
    -WorkingDirectory $frontendDir `
    -ArgumentList "-NoExit -ExecutionPolicy Bypass -Command `"$frontendCommand`""

Write-Host ""
Write-Host "All three startup terminals have been opened." -ForegroundColor Green
Write-Host "AI Service: http://localhost:8000"
Write-Host "Backend:    Check its startup log for the port."
Write-Host "Frontend:   Check its startup log for the URL."

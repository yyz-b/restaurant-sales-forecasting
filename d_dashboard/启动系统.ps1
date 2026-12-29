$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $pythonPath) {
    & $pythonPath -m streamlit run code/app.py
} else {
    Write-Host '请先创建虚拟环境并安装依赖，参见 README.md。'
    exit 1
}

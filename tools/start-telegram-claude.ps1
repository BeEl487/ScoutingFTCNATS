# Start Claude Code with the Scouting Telegram bot, in this repo.
#   .\tools\start-telegram-claude.ps1   (or double-click telegram_bot.bat)
# Keep the window open (minimised is fine): Telegram messages only reach Claude while it runs.
# If Claude exits or crashes, it restarts after 10 seconds. Close the window to stop it.
#
# Bot token and allowlist live outside the repo, in ~/.claude/channels/telegram-scouting/
# (.env holds TELEGRAM_BOT_TOKEN; never commit it). Separate from the music and video bots.

# Drop settings inherited from another Claude session, or Telegram won't connect.
Get-ChildItem Env: | Where-Object { $_.Name -match '^(CLAUDE_CODE_|CLAUDECODE$|CLAUDE_PID$|CLAUDE_AGENT_SDK|MCP_CONNECTION)' } |
    ForEach-Object { Remove-Item "Env:$($_.Name)" }

# Use the scouting bot's own token/allowlist.
$env:TELEGRAM_STATE_DIR = Join-Path $HOME ".claude\channels\telegram-scouting"

if (-not (Test-Path (Join-Path $env:TELEGRAM_STATE_DIR ".env"))) {
    Write-Host "No bot token yet. Put TELEGRAM_BOT_TOKEN=... in $env:TELEGRAM_STATE_DIR\.env" -ForegroundColor Red
    exit 1
}

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$host.UI.RawUI.WindowTitle = "Claude Scouting Telegram (keep open)"

$claude = (Get-Command claude -ErrorAction SilentlyContinue).Source
if (-not $claude) { $claude = Join-Path $HOME ".local\bin\claude.exe" }
if (-not (Test-Path $claude)) {
    Write-Host "Can't find Claude Code. Install it from https://claude.com/claude-code" -ForegroundColor Red
    exit 1
}

while ($true) {
    & $claude --channels plugin:telegram@claude-plugins-official @args
    Write-Host "Claude stopped. Restarting in 10 seconds (close this window to stop)..." -ForegroundColor Yellow
    Start-Sleep 10
}

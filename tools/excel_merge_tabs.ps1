# Copies generated tabs from the stats copy into the user's own workbook through Excel itself, so in-cell
# photos (Sheet1) and anything openpyxl can't keep are preserved. Only the named tabs are replaced.
# Safety: tabs missing in the source are skipped; an old tab is deleted only after its copy exists;
# a timestamped backup is made first (max 3 kept); if the file is locked/open elsewhere, exit 3 (retry later).
param(
  [string]$Src = "$env:USERPROFILE\OneDrive - Barker College\Scouting data - auto stats.xlsx",
  [string]$Dst = "$env:USERPROFILE\OneDrive - Barker College\Scouting data.xlsx",
  [string[]]$Tabs = @("Top teams", "Overview", "Picks", "Match log", "Rundown", "OPR-DPR", "Competition", "Autos", "Key"),
  [string]$BackupDir = "",
  [int]$KeepBackups = 3
)
$ErrorActionPreference = "Stop"
$Tabs = @($Tabs | ForEach-Object { $_ -split "," } | Where-Object { $_ })
if (-not $BackupDir) { $BackupDir = Join-Path (Split-Path $Dst) "." }
# 1. locked? (Excel holds an exclusive lock on an open workbook)
try { $fs = [System.IO.File]::Open($Dst, 'Open', 'ReadWrite', 'None'); $fs.Close() }
catch { "LOCKED: $Dst is open elsewhere"; exit 3 }
# 2. backup, keep newest $KeepBackups of ours
New-Item -ItemType Directory -Force $BackupDir | Out-Null
$stem = [IO.Path]::GetFileNameWithoutExtension($Dst)
$bk = Join-Path $BackupDir ("{0}.merge-backup-{1}.xlsx" -f $stem, (Get-Date -Format "yyyyMMdd-HHmmss"))
Copy-Item $Dst $bk
"backup: $bk"
Get-ChildItem $BackupDir -Filter "$stem.merge-backup-*.xlsx" | Sort-Object LastWriteTime -Descending | Select-Object -Skip $KeepBackups | Remove-Item -Force
# 3. merge
$before = @(Get-Process EXCEL -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
$xl = New-Object -ComObject Excel.Application
$xl.DisplayAlerts = $false; $xl.Visible = $false
$rc = 0
try {
  $s = $xl.Workbooks.Open($Src, 0, $true)
  $d = $xl.Workbooks.Open($Dst)
  function Find-Sheet($wb, $name) { foreach ($ws in $wb.Worksheets) { if ($ws.Name -eq $name) { return $ws } }; return $null }
  foreach ($t in $Tabs) {
    if ($t -eq "Sheet1") { "skip Sheet1 (never touched)"; continue }
    $new = Find-Sheet $s $t
    if (-not $new) { "skip $t (not in source)"; continue }
    $old = Find-Sheet $d $t
    if ($old) { $new.Copy($old) } else { $new.Copy([Type]::Missing, $d.Worksheets.Item($d.Worksheets.Count)) }
    $copy = $d.Worksheets.Item($(if ($old) { $old.Index - 1 } else { $d.Worksheets.Count }))
    if (-not $copy) { "copy of $t failed; old tab kept"; continue }
    if ($old) { $old.Delete(); $copy.Name = $t }
    "copied $t"
  }
  $d.Save(); "saved"
  $names = @(); foreach ($ws in $d.Worksheets) { $names += $ws.Name }; "tabs: " + ($names -join ", ")
  $d.Close($true); $s.Close($false)
} catch { "ERROR: $_"; $rc = 1; try { $d.Close($false) } catch {}; try { $s.Close($false) } catch {} }
finally { $xl.Quit(); [System.Runtime.InteropServices.Marshal]::ReleaseComObject($xl) | Out-Null }
[GC]::Collect(); [GC]::WaitForPendingFinalizers(); Start-Sleep -Seconds 8
Get-Process EXCEL -ErrorAction SilentlyContinue | Where-Object { $before -notcontains $_.Id -and -not $_.MainWindowTitle } | Stop-Process -Force -ErrorAction SilentlyContinue
exit $rc

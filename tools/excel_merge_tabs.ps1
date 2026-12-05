# Copies the generated tabs from the stats copy into the user's own workbook through Excel itself,
# so in-cell photos and anything else openpyxl can't keep are preserved. Replaces only these tabs.
param(
  [string]$Src = "$env:USERPROFILE\OneDrive - Barker College\Scouting data - auto stats.xlsx",
  [string]$Dst = "$env:USERPROFILE\OneDrive - Barker College\Scouting data.xlsx",
  [string[]]$Tabs = @("Competition", "Picks", "Match log", "Autos", "Key")
)
$xl = New-Object -ComObject Excel.Application
$xl.DisplayAlerts = $false; $xl.Visible = $false
try {
  $s = $xl.Workbooks.Open($Src, 0, $true)
  $d = $xl.Workbooks.Open($Dst)
  foreach ($t in $Tabs) {
    $have = $null; foreach ($ws in $d.Worksheets) { if ($ws.Name -eq $t) { $have = $ws } }
    if ($have) { $have.Delete() }
    $s.Worksheets.Item($t).Copy([Type]::Missing, $d.Worksheets.Item($d.Worksheets.Count))
    "copied $t"
  }
  $d.Save(); "saved"
  $names = @(); foreach ($ws in $d.Worksheets) { $names += $ws.Name }; "tabs: " + ($names -join ", ")
  $d.Close($true); $s.Close($false)
} finally { $xl.Quit(); [System.Runtime.InteropServices.Marshal]::ReleaseComObject($xl) | Out-Null }

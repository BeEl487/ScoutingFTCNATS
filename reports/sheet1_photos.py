"""Insert robot photos into Sheet1's Photos column (G) ONLY for rows that have no photo yet.

    python -m reports.sheet1_photos --xlsx "<workbook>"            # dry run: lists what would be inserted
    python -m reports.sheet1_photos --xlsx "<workbook>" --apply    # backup, then insert via Excel COM

A row "has a photo" if its Photos cell carries an in-cell picture (cell has a `vm=` rich-value attribute in
the sheet XML; openpyxl shows these as '#VALUE!' and cannot read them), if the cell holds any other value, or
if a floating picture already sits on that cell. Those rows are never touched. Pictures are added as floating
pictures fitted inside the cell (aspect kept, Excel "move and size with cells"), named photo_<team>. Row heights,
other cells and existing pictures are not changed. A timestamped backup copy is written next to the workbook
first. Close the workbook in Excel (or let OneDrive finish syncing) before --apply.
Writes data/scouting/robot_photos/missing_in_sheet1.csv on every run.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PHOTOS = ROOT / "data" / "scouting" / "robot_photos"
DEFAULT_XLSX = Path(r"C:/Users/minim/OneDrive - Barker College/Scouting data.xlsx")
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "p": "http://schemas.openxmlformats.org/package/2006/relationships"}
PHOTO_COL = "G"


def sheet_rows(xlsx: Path, sheet: str = "Sheet1"):
    """-> list of dict(row, team, has_incell_picture, g_value) for rows with a team in column A."""
    z = zipfile.ZipFile(xlsx)
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = next(s.get("{%s}id" % NS["r"]) for s in wb.find("m:sheets", NS) if s.get("name") == sheet)
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = next(r.get("Target") for r in rels if r.get("Id") == rid)
    sx = ET.fromstring(z.read("xl/" + target.lstrip("/").replace("xl/", "")))
    sst = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            sst.append("".join(t.text or "" for t in si.iter("{%s}t" % NS["m"])))
    out = []
    for row in sx.find("m:sheetData", NS):
        r = int(row.get("r"))
        if r == 1:
            continue
        cells = {re.match(r"[A-Z]+", c.get("r")).group(): c for c in row}

        def val(c):
            if c is None:
                return None
            v = c.find("m:v", NS)
            if v is None:
                return None
            return sst[int(v.text)] if c.get("t") == "s" else v.text
        a = val(cells.get("A"))
        m = re.match(r"\s*(\d{4,6})", a or "")
        if not m:
            continue
        g = cells.get(PHOTO_COL)
        out.append(dict(row=r, team=int(m.group(1)), inline_pic=bool(g is not None and g.get("vm")),
                        g_value=val(g) if g is not None and not g.get("vm") else None))
    return out


def plan(xlsx: Path):
    rows = sheet_rows(xlsx)
    res = []
    for r in rows:
        photo = PHOTOS / f"{r['team']}.jpg"
        has = r["inline_pic"] or bool(r["g_value"])
        res.append({**r, "has_photo": has, "have_new_photo": photo.exists(), "photo": str(photo)})
    return res


def write_missing(pl):
    PHOTOS.mkdir(parents=True, exist_ok=True)
    with open(PHOTOS / "missing_in_sheet1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "team", "has_photo_in_sheet1", "how_detected", "new_photo_available"])
        for r in pl:
            how = "in-cell picture" if r["inline_pic"] else ("cell value" if r["g_value"] else "empty cell")
            w.writerow([r["row"], r["team"], r["has_photo"], how, r["have_new_photo"]])


PS = r'''
param([string]$Xlsx, [string]$Json)
$ErrorActionPreference = "Stop"
$items = Get-Content -Raw $Json | ConvertFrom-Json
$xl = New-Object -ComObject Excel.Application
$xl.Visible = $false; $xl.DisplayAlerts = $false
try {
  $wb = $xl.Workbooks.Open($Xlsx)
  $ws = $wb.Worksheets.Item("Sheet1")
  foreach ($it in $items) {
    $cell = $ws.Range("G" + $it.row)
    if ($cell.Value2 -ne $null -and "$($cell.Value2)" -ne "") { Write-Output "skip row $($it.row): cell not empty"; continue }
    $dup = $false
    foreach ($s in $ws.Shapes) { if ($s.Name -eq ("photo_" + $it.team) -or ($s.TopLeftCell.Address($false,$false) -eq ("G" + $it.row) -and $s.Type -eq 13)) { $dup = $true } }
    if ($dup) { Write-Output "skip row $($it.row): picture already there"; continue }
    $pad = 2
    $pic = $ws.Shapes.AddPicture($it.photo, 0, -1, $cell.Left + $pad, $cell.Top + $pad, -1, -1)
    $pic.LockAspectRatio = -1
    $maxW = $cell.Width - 2*$pad; $maxH = $cell.Height - 2*$pad
    $k = [Math]::Min($maxW / $pic.Width, $maxH / $pic.Height)
    $pic.Width = $pic.Width * $k
    $pic.Left = $cell.Left + ($cell.Width - $pic.Width) / 2
    $pic.Top = $cell.Top + ($cell.Height - $pic.Height) / 2
    $pic.Placement = 1
    $pic.Name = "photo_" + $it.team
    Write-Output "inserted $($it.team) row $($it.row)"
  }
  $wb.Save()
  $wb.Close($false)
} finally { $xl.Quit(); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($xl) }
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    ap.add_argument("--apply", action="store_true", help="really insert (default: dry run)")
    a = ap.parse_args()
    xlsx = Path(a.xlsx)
    pl = plan(xlsx)
    write_missing(pl)
    todo = [r for r in pl if not r["has_photo"] and r["have_new_photo"]]
    nophoto = [r for r in pl if not r["has_photo"] and not r["have_new_photo"]]
    print(f"{len(pl)} team rows; {sum(r['has_photo'] for r in pl)} already have a photo; "
          f"{len(todo)} will get one; {len(nophoto)} have none and no new photo: {[r['team'] for r in nophoto]}")
    for r in todo:
        print(f"  row {r['row']}: {r['team']}")
    if not a.apply:
        print("dry run; add --apply to insert")
        return
    if not todo:
        return
    bak = xlsx.with_name(f"{xlsx.stem}.backup-{datetime.now():%Y%m%d-%H%M%S}{xlsx.suffix}")
    shutil.copy2(xlsx, bak)
    print("backup:", bak)
    import json
    tmp = Path(tempfile.mkdtemp())
    (tmp / "items.json").write_text(json.dumps([dict(row=r["row"], team=r["team"], photo=r["photo"]) for r in todo]))
    (tmp / "ins.ps1").write_text(PS, encoding="utf-8")
    p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp / "ins.ps1"),
                        str(xlsx.resolve()), str(tmp / "items.json")], capture_output=True, text=True)
    print(p.stdout, p.stderr)
    if p.returncode:
        sys.exit(p.returncode)


if __name__ == "__main__":
    main()

"""Cut a clip out of a VOD with ffmpeg."""
from __future__ import annotations

import subprocess
from pathlib import Path


def cut_clip(vod, start_s: float, dur_s: float, out_path, reencode: bool = True) -> str:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-i", str(vod),
           "-t", f"{dur_s:.3f}"]
    if reencode:
        cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-c:a", "aac"]
    else:
        cmd += ["-c", "copy"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True)
    return str(out)

# Status

**Keep this file current.** Overwrite sections as things change; the history lives in [../logs/CHANGELOG.md](../logs/CHANGELOG.md).

_Last updated: 2026-12-05_

## Current milestone

**Before M1.** Setting up. The plan is agreed ([PLAN.md](PLAN.md)) and implementation has started.

## Done

- Plan agreed with the user: raw data first, identity through occlusion, test and review every step, GPU acceleration.
- yt-dlp and Deno installed (ffmpeg already present).
- `videos/` folder created and git-ignored.
- Agent docs and logging structure set up (this file, CLAUDE.md, the changelog).

## In progress

- **VOD download:** "FIRST Tech Challenge National Championship" (4h13m, up to 1080p) is downloading to `videos/FIRST Tech Challenge National Championship.mp4`. Video stream first, then audio, then merge. About 2.6 GB of roughly 4.2 GB video at last check.
- **Environment:** Python 3.11 venv at `.venv/` with PyTorch cu128 being installed.
- **Pipeline build:** a synthetic test match (rendered field, known robot and ball positions) is planned for end-to-end testing until real footage is ready.

## Risks

- **Disk space:** C: had only about 15 GB free on 2026-12-05. The VOD (~4.5 GB) and PyTorch/TensorRT (~5–6 GB) use most of that. Install with `--no-cache-dir`, and ask the user to free space before processing the full event or writing per-match clips.

## Waiting on the user

- BioBuzz game manual, or at least the field layout, scoring elements and goals.
- Which match (and timestamp in the VOD) to use as the M1 pilot clip.
- Match schedule, or an FTC Events API key to pull it.
- Qualification matches only, or playoffs too?

## Next steps

1. Finish the environment and confirm PyTorch sees the GPU (`torch.cuda.is_available()`, sm_120).
2. When the download finishes, cut a 30–60 s pilot clip and start M1.

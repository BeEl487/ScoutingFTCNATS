# Changelog

Every change to this repo gets an entry here. **Newest at the top.** Never edit or delete old entries. If something was wrong, add a new entry that corrects it.

Entry format:

```
## YYYY-MM-DD HH:MM: <area>: <short title>
- **What:** what was added, changed or removed (list key files)
- **Why:** the reason
- **Result / test:** what was run and what it showed (or "not tested")
- **Outputs (not in git):** local paths to videos/data the user should look at, if any
- **Next:** anything left for the next agent
```

Areas: `docs`, `ingest`, `calib`, `detect`, `track`, `events`, `metrics`, `review`, `reports`, `infra`, `test`.

---

## 2026-12-05 22:45: infra: Architecture spec, package skeleton, game config
- **What:** Added `docs/ARCHITECTURE.md` (module interfaces, coordinate conventions, every Parquet table schema), empty packages (`common/`, `ingest/`, `calib/`, `detect/`, `track/`, `events/`, `metrics/`, `pipeline/`, `review_ui/`, `reports/`, `tests/`, `tests/synth/`) and `configs/biobuzz.yaml` (placeholder values until the manual arrives). Restarted the PyTorch cu128 install (first attempt died while the disk was full).
- **Why:** The pipeline is being built by several subagents in parallel; they need a shared contract so their pieces fit.
- **Result / test:** Not tested yet (skeleton only).
- **Next:** Subagents build runtime (GPU pass), analysis (tracking/identity/events/metrics), synthetic test match, review package. Lead agent integrates and tests on the synthetic clip, then the real pilot clip.

## 2026-12-05 22:35: docs: Agent docs, logging and push workflow
- **What:** Added `CLAUDE.md` (agent rules), `AGENTS.md`, `README.md`, `docs/PLAN.md`, `docs/STATUS.md`, `docs/DECISIONS.md` and this changelog. Extended `.gitignore` (venv, data, model weights, `.env`, partial downloads).
- **Why:** So any agent can pick up the project, see what changed, and keep GitHub up to date. The plan comes from earlier sessions with the user.
- **Result / test:** First commit, pushed to `origin/main`.
- **Next:** Other agents follow CLAUDE.md: log every change and push.

## 2026-12-05 22:30: infra: Python environment started
- **What:** Created a Python 3.11 venv at `.venv/` and started installing PyTorch (cu128 build for the RTX 5070).
- **Why:** Start of the pipeline implementation.
- **Result / test:** In progress (separate session).
- **Next:** Verify CUDA works, install the remaining dependencies (see PLAN.md Phase 0).

## 2026-12-05 22:27: ingest: VOD download started, videos folder
- **What:** Installed yt-dlp and Deno with winget. Created `videos/` (git-ignored, kept with `.gitkeep`). Started downloading https://www.youtube.com/live/FPX8sDfUsKU at up to 1080p MP4.
- **Why:** Source footage for the pipeline.
- **Result / test:** Download running in the background (4h13m stream).
- **Outputs (not in git):** `videos/FIRST Tech Challenge National Championship.mp4` once finished.
- **Next:** Pick the pilot match and cut a 30–60 s clip.

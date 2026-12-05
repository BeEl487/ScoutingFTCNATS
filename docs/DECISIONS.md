# Decisions

Design choices and the reasons for them. Add new ones at the top. Don't delete old ones; if one is reversed, mark it **Superseded by D-xx**.

Format:

```
## D-NN: <title> (YYYY-MM-DD)
**Decision:** ...
**Why:** ...
```

---

## D-06: Push after major changes, not every change (2026-12-05)
**Decision:** Log every change in the changelog, but commit and push after each major change (working module, milestone, important fix, plan change). Subagents don't commit; their lead agent does.
**Why:** The user asked for fewer pushes, just enough that GitHub stays up to date. Also avoids parallel agents fighting over the shared git index.

## D-05: Agents push to `main` after every change (2026-12-05) — **Superseded by D-06**
**Decision:** Every change is logged in `logs/CHANGELOG.md`, committed with only the agent's own files staged, and pushed to `origin/main` straight away.
**Why:** The user wants GitHub to always be up to date, and several agents work in this folder at once. Small, frequent, explicitly staged commits keep them from overwriting each other.

## D-04: GPU acceleration with A/B-checked optimisations (2026-12-05)
**Decision:** NVDEC decode, TensorRT FP16, batched inference, pipelined stages. INT8 only if validated as identical. No frame skipping for balls.
**Why:** The user wants maximum speed on their RTX 5070 with no accuracy loss.

## D-03: Milestone-gated development starting from a 30–60 s pilot clip (2026-12-05)
**Decision:** Build M1–M6 in order; each produces a review package and needs the user's approval before the next starts.
**Why:** The user wants to review results early and catch problems before scaling up.

## D-02: Multi-cue robot identity with a whole-match assignment pass (2026-12-05)
**Decision:** Alliance colour, schedule constraint, plate OCR, appearance embeddings and motion continuity, resolved by a global pass per match rather than frame by frame.
**Why:** Number plates are often out of view, and frame-by-frame decisions cause identity swaps.

## D-01: Separate raw data layer from metrics (2026-12-05)
**Decision:** Store all per-frame observations in Parquet (one folder per match); metrics are derived and recomputable.
**Why:** The user doesn't know yet which metrics they'll want and doesn't want to re-process video to add one.

## D-00: Videos stay out of git (2026-12-05)
**Decision:** `videos/*` is git-ignored; the folder is kept with `.gitkeep`.
**Why:** The VOD is several GB.

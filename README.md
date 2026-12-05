# ScoutingFTCNATS

Automated scouting for the **FTC National Championship (Australia), BioBuzz 2026 season**, built from the livestream recording.

The pipeline watches the broadcast and records, frame by frame, where every robot and ball is, which robot is holding balls, and which team each robot belongs to (even when the number plate can't be seen). Per-team metrics come from that raw data: cycle times, shot times, accuracy, points contributed, field usage and defense.

- Plan: [docs/PLAN.md](docs/PLAN.md)
- Current status: [docs/STATUS.md](docs/STATUS.md)
- Change log: [logs/CHANGELOG.md](logs/CHANGELOG.md)
- Working on this repo (people or AI agents): [CLAUDE.md](CLAUDE.md)

Runs locally on an NVIDIA RTX 5070.

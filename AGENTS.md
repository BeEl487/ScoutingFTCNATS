# Agents: start here

All project rules live in **[CLAUDE.md](CLAUDE.md)**. Read it in full before doing anything. They apply to every agent, not just Claude.

The short version:

1. `git pull --rebase`, then read [docs/STATUS.md](docs/STATUS.md) and the top of [logs/CHANGELOG.md](logs/CHANGELOG.md).
2. After every change: add an entry to [logs/CHANGELOG.md](logs/CHANGELOG.md), update [docs/STATUS.md](docs/STATUS.md), then commit only your files and **push to GitHub immediately**.
3. Never commit videos, `.venv/`, model weights, generated data or secrets.

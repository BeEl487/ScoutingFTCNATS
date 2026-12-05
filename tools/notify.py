"""Send the user a Telegram message from @FTCScouting_bot.

Usage:
    python tools/notify.py "M1 finished: 412 frames, 24 fps. Review package in outputs/m1/"
    python tools/notify.py "Annotated clip" --file outputs/m1/annotated.mp4

Works from any agent or script (no Claude session needed), on Windows or in WSL (plain Python 3, stdlib only). Reads the bot token from
~/.claude/channels/telegram-scouting/.env and the recipients from access.json in the same
folder; neither is in the repo. Exits 0 even if Telegram is unreachable (prints a warning),
so a notification problem never breaks a pipeline run.
"""
import argparse
import json
import mimetypes
import sys
import urllib.request
import uuid
from pathlib import Path

def _find_state() -> Path:
    """Windows home normally; from WSL, fall back to the Windows user's folder under /mnt/c."""
    rel = Path(".claude") / "channels" / "telegram-scouting"
    candidates = [Path.home() / rel]
    users = Path("/mnt/c/Users")
    if users.is_dir():
        candidates += [u / rel for u in users.iterdir()]
    for c in candidates:
        if (c / ".env").exists():
            return c
    return candidates[0]


STATE = _find_state()


def _token() -> str:
    for line in (STATE / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("TELEGRAM_BOT_TOKEN missing in " + str(STATE / ".env"))


def _chat_ids() -> list:
    return json.loads((STATE / "access.json").read_text(encoding="utf-8")).get("allowFrom", [])


def _post(token, method, fields, file=None):
    url = f"https://api.telegram.org/bot{token}/{method}"
    if file is None:
        req = urllib.request.Request(url, json.dumps(fields).encode(), {"Content-Type": "application/json"})
    else:
        b = uuid.uuid4().hex
        body = b""
        for k, v in fields.items():
            body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        body += (f'--{b}\r\nContent-Disposition: form-data; name="document"; filename="{file.name}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n").encode() + file.read_bytes() + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(url, body, {"Content-Type": f"multipart/form-data; boundary={b}"})
    urllib.request.urlopen(req, timeout=120).read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("message")
    ap.add_argument("--file", help="attach a file (max 50 MB)")
    a = ap.parse_args()
    try:
        token = _token()
        for chat in _chat_ids():
            if a.file:
                _post(token, "sendDocument", {"chat_id": chat, "caption": a.message[:1000]}, Path(a.file))
            else:
                _post(token, "sendMessage", {"chat_id": chat, "text": a.message[:4000]})
    except Exception as e:  # never break the caller
        print(f"notify: could not send Telegram message: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

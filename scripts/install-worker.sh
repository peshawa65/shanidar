#!/usr/bin/env bash
# Join this Linux or macOS PC to a Shanidar coordinator as a volunteer worker.
#
#   bash install-worker.sh --url https://<coordinator> --code ABCD-EFGH-JKMN [--name my-pc]
#
# What it does (and doesn't):
#   * checks for uv (Python manager) and Docker (optional) and tells you what is missing - it never installs
#     system software for you and never uses sudo;
#   * installs Shanidar into its own folder (default ~/.local/share/shanidar), nothing system-wide;
#   * joins this PC with your one-time code (as an untrusted volunteer) and writes a limits file you can edit;
#   * tests the AI sandbox built into your system, and offers (asks first) to download an AI model;
#   * does NOT start anything at login; it creates start-worker.sh for you to run.
# Later, when your group updates Shanidar: stop the worker and run it again with --url ... --update.
set -euo pipefail

URL="" CODE="" NAME=""   # the name: asked when joining, never the computer's own name by itself
SOURCE=""   # default: <url>/install/shanidar.zip, the exact code the coordinator runs
INSTALL_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/shanidar"
API_KEY="${SHANIDAR_API_KEY:-}"
WHOME="$HOME/.shanidar/worker"   # this PC's worker settings
SANDBOX="ask"                    # only if the system's own sandbox can't be used: Docker's? ask | yes | no
MODEL="ask"                      # download this AI model? ask | no | gemma3:4b ...
ACCOUNT=""                       # the name you signed up with on the web page (asked; the password too, never stored)
UPDATE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --code) CODE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --install-dir) INSTALL_DIR="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --worker-home) WHOME="$2"; shift 2 ;;
    --sandbox) SANDBOX="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --update) UPDATE=1; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$URL" ] && [ -n "$CODE$UPDATE" ] || { echo "usage: $0 --url URL --code CODE [--name NAME]" >&2; exit 2; }

say() { printf '%s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }
yes_to() { [ -t 0 ] || return 1; printf '%s [y/N] ' "$1"; read -r REPLY || REPLY=""; case "$REPLY" in y|Y|yes|YES) return 0 ;; esac; return 1; }
# People paste addresses without https://, with a slash, or a whole invite link: keep just the server.
case "$URL" in http://*|https://*) ;; *) URL="https://$URL" ;; esac
URL="$(printf '%s' "$URL" | sed -E 's#^(https?://[^/?\#]+).*#\1#')"
say "Shanidar volunteer setup -> $URL"
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" != arm64 ]; then
  if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
    echo "This window runs in compatibility mode for Intel chips (Rosetta). Open a normal Terminal window and run this again." >&2
  else
    echo "Macs with an Intel chip aren't supported yet: a part that Shanidar needs doesn't exist for them. Nothing was installed." >&2
  fi
  exit 1
fi

# 1. Requirements -----------------------------------------------------------------------------------------
if ! have uv; then
  say "uv (the Python installer we use) is not installed. Install it, open a new terminal, and run this again:"
  say "    curl -LsSf https://astral.sh/uv/install.sh | sh        (or: brew install uv)"
  exit 1
fi
DOCKER=""
if have docker && docker version --format '{{.Server.Version}}' >/dev/null 2>&1; then
  DOCKER=1
  say "  Docker: running (other people's training jobs can run on this PC too, in containers without internet)"
else
  say "  Docker: not running. That's fine: it's optional, and only for other people's training jobs, not for AI questions"
fi
if ! curl -fsS -m 10 "${URL%/}/health" >/dev/null; then
  say "Cannot reach $URL. Check the address (and Tailscale, if your group uses it)."; exit 1
fi
say "  Your group: reachable"

# 2. Install into its own folder --------------------------------------------------------------------------
START="$INSTALL_DIR/start-worker.sh"; SHORT="$INSTALL_DIR/shanidar"
if [ -f "$WHOME/worker.json" ] && [ -z "$UPDATE" ]; then
  say "This PC has already joined (settings in $WHOME)."
  say "  To start sharing:                 $START"
  say "  To get the group's newer version: run this again with --update instead of --code"
  say "  To join again with a new code:    first run  $SHORT worker leave"
  exit 1
fi
if [ -n "$UPDATE" ] && [ ! -f "$WHOME/worker.json" ]; then
  say "This PC hasn't joined yet, so there is nothing to update: use --code."; exit 1
fi
[ -n "$SOURCE" ] || SOURCE="${URL%/}/install/shanidar.zip"
VENV="$INSTALL_DIR/venv"; PY="$VENV/bin/python"
mkdir -p "$INSTALL_DIR"
say "Installing Shanidar into $INSTALL_DIR (uv may download its own Python 3.12 into its cache)..."
# --clear: a first try that stopped halfway (a mistyped code, no internet) must not block the next one
uv venv "$VENV" --python 3.12 --quiet --clear
# refresh: the address stays the same when the group updates, so never reuse an older download
uv pip install --python "$PY" --quiet --refresh-package shanidar --reinstall-package shanidar "shanidar @ $SOURCE"
if [ -n "$UPDATE" ]; then say "Updated. Start sharing again: $START"; exit 0; fi

# 3. Owner limits (first, so the very first capabilities sent already respect them), then join --------------
"$PY" - "$WHOME" <<'EOF' >/dev/null
import sys, psutil
from pathlib import Path
from shanidar.worker.limits import write_default
write_default(Path(sys.argv[1]), psutil.cpu_count(logical=False) or 1, psutil.virtual_memory().total / 2**30)
EOF
if [ -z "$ACCOUNT$API_KEY" ] && [ -t 0 ]; then
  say ""
  say "Did you already sign up on the web page? Then this PC should belong to that account."
  printf 'Your account name (or just press Enter to make a new account): '; read -r ACCOUNT || ACCOUNT=""
fi
JOIN=(-m shanidar.worker.agent --url "$URL" --join "$CODE" --home "$WHOME" --register-only)
if [ -n "$NAME" ]; then JOIN+=(--name "$NAME"); fi
if [ -n "$ACCOUNT" ]; then JOIN+=(--account "$ACCOUNT")          # asks for the password itself
elif [ -n "$API_KEY" ]; then JOIN+=(--api-key "$API_KEY"); fi
"$PY" "${JOIN[@]}" || { say "Joining failed (see above). Nothing is left running; fix it and run the same command again."; exit 1; }

# 4. Start script and a short command ---------------------------------------------------------------------
printf '#!/usr/bin/env bash\nexec "%s" -m shanidar.worker.agent --url "%s" --home "%s" --auto-pause\n' "$PY" "$URL" "$WHOME" > "$START"
printf '#!/usr/bin/env bash\nexport SHANIDAR_WORKER_HOME="%s" SHANIDAR_URL="%s"\nexec "%s" "$@"\n' "$WHOME" "$URL" "$VENV/bin/shanidar" > "$SHORT"
chmod +x "$START" "$SHORT"

# 5. Where other people's AI questions run: the system's own sandbox if its self-test passes, else a VM --------
say ""
say "Testing this PC's AI sandbox..."
STATE="$("$SHORT" sandbox status --json 2>/dev/null || true)"
field() { printf '%s' "$STATE" | "$PY" -c "import json,sys
try:
    v = json.load(sys.stdin)
    for k in '$1'.split('.'): v = v.get(k)
except Exception: v = None
print('' if v is None else (len(v) if isinstance(v, list) else v))"; }
MISSING="$(field missing)"; MB="$(field image_mb)"; NMODELS="$(field models)"
if [ "$(field os_sandbox.ok)" = "True" ]; then
  say "  AI sandbox: ready. It uses your system's own sandbox, and the test passed: from inside it there is no"
  say "  internet, no way back to this PC, and none of your files. Other members' AI questions only ever run there."
elif [ -n "$STATE" ]; then
  say "  Your system's own AI sandbox can't be used on this PC: $(field os_sandbox.reason)"
  if [ "$MISSING" = "image" ]; then
    GB="$("$PY" -c "print(f'{int(\"$MB\") / 1024:.1f}')")"
    say "  Docker's VM sandbox can do it instead, after a one-time download of about $GB GB."
    if [ "$SANDBOX" = "yes" ] || { [ "$SANDBOX" = "ask" ] && yes_to "  Download it now (about $GB GB)?"; }; then
      "$SHORT" sandbox pull && "$SHORT" sandbox check || true
    else
      say "  Skipped. Any time later: $SHORT sandbox pull"
    fi
  elif [ "$MISSING" != "model" ]; then
    say "  So this PC takes no AI questions from other members for now. You can still use Shanidar, and run models"
    say "  for yourself."
  fi
else
  say "  The test didn't finish. Try it later: $SHORT sandbox check"
fi

# 6. A model to answer with -------------------------------------------------------------------------------
if [ -n "$STATE" ] && [ "$NMODELS" = "0" ]; then
  if [ "$MODEL" = "ask" ]; then
    MODEL="no"
    say ""
    say "To answer AI questions, this PC needs an AI model. gemma3:4b is a 3.3 GB download. You can use it too."
    if yes_to "Download gemma3:4b now (3.3 GB)?"; then MODEL="gemma3:4b"; fi
  fi
  if [ "$MODEL" != "no" ]; then
    "$SHORT" pull "$MODEL" || say "The download didn't finish. Try again any time (it continues): $SHORT pull $MODEL"
  else
    say "Until you download one, this PC answers no AI questions: $SHORT pull gemma3:4b"
  fi
fi
if [ -n "$DOCKER" ] && [ "$(uname -s)" = "Linux" ]; then
  say ""
  say "Good to know: because Docker is running, other people's training jobs can run on this PC in containers. Containers share"
  say "your system's kernel, which is not a proven security boundary. To take no such jobs at all, stop Docker."
  if have nvidia-smi; then
    say ""
    say "May these programs use this PC's graphics card?"
    say "  What it's good for: students and researchers can train their models on it."
    say "  The risk: they reach your graphics driver too. A fault in the driver could let a program out of its container, to your"
    say "  files and programs. Nobody has proven that wall."
    say "  AI questions use the card either way. Programs need this yes, also your own if you send them through the group."
    if yes_to "  Allow it?"; then "$SHORT" worker allow-gpu-programs --yes
    else say "  Not allowed. You can change that any time: $SHORT worker allow-gpu-programs"; fi
  fi
fi

say ""
say "Done. This PC has joined as a volunteer. Nothing runs until you start it."
say "  Start sharing:   $START        (Ctrl+C stops it)"
say "  Your limits:     $WHOME/limits.json   (processors, memory, graphics card, hours; changes apply in seconds)"
say "  What it's doing: $SHORT worker status    (also: worker pause, worker resume)"
say "  Leave for good:  $SHORT worker leave"
say "  What runs here and what we can see: $URL/install/guide.md"

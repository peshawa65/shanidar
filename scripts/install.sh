#!/bin/sh
# Install Shanidar's command line on this Mac or Linux PC, for you only (no sudo, no git):
#
#   curl -fsSL https://raw.githubusercontent.com/peshawa65/shanidar/master/scripts/install.sh | sh
#
# It installs uv first if it's missing (a program that installs Python programs, from astral.sh, into your home folder).
# Remove it again: uv tool uninstall shanidar
# Everything is in a function that runs on the last line, so a download that is cut short runs nothing.
main() {
  set -eu
  if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" != arm64 ]; then
    if [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
      echo "This window runs in compatibility mode for Intel chips (Rosetta). Open a normal Terminal window and run this again." >&2
    else
      echo "Macs with an Intel chip aren't supported yet: a part that Shanidar needs doesn't exist for them. Nothing was installed." >&2
    fi
    exit 1
  fi
  SOURCE="${SHANIDAR_SOURCE:-https://github.com/peshawa65/shanidar/archive/refs/heads/master.zip}"
  if command -v uv >/dev/null 2>&1; then UV=uv; else
    echo "Installing uv (from https://astral.sh/uv) into your home folder..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV="$HOME/.local/bin/uv"
    [ -x "$UV" ] || { echo "uv could not be installed. See https://docs.astral.sh/uv/" >&2; exit 1; }
  fi
  echo "Installing Shanidar..."
  "$UV" tool install --quiet --force --refresh-package shanidar --python 3.12 "shanidar @ $SOURCE"
  [ -n "${SHANIDAR_NO_PATH:-}" ] || "$UV" tool update-shell >/dev/null 2>&1 || true
  echo
  echo "Shanidar is installed in $("$UV" tool dir --bin)"
  echo "Open a NEW terminal, go to a project's folder and type:"
  echo "  shanidar"
  echo "It asks before it downloads a model or changes a file. All commands: shanidar help all"
}
main

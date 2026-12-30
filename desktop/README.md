# Shanidar for the desktop (prototype)

Shanidar as a normal app: double-click it, with no terminal, Python or uv needed. **Used by hand on Windows 11
only.** For macOS and Linux it is built and checked from start to finish on GitHub's computers (all three systems passed on
26 December 2026), but we haven't used it there ourselves yet.

At first start it asks one question:

- **Use AI on this PC**: the gateway and the model both run here. Chats and files stay here, unless you add an outside AI
  provider yourself.
- **Join a group**: opens your lab's Shanidar with your account. You choose what this PC does there: nothing (the default),
  only your own work, or sharing it with the others. Sharing needs a join code or the host's approval, and
  never starts by itself.

**Models:** Shanidar's own list, any GGUF model from Hugging Face or an https link, or a .gguf file you already have. You see
its size, licence and warnings before anything is downloaded. Models from outside the list run only in the system's sandbox.

Closing the app stops everything it started. A second launch brings up the window that's already open.

## How it's made

| Part | What it does |
| --- | --- |
| `app/` (Rust, Tauri 2) | Windows, menu, tray, settings, one copy at a time; starts and ends the helper |
| `ui/` | The settings window: first choice, models, sharing, Quit |
| `helper/` (Python) | Shanidar's own gateway and worker, unchanged, packaged as one program |
| `speed/` (Rust) | Faster arithmetic for Knowledge search. Without it Python does the same, more slowly |
| `smoke.py` | Opens the packaged app and checks it from start to finish, on any system |

- **The helper** takes commands as JSON lines on stdin and answers on stdout. Keys never appear in an address, a log or a
  command line. If the app goes away for any reason, that pipe closes and the helper stops everything.
- **On Windows** a job object also ends the helper and the model engine with the app, even after a crash. On Linux the kernel
  is asked to do that for the helper; on macOS the closed pipe does it. On those two the model engine ends when the helper is
  gone, also if that was force-killed or was still loading a model (`shanidar/runner/together.py`).
- **Two windows.** Only the settings window may call the app. The other one shows a gateway's page, which in a group comes
  from someone else's computer: it has no capability (`app/capabilities/control.json`), every command checks the caller too,
  and it can't leave its own address. Outside links open in the normal browser.
- **The gateway** listens on 127.0.0.1 only, on a free port, and its page may not load anything from outside.
- **"Only my own work"** is enforced in the app's memory, not left to `limits.json`, where a missing or broken file would mean
  sharing.
- **Files:** the path of a .gguf file goes from the system's file picker straight to the helper. No page can name a path.
- **Passwords** are never sent to an http:// address without a warning and a yes, except inside this PC or over Tailscale.
- **Data** is kept in `%LOCALAPPDATA%\Shanidar-data`, `~/Library/Application Support/Shanidar` or
  `~/.local/share/shanidar-desktop`. The command-line version's `~/.shanidar` is never used.
  `SHANIDAR_DESKTOP_HOME` picks another folder, for testing.

## Limits of this prototype

- No Docker jobs (Labs, Run Python, plugins) and no Ollama models: both would keep running after the app closes.
- On NVIDIA it uses the Vulkan engine (39 MB) instead of CUDA (about 760 MB).
- Not signed, and no automatic updates.

## Build

Needs Rust, Node, Python 3.12 with Shanidar's dependencies, and on Windows the C++ Build Tools. Pinned versions: Rust
crates in `app/Cargo.lock`, `@tauri-apps/cli` 2.13.1, PyInstaller in `packaging/requirements.txt`. From the repo folder:

```
uv run --with-requirements packaging/requirements.txt python desktop/build.py desktop/dist
cd desktop/app
npx @tauri-apps/cli@2.13.1 build -- --locked
```

On Windows the Tauri tool downloads NSIS (2.4 MB) the first time, to make the installer. Set `CARGO_TARGET_DIR` to keep
the build folder (over 1 GB) somewhere else, and `CARGO_BUILD_JOBS=2` on a PC with little free memory.

Tests: `uv run python -m pytest desktop/helper desktop/speed`, and for the real packaged app
`uv run python desktop/smoke.py <the app's program> --chat --outside`. `.github/workflows/desktop.yml` does this
on all three systems. It is started by hand.

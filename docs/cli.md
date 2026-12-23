# The command line on Windows, macOS and Linux

## Install

One command, for you only. It needs no administrator rights and no git. If **uv** is missing (a program that installs Python
programs), the command gets it from astral.sh first, into your user folder.

**Windows** (PowerShell):
```
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/peshawa65/shanidar/master/scripts/install.ps1 | iex"
```

**macOS and Linux**:
```
curl -fsSL https://raw.githubusercontent.com/peshawa65/shanidar/master/scripts/install.sh | sh
```

Then open a **new** terminal. Run the same command again to update. Remove it with `uv tool uninstall shanidar`; your models stay in
the folder `.shanidar` in your user folder until you delete it.

## First steps

```
shanidar pull gemma3:4b           # download an AI model (3.3 GB)
shanidar run gemma3:4b            # chat with it, on this PC only
shanidar pull hf.co/ORG/REPO      # any open GGUF model from Hugging Face (runner.md explains what is checked)
shanidar serve                    # an OpenAI-compatible API for your own programs, at http://127.0.0.1:11435/v1
shanidar rm gemma3:4b
```

Join a group with this PC and work for it: `shanidar --url https://... worker join --code ABCD-EFGH-JKMN`, then
`shanidar worker start`. Read [join-as-volunteer.md](join-as-volunteer.md) first.

## The packaged program

`packaging/build.py` makes a folder with everything in it, for PCs without Python. The desktop app's helper is built into the same
folder and shares its files. It is built on the system it is for. We don't publish these builds yet.

| | Windows x64 | Linux x64 |
| --- | --- | --- |
| folder / archive (with the desktop helper) | 59 MB / 33 MB | 72 MB / 36 MB |
| start-up (`--help`, after the first time) | 0.4-0.9 s | 0.4-0.5 s |

- **One folder, not one file.** A single file (23 MB on Windows) unpacks itself at every start: 2.0 s.
- **Virus scanners.** Windows Defender found nothing in either form (one scan, December 2026). The programs aren't signed, so Windows
  SmartScreen and macOS Gatekeeper will warn people who download them. Other scanners are untested.
- A Linux build only runs on systems with the same or a newer glibc than the one it was built on.

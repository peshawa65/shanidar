# Good first issues

These are open on GitHub as issues #1–#25 with the same numbers: [good first issue](https://github.com/peshawa65/shanidar/labels/good%20first%20issue)
and [hardware](https://github.com/peshawa65/shanidar/labels/hardware). Newer issues (training, voice, more hardware, the coding assistant)
are only on GitHub; [vision.md](vision.md) explains where they lead. Comment on the issue to take one; the issue is
the current version, this file is the original list. Each one is real (nothing made up just to have an
issue), small enough for a student in a few hours to a weekend, and says how to know it's done. Difficulty:
**docs** (writing, no code), **easy** (a small, contained code change plus tests), **medium** (a feature across
two or three files).

Every code change needs tests (`uv run pytest`), and the whole suite must pass on Windows and Linux in CI.

---

## 1. Troubleshooting page for Windows newcomers
**Difficulty:** docs
**Why:** The first hour decides whether a newcomer stays. The same few problems come up every time: `uv` not
found in a new terminal, PowerShell's execution policy blocking `start.ps1`, Ollama not running, port 8000 already
in use, Docker Desktop off.
**Files:** `docs/troubleshooting.md` (new), a link from `README.md` and `CONTRIBUTING.md`.
**Done when:**
- [ ] Each problem has: what you see (the exact error text), why it happens, and the fix (a command to copy).
- [ ] Covers at least: uv not on PATH, execution policy, Ollama not running, port 8000 busy, Docker off, a stale
  `data\pids.json` after a reboot (`stop.ps1` now clears it itself; explain the message).
- [ ] Linked from README "Quick start" and CONTRIBUTING.

## 2. One page listing every setting (`SHANIDAR_*` environment variables)
**Difficulty:** docs
**Why:** There are 27 `SHANIDAR_*` settings spread across the code (limits, models, timeouts, thresholds). An admin
shouldn't have to read source code to find them.
**Files:** `docs/configuration.md` (new). Find them with `git grep -o "SHANIDAR_[A-Z_]*" -- shanidar | sort -u`.
**Done when:**
- [ ] A table: name, default, what it changes, where it applies (coordinator / worker / CLI).
- [ ] Grouped (gateway, workers, runner, sandbox, knowledge, files, pilot).
- [ ] A short note at the top on how to set an environment variable on Windows and Linux.

## 3. "How a request flows" architecture page
**Difficulty:** docs
**Why:** New contributors ask "where does a chat actually go?" A one-page walk-through with a file map lets them
find the right file in minutes.
**Files:** `docs/architecture.md` (new); read `shanidar/coordinator/gateway.py`, `leases.py`, `scheduler.py`,
`shanidar/worker/agent.py`, `runners.py`.
**Done when:**
- [ ] Follows one community chat: client → `/v1/chat/completions` → job → scheduler → worker lease → runner →
  streamed answer → result.
- [ ] A table "I want to change X → look in file Y" with at least 10 rows.
- [ ] A simple diagram (Mermaid in Markdown is fine; GitHub renders it).

## 4. `shanidar --version` and a version in `/health`
**Difficulty:** easy
**Why:** Bug reports need to say which version someone runs. Today there's no way to ask.
**Files:** `shanidar/cli/main.py`, `shanidar/coordinator/app.py` (`/health`), tests.
**Done when:**
- [ ] `shanidar --version` prints the package version (read it with `importlib.metadata.version("shanidar")`).
- [ ] `GET /health` includes `"version"`.
- [ ] Tests for both; the bug report template (`.github/ISSUE_TEMPLATE/bug_report.yml`) asks for it.

## 5. `shanidar knowledge delete` and `ask --json`
**Difficulty:** easy
**Why:** The API can delete a knowledge collection (`DELETE /knowledge/{id}`), but the command line can't. And
scripts that use Knowledge need machine-readable answers.
**Files:** `shanidar/cli/main.py` (the `knowledge` commands), `tests/test_knowledge.py`.
**Done when:**
- [ ] `shanidar knowledge delete NAME_OR_ID` asks "Delete …? [y/N]" (and accepts `--yes`).
- [ ] `shanidar knowledge ask … --json` prints the full API answer as JSON.
- [ ] Tests for both, including "no" at the prompt deleting nothing.

## 6. Knowledge: read Word documents (`.docx`)
**Difficulty:** medium
**Why:** Many teachers and clinics keep their documents in Word. Today a `.docx` is skipped with "this kind of file
isn't read yet".
**Files:** `shanidar/coordinator/knowledge.py` (`extract()`, `SUPPORTED`), `tests/test_knowledge.py`,
`docs/knowledge.md`.
**Done when:**
- [ ] A `.docx` is read with the standard library only: it's a zip, and the text is in `word/document.xml`
  (`<w:p>` paragraphs, `<w:t>` text). No new dependency.
- [ ] Headings (`Heading1`…) become Markdown-style headings, so citations show the section.
- [ ] Tests with a small `.docx` built in the test (write the zip by hand), plus a broken-file test.
- [ ] `docs/knowledge.md` updated.

## 7. Knowledge: follow-up questions (conversation memory)
**Difficulty:** medium
**Why:** "When is the meeting?" → "And who chairs it?" fails today: each question stands alone, so "it" means
nothing.
**Files:** `shanidar/coordinator/knowledge.py` (`ask()`, the `Question` model), tests, `docs/knowledge.md`.
**Done when:**
- [ ] `POST /knowledge/{id}/ask` accepts an optional `history`: the last few `{question, answer}` pairs (cap it,
  e.g. 4 turns / 4,000 characters).
- [ ] The search uses the new question plus the previous one, so "it" finds the right passages.
- [ ] The model sees the short history; answers still cite only the retrieved sources.
- [ ] Tests with the fake embedder/model in `tests/test_knowledge.py` show a follow-up finding the right passage.

## 8. Example plugin: unit converter
**Difficulty:** easy
**Why:** A good, useful example of a script plugin: deterministic, no AI needed, easy to test.
**Files:** `examples/plugins/unit_converter.py` (new), `docs/plugins.md` (list it), a test.
**Done when:**
- [ ] Input `{"value": 5, "from": "km", "to": "mi"}` (or a string like `"5 km to mi"`) → output
  `{"value": 3.107, "unit": "mi"}`.
- [ ] Length, mass, volume, temperature (°C/°F/K, which isn't a simple factor) and a clear error for unknown units.
- [ ] Follows the script contract in `docs/plugins.md` (`INPUT`, `output()`); tested the way
  `tests/test_cli_plugins.py` tests the existing examples.

## 9. Example plugin: citation formatter
**Difficulty:** easy
**Why:** Students write citations every week. A plugin that formats a reference in APA, MLA or Harvard from fields
shows how plugins help real work.
**Files:** `examples/plugins/citation_formatter.py` (new), `docs/plugins.md`, a test.
**Done when:**
- [ ] Input: `{"style": "apa", "authors": [...], "year": 2024, "title": ..., "journal" / "publisher": ..., "doi": ...}`.
- [ ] Output: the formatted citation string (plain text and with *italics* markers).
- [ ] Handles 1, 2 and 3+ authors the way each style requires; tests cover each style.

## 10. Example plugin: glossary lookup in two languages
**Difficulty:** easy
**Why:** A community-made glossary (for example, IT or medical terms) is exactly the kind of small, local tool
plugins are for.
**Files:** `examples/plugins/glossary_lookup.py` (new), `docs/plugins.md`, a test.
**Done when:**
- [ ] Looks up a term in either direction, case-insensitively, and suggests close matches when not found
  (`difflib.get_close_matches`).
- [ ] Ships a small starter glossary (20–50 terms) inside the script; the input can add extra terms.
- [ ] Tests for both directions, a near miss, and an unknown term.

## 11. Tests for the gateway commands of the CLI
**Difficulty:** easy
**Why:** Most `shanidar` commands have no tests: `chat`, `models`, `usage`, `connect` / `connections` /
`disconnect`, `fallback list/set/clear`, `jobs`, `balance`. A change can break them silently.
**Files:** a new `tests/test_cli_gateway.py`. See how `tests/test_pilot.py` drives `cli.main(..., client=...)`
against an in-process coordinator.
**Done when:**
- [ ] Each command above has at least one test checking its printed output.
- [ ] `connect` is tested without a real key leaving the test (mock the provider like `tests/test_gateway.py`).

## 12. Clearer `shanidar workers` and `shanidar balance`
**Difficulty:** easy
**Why:** A lab admin checking the PCs needs to see at a glance which can take AI jobs and which have gone quiet.
`shanidar workers` prints one line per PC but leaves out the AI sandbox, the isolation level and when the PC was
last seen; `shanidar balance` prints raw JSON.
**Files:** `shanidar/cli/main.py` (the `workers` and `balance` branches), a test.
**Done when:**
- [ ] `workers`: adds "AI sandbox" yes/no (from `caps.sandbox_engine`), isolation (`caps.isolation`) and
  "last seen 2 min ago" (from `last_seen`); `--json` prints the raw list for scripts.
- [ ] `balance`: a short readable summary (available, held), with `--json` for the raw output.
- [ ] Tests with two fake workers and a ledger entry.

## 13. `shanidar backup --list`
**Difficulty:** easy
**Why:** After a few weeks of `shanidar backup --keep 7`, admins want to see what they have before restoring.
**Files:** `shanidar/backup.py` (reuse `ARCHIVE_NAME` and `_manifest`), `shanidar/cli/main.py`,
`tests/test_backup.py`.
**Done when:**
- [ ] Lists this coordinator's backups in a folder: date, size, number of files, and any warnings recorded in the
  manifest.
- [ ] Damaged archives are listed as "damaged", not crashed on.
- [ ] Tests, using temp folders only.

## 14. Add a model to the runner catalogue (follow the recipe)
**Difficulty:** easy
**Why:** More choice of small models helps people with weaker PCs. Adding one is a careful, well-defined task:
pin a commit and a checksum.
**Files:** `shanidar/runner/catalog.py` (the docstring says how), `docs/runner.md` (the table),
`tests/test_runner.py` (the catalogue test checks your entry).
**Done when:**
- [ ] One permissively-licensed small GGUF model (for example Llama 3.2 3B or Phi-4-mini, Q4_K_M) is added, with a
  repo commit, sha256 and size taken from a `HEAD` request on `…/resolve/<commit>/<file>`.
- [ ] Its licence and capabilities (`completion`, `tools`, `vision`) are right.
- [ ] Bonus: `shanidar pull` it and post one `shanidar run` exchange in the pull request.

## 15. Lint in CI with ruff (warnings first)
**Difficulty:** easy
**Why:** Consistent style makes review faster for everyone, but turning on a strict linter at once would bury
contributors in noise.
**Files:** `pyproject.toml` (`[tool.ruff]`), `.github/workflows/tests.yml` (a lint step), maybe a few small fixes.
**Done when:**
- [ ] `uv run ruff check` runs in CI on pull requests and doesn't fail the build at first (`continue-on-error` or
  a report-only mode).
- [ ] A short rule set agreed in the pull request (pyflakes + a few others), with the current warnings listed.
- [ ] `CONTRIBUTING.md` says how to run it locally.

## 16. `shanidar worker status` shows the PC's hardware and sandbox
**Difficulty:** easy
**Why:** Volunteers ask "is my GPU being used? what does the group see about my PC?" `worker status` already says
whether the PC takes AI jobs; it doesn't show what it offers.
**Files:** `shanidar/cli/worker_cmd.py` (`status()`), `shanidar/worker/probe.py` (reuse `capabilities()`),
`tests/test_sandbox.py` or a new test.
**Done when:**
- [ ] Prints CPU cores and RAM offered (after the owner's limits), GPU name or "none", isolation level and its
  detail, and downloaded models.
- [ ] Works when Docker or Ollama isn't running (says so, doesn't crash).
- [ ] Tested with a stubbed `probe.capabilities`.

## 17. Volunteer FAQ
**Difficulty:** docs
**Why:** People decide whether to share their PC based on a few worries: electricity, noise, wear on the GPU,
privacy, what happens when they want to game. `docs/join-as-volunteer.md` explains how; a short FAQ answers whether.
**Files:** `docs/volunteer-faq.md` (new), linked from `docs/join-as-volunteer.md`.
**Done when:**
- [ ] 10–15 questions with short, honest answers (no promises that aren't true: say what is protected and what
  isn't, as `docs/isolation.md` does).
- [ ] Reviewed by one person who has never used Shanidar (ask a friend), with their questions added.

## 18. Explain errors in plain words in the web chat
**Difficulty:** medium
**Why:** When a chat fails, the web page shows the raw API error, such as `404: no online community worker has
'x' right now` or `429 free tier limit…`. Newcomers don't know what to do next.
**Files:** `shanidar/coordinator/static/index.html` (coordinate with the UI maintainers first: comment on the issue
before starting), maybe a small helper for error codes.
**Done when:**
- [ ] The common errors (no PC has the model, a model that can't see images, the free limit, the coordinator
  unreachable) show one plain sentence and one suggestion each.
- [ ] The technical message stays available behind a "details" toggle.
- [ ] Screenshots before/after in the pull request.

## 19. Test Shanidar on an Apple Silicon Mac and report the speed
**Difficulty:** easy (no code)
**Why:** Apple Silicon Macs are some of the best machines for running AI models (shared memory, Metal), but the
maintainers don't have one. Real numbers decide what we can promise Mac owners.
**How:**
```bash
brew install uv          # or: curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/peshawa65/shanidar.git && cd shanidar && uv sync
uv run python scripts/ci_runner_smoke.py --gpu      # tiny model, CPU then Metal
uv run shanidar pull gemma3:4b                     # 3.3 GB
uv run shanidar run gemma3:4b                      # ask a few questions; note the speed it reports
```
**Done when:** you comment on the issue with this filled in:
```
Mac model / chip:            (e.g. MacBook Air M2)
Memory (GB):
macOS version:
smoke test --gpu output:     (paste the [cpu] and [gpu] lines)
gemma3:4b on Metal:          tokens/s =       context =
Plugged in or on battery?:
Anything that went wrong:
```

## 20. Test Shanidar on an AMD Radeon GPU (Windows or Linux) and report the speed
**Difficulty:** easy (no code)
**Why:** Shanidar uses Vulkan for AMD GPUs automatically. We've tested the detection, but not the speed on a real
Radeon, and that's the most common gaming GPU after NVIDIA.
**How (Windows; Linux is the same without `winget`):**
```powershell
winget install --id astral-sh.uv -e
git clone https://github.com/peshawa65/shanidar.git; cd shanidar; uv sync
uv run python scripts/ci_runner_smoke.py --gpu
uv run shanidar pull gemma3:4b
uv run shanidar run gemma3:4b
```
**Done when:** you comment on the issue with:
```
GPU model and VRAM:          (e.g. RX 6700 XT, 12 GB)
OS and driver version:
smoke test --gpu output:     (paste the [cpu] and [gpu] lines)
gemma3:4b on Vulkan:         tokens/s =       context =
Did it fall back to CPU?:    (the "note:" line, if any)
```
If it falls back to the CPU, that's a useful result too: paste the note, it says why.

---

# Help wanted: Mac and AMD owners

The maintainers test on NVIDIA only. These tasks need someone with the hardware. Reporting what you find is
the contribution, including "it didn't work". Label: `help wanted`, `hardware`.

## 21. Mac: does the Apple GPU work inside the OS sandbox?
**Difficulty:** easy (no code)
**Why:** On volunteers' PCs, AI jobs run in the OS's own sandbox (on macOS, `sandbox-exec`) so they can use the
full GPU. GitHub's Mac runners prove Metal works *outside* the sandbox, but not inside it, and Apple doesn't say
whether Metal is allowed under a custom sandbox profile.
**How:** set up as in #19, then:
```bash
uv run shanidar sandbox check         # the self-test: internet, loopback, your files, the model (no need to join)
SHANIDAR_LIVE_SANDBOX=1 uv run pytest -q tests/test_ossandbox.py
```
(`shanidar worker status` shows the same once your PC has joined a coordinator.) On Windows the test gives the
sandbox's own identity read-only access to the Python and Shanidar folders. No admin rights are needed, and
nothing else on your PC is opened to it.
**Done when:** you comment with your Mac model, macOS version, the output of both commands, and the
tokens/s of `gemma3:4b` with and without the sandbox if you can get both.

## 22. AMD on Windows: Vulkan inside the AppContainer sandbox
**Difficulty:** easy (no code)
**Why:** On Windows the OS sandbox is an AppContainer. AMD and Intel PCs use Vulkan in it. We have run Vulkan
inside it on one laptop (Windows 11): on its NVIDIA RTX 3070, at the same speed as outside, and on its small
integrated AMD Radeon. A separate AMD graphics card (RX series) and Intel graphics have never been tried.
**How:** set up as in #20, then run the same commands as #21. In PowerShell the last one is
`$env:SHANIDAR_LIVE_SANDBOX=1; uv run pytest -q -s tests/test_ossandbox.py`. It downloads about 210 MB and prints a
`VULKAN-SANDBOX-REPORT` line for each graphics card.
**Done when:** you comment with the GPU, driver version and the outputs, including the `VULKAN-SANDBOX-REPORT`
lines. `"using device Vulkan0 (your card)"` means the card was used. "offloaded N/N layers to GPU" alone doesn't:
llama.cpp prints that even without a graphics card.

## 23. AMD on Linux: Vulkan inside bubblewrap
**Difficulty:** easy (no code)
**Why:** On Linux the OS sandbox is bubblewrap. It needs the GPU's device files inside the sandbox
(`/dev/dri`). Ubuntu 24.04 and later block the unprivileged user namespaces it needs, so
`shanidar worker status` should explain that. Please don't switch the protection off on your own PC to make
it work; tell us what it says.
**How:** `sudo apt install bubblewrap` (or your distro's package), set up as in #20, then the commands
from #21.
**Done when:** you comment with the distro and version, GPU, the outputs, and the tokens/s inside the sandbox.

## 24. Research: training on AMD GPUs in a safe sandbox
**Difficulty:** medium (research, some testing)
**Why:** Training code from other people runs in Docker. On NVIDIA it can use the GPU today. AMD needs ROCm
(`/dev/kfd`), and none of the stronger sandboxes we looked at (gVisor) support it. See
[gpu-sandbox-research.md](gpu-sandbox-research.md).
**How:** on a Linux PC with a ROCm-supported Radeon, try ROCm inside Docker with our limits (no network,
read-only image), measure a small PyTorch training run, and list which device files and permissions it needs.
**Done when:** a short write-up in the issue: what worked, the speed, what the container could reach, and
links to the sources you used.

## 25. Research: training on a Mac's GPU from a VM
**Difficulty:** medium (research, some testing)
**Why:** Docker on a Mac runs in a VM with no Metal. Two routes exist: Venus through krunkit/libkrun (Vulkan in
the VM, about 75–80% of native in reports) and API remoting (near native, but not safe for several users at
once). We don't know which is usable for volunteers.
**How:** on an Apple Silicon Mac, try a small PyTorch or llama.cpp job in a krunkit/Podman VM with Vulkan, and
compare its speed with the same job outside the VM.
**Done when:** a write-up in the issue with the setup steps, both speeds, and anything the VM could reach on
the Mac that it shouldn't.

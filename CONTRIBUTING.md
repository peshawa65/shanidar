# Contributing to Shanidar

Thanks for helping. Shanidar is built by the community for the community: code, plugins, documentation,
testing on unusual hardware, and sharing your PC all count. This guide covers how to get set up and what we
expect in a change. Please also read the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to help

- **Fix a bug or build a feature**: look for issues labelled `good first issue` or `help wanted`.
- **Write a plugin**: see [Submitting a plugin](#submitting-a-plugin).
- **Run a worker on unusual hardware** (Linux distros, AMD/Intel GPUs, old PCs, macOS) and report what breaks.
- **Improve the docs**: if something confused you, it will confuse the next person too.
- **Report security problems privately**: see [SECURITY.md](SECURITY.md), not a public issue.

## Your first contribution (Windows, step by step)

Never made a pull request before? This is the whole path, about 30 minutes the first time. You need a free
GitHub account.

1. **Install the tools** (once). Open *PowerShell* and run:
   ```powershell
   winget install --id Git.Git -e
   winget install --id astral-sh.uv -e
   ```
   Close PowerShell and open a new one, so it finds the new commands. Check: `git --version` and `uv --version`.
2. **Pick an issue** labelled [`good first issue`](https://github.com/peshawa65/shanidar/labels/good%20first%20issue)
   and write a comment like "I'd like to work on this". A maintainer will reply, so two people don't do the same thing.
3. **Fork** the repository: the *Fork* button at the top right of the GitHub page. You now have your own copy at
   `github.com/<you>/shanidar`.
4. **Clone your fork** (download it) and set it up:
   ```powershell
   git clone https://github.com/<you>/shanidar.git
   cd shanidar
   uv sync
   ```
   `uv sync` downloads Python 3.12 and everything Shanidar needs into a `.venv` folder. Nothing is installed
   system-wide.
5. **Run the tests** before you change anything, so you know they pass on your PC:
   ```powershell
   uv run pytest -q
   ```
   It takes about 4 minutes and should end with "passed". Docker, Ollama and a GPU are *not* needed.
6. **Make a branch** named after your change, and do the work there:
   ```powershell
   git switch -c add-unit-converter-plugin
   ```
   Change the files, add a test, and run `uv run pytest -q` again until it passes.
7. **Commit and push** to your fork:
   ```powershell
   git add -A
   git commit -m "Add a unit converter example plugin"
   git push -u origin add-unit-converter-plugin
   ```
   (The first time, Git asks who you are: `git config --global user.name "Your Name"` and
   `git config --global user.email "you@example.com"`.)
8. **Open the pull request.** On your fork's GitHub page, click *Compare & pull request*, fill in the template
   (what you changed, why, how you tested it) and write `Closes #<issue number>`.
9. **Wait for the checks and the review.** GitHub runs the tests on Windows and Linux automatically (the
   *tests* check). If they fail, click *Details* to see why, fix it on the same branch and push again; the pull
   request updates by itself. A maintainer will review and may ask for changes. That's normal.

Stuck? Ask in the issue. Questions are welcome, and they show us where the docs need work.

## Development setup

```bash
git clone https://github.com/peshawa65/shanidar.git shanidar
cd shanidar
uv sync                 # creates .venv with Python 3.12 and the dev dependencies
uv run pytest -q        # the whole suite, about 4 minutes; no Ollama, Docker or network needed
uv run ruff check --exit-zero shanidar tests  # lint, report-only for now
```

To run the app itself see the [quick start](README.md#quick-start). Useful details:

- The coordinator keeps everything under `data/` (database, logs, keys, files). It is git-ignored; delete it
  to start fresh. `SHANIDAR_DATA=/some/dir` puts it elsewhere, which is handy for a throwaway coordinator:
  `SHANIDAR_DATA=/tmp/shan uv run uvicorn shanidar.coordinator.app:app --port 8010 --timeout-graceful-shutdown 3`.
- Settings are environment variables read in `shanidar/config.py` (all `SHANIDAR_*`).
- Extra workers on one machine: give each its own `--home` folder and `--name`.
- The web UI is a single file, `shanidar/coordinator/static/index.html`. No build step: edit and reload.

## Project layout

```
shanidar/
  coordinator/   FastAPI app: gateway, scheduler, leases, ledger, plugins, agents, files, web UI
  worker/        the agent that runs on each PC: probe, idle detection, job runners
  cli/           the `shanidar` command, including `shanidar code`
jobs/images/     Docker images that sandboxed jobs run in
tests/           pytest suite
docs/            guides and design notes
```

## Code style

There is no formatter or linter enforced yet, so follow what the code already does:

- **Python 3.12** with type hints on function signatures (`dict | None`, not `Optional[dict]`).
- **Lines up to about 120 characters.** f-strings for formatting.
- **Every module starts with a docstring that explains *why* it exists** and any important rules (look at
  `coordinator/files.py` or `coordinator/agents.py`). Comments explain decisions, not what the next line does.
- **Plain SQL with SQLite**, through the helpers in `coordinator/db.py` (`tx()` for write transactions).
  New features keep their own tables and a `register(app)` function, like `plugins.py`, `agents.py` and `files.py`.
- **Errors users see are short, plain English** (`"file not found"`, `"not enough space: …"`). The UI turns
  them into sentences. Never leak stack traces or other users' data in an error.
- **English only** in the UI and messages; Shanidar is built for a worldwide audience.
- **Web UI:** vanilla JavaScript, no frameworks. Use the design tokens in `:root` (colours, spacing, fonts),
  support light and dark mode, and check that your change fits from a 390 px phone to a 1920 px screen
  without sideways scrolling. Escape every user-provided string with `esc()` before putting it in HTML.
- **Privacy rules are part of the design, not polish:** private work (files, agent tools, plugin input marked
  private) must only ever reach *trusted* workers. If your change moves data to a worker, say where it can go.

## Tests

- Add or update tests with every change; `uv run pytest -q` must pass.
- Tests use FastAPI's `TestClient`, `tmp_path` and fake workers/models. They must not need Ollama, Docker,
  a GPU or the internet. See `tests/test_agents.py` for fake workers and a scripted fake model.
- Anything that waits must have a deadline, so a bug fails a test instead of hanging the suite.
- Security-relevant code (auth, file paths, sandboxing, what reaches volunteers) needs a test for the
  "someone else tries this" case, e.g. another user, a path like `../../admin.key`, an oversize upload.

## Proposing a feature

1. **Search the issues first**; someone may already be on it.
2. **Open a feature request** with the template: the problem, who has it, and what you'd like to happen.
   Small, clear proposals move fastest.
3. **For anything big** (a new job type, a change to how credits or trust work, a new dependency) wait for a
   maintainer to agree on the approach before writing a lot of code.
4. Some product questions are deliberately open; see [docs/decisions.md](docs/decisions.md).
   Proposals there are welcome, but the decision is made in the issue, not in a pull request.

## Submitting a plugin

Plugins don't live in this repository: you create them on a Shanidar coordinator and share them from there.

1. Read [docs/plugins.md](docs/plugins.md): the two kinds (prompt and script), the `INPUT` / `output()`
   contract and the sandbox limits (no network, standard library + numpy).
2. Create it **private** first and test it: `shanidar plugins create … --file my_plugin.py`, then `shanidar plugins run …`.
3. Make it **public** when it's ready. Every version of a public plugin is **reviewed by an admin before
   anyone else can run it**, and each new version goes back to review. The reviewer sees exactly the code
   that will run, and the version's SHA-256 is stored.
4. Open a **Plugin submission** issue so reviewers know it's waiting, with what it does and an example input.

Good example plugins (small, clearly useful, well commented) can also be added to `examples/plugins/` by pull request.

## Pull requests

- **One topic per pull request.** Smaller is easier to review and quicker to merge.
- **Commit messages:** a short summary line in the imperative ("Add join codes to the Computers view"),
  then a blank line and the *why* if it isn't obvious.
- **Fill in the pull request template**: what changed, why, how you tested it, and screenshots for UI changes.
- **Keep the suite green** and don't mix unrelated reformatting into a change.
- **Don't commit secrets or personal data:** no API keys, `data/`, machine names, IP addresses or network configs.
- A maintainer reviews every pull request. Expect questions; they're about the code, not about you.

## License of contributions

Shanidar is licensed under the [Apache License 2.0](LICENSE). By submitting a contribution you agree that it
is licensed under the same terms ("inbound = outbound", as in section 5 of the license), and that you have
the right to submit it. There is no separate contributor license agreement (CLA) and no sign-off is required
for now. If that changes, it will be announced in an issue first and will not apply retroactively.

The public Shanidar service is planned to be run by a community cooperative. Contributing code or plugins is
welcome under Apache-2.0, but it does not by itself make you a member or owner of that cooperative; how people
join it will be decided with the community and announced openly.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo/kit/dist/shanidar-horizontal-white.svg">
    <img src="brand/logo/kit/dist/shanidar-horizontal-black.svg" alt="Shanidar" width="320">
  </picture>
</p>

<p align="center"><b>An open-source, community-powered AI cloud.</b><br>
One standard API for any model. Run models on your own PC for free, or on computers shared by the community.</p>

<p align="center">
  <a href="LICENSE">Apache-2.0</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#what-works-today">Status</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="docs/plugins.md">Write a plugin</a>
</p>

<p align="center">
  <a href="https://github.com/peshawa65/shanidar/actions/workflows/tests.yml"><img src="https://github.com/peshawa65/shanidar/actions/workflows/tests.yml/badge.svg?branch=master" alt="tests"></a>
</p>

> **Status: early prototype.** Everything below runs and is covered by tests, but it has been developed and
> tested on **one laptop** with a few simulated workers and one Linux worker over a private network.
> It is not yet hardened for strangers' computers on the open internet. See [What works today](#what-works-today).

![Chat with a model running on your own PC](docs/images/chat.webp)

## Why Shanidar

Most people can't afford a GPU, and most GPUs sit idle most of the day. Shanidar connects the two:

- **One API for every model.** An OpenAI-compatible endpoint (`/v1/chat/completions`, `/v1/models`,
  `/v1/embeddings`, plus an Anthropic-style `/v1/messages`). Existing SDKs and tools work unchanged.
- **Local first.** `local/<model>` runs on *your own* PC, with Shanidar's own runner or Ollama: free, and not sent to other people's PCs.
- **Community compute.** `community/<model>` runs on computers that members share. Contributors earn credits
  for verified work.
- **Your own keys.** `openai/…`, `anthropic/…`, `google/…`, `openrouter/…`, `mistral/…`, `groq/…`, `deepseek/…`,
  `xai/…`, `together/…` or any OpenAI-compatible endpoint, with your key encrypted on the coordinator.
- **Beyond chat:** sandboxed training experiments (Labs), autonomous agents, a plugin directory,
  persistent files, and a terminal coding assistant.

The name comes from Shanidar Cave in the Zagros mountains, where Neanderthals cared for an injured member of
their group for years: one of the oldest signs of people looking after each other.

## Quick start

About five minutes on Windows; the coordinator and workers are plain Python, so Linux works too.

**You need:** [uv](https://docs.astral.sh/uv/) (installs Python 3.12 for you), [Ollama](https://ollama.com)
for chat, and optionally [Docker](https://www.docker.com) for sandboxed jobs (Labs, plugins, agent code).

```powershell
git clone https://github.com/peshawa65/shanidar.git shanidar
cd shanidar
uv sync
ollama pull gemma3:4b

# Windows: starts the coordinator, a worker for your GPU and a CPU-only worker
powershell -ExecutionPolicy Bypass -File scripts\start.ps1
```

Then open **http://127.0.0.1:8000**, choose *Use an API key instead* and paste the admin key the first start
wrote to `data/admin.key` (keep that file private). Pick `local/gemma3:4b` and say hello.
Stop everything with `scripts\stop.ps1`.

<details>
<summary>Linux / macOS, or starting the pieces by hand</summary>

```bash
uv sync
uv run uvicorn shanidar.coordinator.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3 &
export SHANIDAR_API_KEY="$(cat data/admin.key)"
uv run python -m shanidar.worker.agent --name my-pc        # registers this PC as a worker
```

Sandboxed jobs need the job image once: `docker build -t shanidar/py-numpy:1 jobs/images/py-numpy`.
Linux workers are tested (including WSL, see `scripts/linux-worker-setup.sh`); macOS is only unit-tested so far.
</details>

**From code**, point any OpenAI client at the coordinator:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="<your Shanidar key>")
reply = client.chat.completions.create(
    model="local/gemma3:4b",          # or community/gemma3:4b, openai/gpt-4o-mini, ...
    messages=[{"role": "user", "content": "Explain checkpoints in one sentence."}],
)
print(reply.choices[0].message.content)
```

**From the terminal:** `uv run shanidar chat "hello" --model local/gemma3:4b`, `shanidar models`, `shanidar jobs`,
`shanidar code` (coding assistant in the current folder). Run `uv run shanidar --help` for the full list.

## How it works

```
   browser / CLI / OpenAI SDK
               │  HTTPS (OpenAI-compatible API, web UI)
               ▼
 ┌──────────────────────────────────┐        ┌──────────────────────┐
 │ Coordinator (FastAPI + SQLite)   │───────▶│ Your own API keys    │
 │  gateway · scheduler · leases    │        │ OpenAI, Anthropic …  │
 │  ledger · plugins · agents       │        └──────────────────────┘
 │  files on trusted storage        │
 └──────────────┬───────────────────┘
                │ workers pull jobs (long-poll), heartbeat, report results
     ┌──────────┼────────────────────────────┐
     ▼          ▼                            ▼
 Your PC     Trusted PCs                Volunteer PCs
 (local/)    run private work           public work only; results are
 Ollama      Ollama + Docker sandbox    spot-checked before credits release
```

- **Coordinator:** one FastAPI app with SQLite. Holds accounts, the job queue, the credit ledger, plugins,
  agent runs and files. Workers never connect to each other.
- **Workers:** a small Python agent on each PC. It *pulls* work, so a PC behind a home router needs no open
  ports. Each job is leased; if a PC stops sending heartbeats, the job goes back in the queue, and long jobs
  resume from their last checkpoint on another PC.
- **Gateway:** routes `local/`, `community/` and `<provider>/` models, streams answers, supports tools,
  images and fallbacks ("if this model can't serve, try that one").
- **Sandbox:** batch jobs, script plugins and agent code run in Docker with no network, capped CPU and memory.
- **Trust:** private work (your files, agent tools, plugin runs by default) only goes to *trusted* PCs.
  Work done by volunteers is re-run on a trusted PC at random before their credits are released.

## Screenshots

| Labs: a 12-run sweep spread across PCs | Agents: give a task, come back later |
|---|---|
| ![Labs sweep in dark mode](docs/images/labs-dark.webp) | ![Agent run with steps and answer](docs/images/agents.webp) |

<p align="center"><img src="docs/images/phone-files-dark.webp" alt="Files on a phone, dark mode" width="260"></p>

## What works today

Built, tested, and run live on the development laptop:

| Area | What's there |
|---|---|
| Gateway | OpenAI-compatible chat (streaming, tools, images), embeddings, `/v1/models`, Anthropic-style `/v1/messages`; local, community and 10 provider routes; fallback rules |
| Workers | Pull-based agent for Windows and Linux, leases and heartbeats, auto-pause when the owner needs the PC, low-memory awareness, model downloads to your own PCs |
| Jobs | Docker-sandboxed batch jobs with checkpoint resume on another PC; split jobs (sweeps) across PCs with backup copies for stragglers; cancel |
| Trust & credits | Trusted vs volunteer PCs; volunteer results spot-checked on trusted PCs; append-only credit ledger (**placeholder rates**) |
| Plugins | Prompt and script plugins, versions with SHA-256, install, fork, public directory with admin review |
| Agents | Multi-step agents with Python sandbox, plugins and file tools; pause, resume, cancel; survive a coordinator restart |
| Files | Workspaces on trusted storage, quotas, previews, agent read/write |
| Apps | Web UI (light/dark, phone to 4K) and the `shanidar` CLI, including `shanidar code` |

Planned or in progress, not done yet:

- Groups on the open internet. Joining a group with a join code works ([guide](docs/join-as-volunteer.md)), but so far
  we have tried it only over a private network such as Tailscale.
- Real credit economics: final reward rates, redemption, payments and subscriptions are open decisions.
- Signed job images, and a stronger wall between other people's training jobs and your graphics driver. What protects a
  volunteer's PC today is in [isolation.md](docs/isolation.md).
- Object storage, multiple coordinators, region-aware scheduling, macOS workers tested on real hardware.
- Training/fine-tuning at scale; today Labs runs a small demo classifier.

The bigger goals, such as training your own specialised model and voice recognition for languages that have little of it, are in
[Where Shanidar is going](docs/vision.md).

## Documentation

- [Share your PC](docs/join-as-volunteer.md): join a group with a join code, what runs on your PC, how to stop
- [Run a group](docs/pilot.md): invites, join codes and approvals, for a club, a class or a lab
- [The command line](docs/cli.md) on Windows, macOS and Linux, and [the desktop app](desktop/README.md) (prototype)
- [Writing plugins](docs/plugins.md): the script contract, sandbox limits, private vs public and review
- [Terminal coding assistant](docs/coding-agent.md): `shanidar code`, its tools and safety rules
- [Connecting machines with Tailscale](docs/tailscale.md): run workers on other PCs today
- [Open decisions](docs/decisions.md): product questions still waiting for an answer
- [Contributing](CONTRIBUTING.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md)

## License

Apache License 2.0; see [LICENSE](LICENSE). Contributions are accepted under the same license
(see [CONTRIBUTING.md](CONTRIBUTING.md)). Open-source models you run through Shanidar keep their own licenses.

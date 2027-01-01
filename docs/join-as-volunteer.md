# Share your PC with Shanidar

Shanidar is a community AI platform: people lend their computers' spare time, and everyone gets to use AI
for free. This page explains how to join with your PC, what will run on it, what we can and can't see,
and how to stop at any time.

## What you need

- A **join code** from the person who runs your Shanidar group (it looks like `K7QM-4XHT-9PRA`), and the
  group's **address** (for example `https://shanidar.example.net`). A code works once (or a few times, for a
  lab) and expires after a few days.
- **uv**, a small tool that installs Python programs. On Windows: `winget install --id astral-sh.uv -e`, then
  open a **new** terminal. The installer tells you if it's missing.
- **Free space:** about 0.3 GB for Shanidar and its engine. To answer AI questions, also 3.3 GB for the usual model.
- On Windows: the **Microsoft Visual C++ Redistributable**. Most PCs have it. If yours doesn't, the installer and `worker status` say so; without it, no AI model can
  run. Get it from Microsoft: https://aka.ms/vs/17/release/vc_redist.x64.exe. It asks for administrator rights; Shanidar never does, and doesn't start it for you.
- Optional: **Docker**. You don't need it for AI questions. If it's running, other people's training jobs can run
  on your PC too (read "What runs on your PC" first).

## Join

The address and the code below are examples: **put your group's own between the quotation marks**. The group's web page shows the
same commands with the address already filled in (**Computers**, then **Share your PC**).

**Windows** (PowerShell):

```
$address = "https://shanidar.example.net"
$code = "K7QM-4XHT-9PRA"
irm "$address/install/worker.ps1" -OutFile install-worker.ps1
powershell -ExecutionPolicy Bypass -File install-worker.ps1 -Url $address -Code $code
```

**Linux or macOS** (Terminal):

```
address="https://shanidar.example.net"
code="K7QM-4XHT-9PRA"
curl -fsSL "$address/install/worker.sh" -o install-worker.sh
bash install-worker.sh --url "$address" --code "$code"
```

You can read the installer before running it; it's a plain text file. It never asks for administrator rights. It:

1. checks for uv, Docker and your group's address, and tells you what's missing;
2. downloads Shanidar **from your group's address** into its own folder
   (Windows: `%LOCALAPPDATA%\Shanidar`, Linux/macOS: `~/.local/share/shanidar`);
3. asks for **your account name** and password, if you already signed up on the web page, so this PC belongs to
   you there. Press Enter to make a new account instead (its key is saved in `~/.shanidar/worker/account.key`;
   keep it private). Your password is never stored. Then it asks what this PC should be called in the group and suggests
   something like PC-4821. It never sends the computer's own name by itself;
4. writes a **limits file** you can edit (below);
5. tests the **AI sandbox** built into your system and tells you the result;
6. offers to download an **AI model**. Without one, your PC answers no AI questions;
7. creates **start-worker**. Nothing runs until you open it, and nothing starts by itself when you log in.

Then open `start-worker` in the folder it shows you. While its window is open, your PC is sharing.

**If something goes wrong** (a mistyped code, no internet), fix it and run the same command again.
**When your group updates Shanidar**, close the start-worker window, download the installer again (the first commands above) and run it
with `-Update` (Linux/macOS: `--update`) instead of the code.

## You stay in control

Your PC always comes first:

- The worker runs at **low priority**, so your own programs get the processor first.
- **While you use the keyboard or mouse** (and for 2 minutes after), or while another program such as a game uses
  the graphics card, **nothing from other people starts**. Your own requests still run, so you can chat with your
  own PC's model on the web page. To help others even while you're at the PC, set `share_while_in_use` to `true`.
- If your PC is **short of memory**, it stops accepting other people's AI jobs until memory frees up.
- If **almost no memory is left while an AI model works** (under 700 MB for about 6 seconds, less on PCs with under 7 GB), Shanidar closes
  the model and hands the job back. Then it takes no AI jobs from others until clearly more memory is free for a minute. This doesn't
  lower your PC's reliability. It ends only its own programs. In Ollama it unloads a model only if this job made Ollama load it.
- Jobs already running are allowed to finish or are handed back. Long jobs save their progress first, so
  nothing is lost and another PC continues them.

### Your limits file

`~/.shanidar/worker/limits.json` (on Windows `C:\Users\<you>\.shanidar\worker\limits.json`). Edit it with any
text editor; changes apply within seconds, with no restart needed:

```json
{
  "max_cpus": 4,
  "max_ram_gb": 4,
  "use_gpu": true,
  "gpu_for_programs": false,
  "hours": "22:00-07:00",
  "min_free_ram_mb": 1500,
  "share_while_in_use": false,
  "only_my_jobs": false,
  "manage_models_from_group": false
}
```

| Setting | Meaning |
| --- | --- |
| `max_cpus` | Processor cores a job may use. Bigger jobs are simply not sent to you. |
| `max_ram_gb` | Memory a Docker job may use. (An AI model needs the memory it needs; `min_free_ram_mb` protects you there.) |
| `use_gpu` | `false` = never use your graphics card, for anyone's work. AI questions then run on the processor, slower. |
| `gpu_for_programs` | `true` = programs that come through the group (training jobs) may use your graphics card. **Off until you say yes.** See "Code from other people". |
| `hours` | Only take new work in this time window (your local time; may cross midnight). `null` = any time. |
| `min_free_ram_mb` | Don't start other people's AI jobs when less free memory than this is left. |
| `share_while_in_use` | `true` = keep helping others while you use the keyboard or mouse. |
| `only_my_jobs` | `true` = this PC works for you alone. You can use its models from the group's web page, and nobody else can. |
| `manage_models_from_group` | `true` = you can look up, download, share and remove this PC's models from the group's web page. See below. |

**If you make a mistake in the file**, your PC doesn't start sharing more than you meant: that setting keeps its last good value. If
there is none yet, your PC works only for you until the file is fixed. `.\shanidar worker status` tells you what is wrong. `gpu_for_programs` is off as long as the file can't be read. Deleting
the file means no extra limits, but programs still don't get your graphics card.

### Commands

Open a terminal and go to the install folder first. On Windows: `cd $env:LOCALAPPDATA\Shanidar`. On Linux and macOS:
`cd ~/.local/share/shanidar`, and there you write `./shanidar` wherever this page says `.\shanidar`.

| Command | What it does |
| --- | --- |
| `.\shanidar worker status` | Shows whether you're sharing **right now**, why not (paused, outside your hours, low memory), your limits, and whether your PC takes AI jobs from others (and what's missing if not). |
| `.\shanidar worker pause` | Stop taking new work right now. A running job saves its progress and goes back to the queue. |
| `.\shanidar worker resume` | Start sharing again. |
| `.\shanidar worker leave` | Leave for good. Your PC is removed from the group, its jobs go back to the queue, and its local files (settings, job folders, saved key) are deleted. Your account stays, so you can rejoin later with a new code. |

**To stop for now:** close the start-worker window (or press Ctrl+C). **To uninstall completely:** run
`.\shanidar worker leave`, then delete the install folder and the folder `.shanidar` in your user folder (your AI models
are there, several GB; keep it if you still want to use them yourself).

## Who your PC works for

For now, only members the host of your group has marked as **students or researchers**, and you yourself. The mark is the host's
word; Shanidar doesn't check it. Your join code is also the host's agreement that this PC may work for others. A PC added without one
works only for you until the host approves it, and `.\shanidar worker status` says so. If you don't want to share at all, set `only_my_jobs` to `true`.

## What runs on your PC

- **AI questions** (chat, embeddings, agents' model calls) from other members, but **only inside an AI
  sandbox** (below), with a model you downloaded yourself (`.\shanidar pull`). Other people's questions never go
  to your own Ollama, or to Shanidar's runner outside the sandbox. Nobody can install models on your PC except you.
- **Only if Docker is running: calculations and training jobs** in locked Docker containers, only from images your
  PC allows (by default just the project's own numerical image). A container has **no network access**, can't see
  your files (only an empty folder of its own), has no administrator rights, and is capped to your CPU and memory
  limits. They use your graphics card **only if you allow it**. See "Code from other people" for what that means.
- **Never** private or sensitive work. Your PC joins as an *untrusted volunteer*: work marked private never
  goes to volunteer PCs, and some results are re-checked on trusted machines.

## The AI sandbox (to answer other people's AI questions)

Other members' AI questions run on your PC **only** inside a sandbox. There are two kinds; your PC uses the
first one it can:

**1. The OS sandbox (no download, uses your full graphics card).** Shanidar's own llama-server, a fixed build
whose checksum is checked, runs inside your operating system's sandbox: an AppContainer on Windows, bubblewrap
on Linux, `sandbox-exec` on macOS. Inside it:
- **no network at all**, not even a way back to your own PC;
- **none of your files**: only the model folder and the llama-server folder, read-only;
- no logs, and **nothing is saved to disk** by us. The last conversation stays in memory until the next one or until the model is unloaded,
  normally after 5 minutes without a question.

Before it's used for anyone's question, and again every week, your PC runs a **self-test** inside it: it must
fail to reach the internet, fail to reach your PC, fail to read a test file next to your settings, and succeed
in reading the model folder. If anything comes out wrong, it isn't used. It never needs administrator rights.

Honestly: an OS sandbox is strong, but **weaker than a virtual machine**, because it shares your system's kernel
and graphics driver. That's why it's used **only for AI questions**, where the only program inside is our
pinned llama-server and only text goes in and out. Other people's **code** never runs in it (below).

**2. The VM sandbox (Docker).** llama.cpp in a locked container inside the virtual machine Docker Desktop runs on
Windows and Mac (on Linux, inside gVisor or Kata); no network except one connection from Shanidar on your own
PC (checked before first use); the model folder read-only. It's a one-time download, and you're always asked
first:

| Your PC | Sandbox download | AI speed in the VM sandbox |
| --- | --- | --- |
| NVIDIA graphics card (Docker GPU support) | about 2.5 GB | uses the graphics card |
| AMD graphics on Windows, any Mac, or no graphics card | about 0.3 GB | processor only (slower) |

```
.\shanidar worker status     # says whether your PC takes AI jobs from others, in which sandbox, or what's missing
.\shanidar sandbox check     # runs the OS sandbox self-test again (and checks the Docker sandbox if you have one)
.\shanidar sandbox pull      # download the VM sandbox (asks nothing more: running it is your yes)
.\shanidar pull gemma3:4b    # a model to answer with (3.3 GB)
```

**On Ubuntu 24.04 or later**, the system blocks what bubblewrap needs (unprivileged user namespaces, through
AppArmor). `.\shanidar worker status` tells you. We won't ask you to switch that protection off: your PC can
still answer through the VM sandbox, or just run your own models.

To never use the OS sandbox, start the worker with `SHANIDAR_AI_SANDBOX=off`.

Without either sandbox your PC still helps with other work. It just takes no AI questions from other people.

### Code from other people

This only concerns PCs where **Docker is running**. There are two kinds:

- **Agents' code** (Run Python, plugins an agent starts) runs only in the **VM sandbox**, never in the OS sandbox, and
  never gets your graphics card. If your Docker has no virtual-machine layer (plain Docker on Linux), your PC takes
  none of it.
- **Training and calculation jobs** (Labs, plugins someone runs directly) run in Docker containers, on your processor. On Windows
  and Mac, Docker's virtual machine is in between. **On Linux with plain Docker there is no virtual machine**: the container shares
  your own system's kernel, which is a thinner wall. To take none of these jobs, don't run Docker while you share.

**May they use your NVIDIA graphics card? You decide, and it's off until you say yes.**
- What it's good for: students and researchers can train their models on it.
- The risk: their program then reaches your graphics driver, and **that is not a proven security boundary**. A fault in the driver could
  let it out of its container, to your files and programs.
- `.\shanidar worker allow-gpu-programs` allows it, `.\shanidar worker stop-gpu-programs` takes it back. A program that is running then saves its
  work and ends within seconds.
- AI questions use the card either way. Programs need this yes, **also your own** if you send them through the group: your PC can't check who really
  asked, so it doesn't rely on the group's word.

`.\shanidar worker status` tells you when this applies to your PC.

## Who decides which AI models are on your PC

**You do, on your PC:** `.\shanidar pull`, `share` and `rm`. By default the group's web page can't change anything there.

You can allow it with `"manage_models_from_group": true` in the limits file. Then you can do it from the web page too. Know what
you allow: your PC takes these requests from the group's coordinator, so **whoever runs the group could also make them in your
name**: fill your disk with models (2 GB always stays free), delete them, or share a model you kept for yourself. They can't
start other programs, reach your files, or make your PC open addresses in your home network.

## What the group can see about your PC

The person who runs the group sees:

- its **name**, operating system, processor/memory/graphics card sizes, which AI models it has, a speed
  benchmark score, and your limits;
- whether it's **sharing, paused, or low on memory**: only that yes/no, **never what you are doing**.
  Keyboard and mouse activity is checked on your PC only, and just the resulting "paused" flag is sent;
- the jobs it ran and how long they took.

**Other members see less**, and only if your PC works for others: a number instead of its name, whether it's available, its system,
graphics card, sandbox and models for others, what kinds of jobs it takes, and how reliable it was. Not whether you are using it, when it was last on, or your
limits. If it works only for you, they don't see it at all.

## What the group can't see

- Your files, your screen, your browsing, or anything outside the job's own sandbox folder.
- Your keyboard or mouse activity (only the yes/no "paused" flag).

**One honest note:** a job that runs on your PC is, technically, visible to you as the PC's owner. That's
exactly why private work is never sent to volunteer PCs. Please don't try to read other members' jobs;
treat them as you'd want yours treated.

## Questions

Ask the person who gave you the code. They can see your PC in the group's **Computers** page and can make
you a new code if yours expired.

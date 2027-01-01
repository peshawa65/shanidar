# Isolation: what protects whom

When work runs on someone else's PC, two different people need protecting:

- **the PC's owner**, from the job: a job must not be able to touch their files, programs or network;
- **the person who sent the job**, from the PC's owner: their data passes through hardware someone else controls.

A sandbox solves the first. **No sandbox solves the second.** Whoever controls a computer can, with enough
effort, see what runs on it: memory, the screen of a debugger, the GPU. Only special "confidential computing"
hardware (AMD SEV-SNP, Intel TDX, NVIDIA H100 confidential mode) changes that, and ordinary home PCs don't have it.
So we never say "no one can see it". We say what is true: **isolated in a sandbox, not stored on the volunteer's PC.**

## Two kinds of sandbox

There are two kinds of work, and they get two kinds of sandbox:

- **Code** (Run Python, script plugins, Labs): programs someone else wrote. On a volunteer's PC these run only
  in a **VM sandbox**, the strongest wall we have.
- **AI jobs** (chat, embeddings, an agent's model calls): these run only Shanidar's own llama-server, a fixed
  build whose sha256 checksum is pinned in the code, reading a model file: one from our own list, whose
  checksum is pinned too, or one the PC's owner chose from elsewhere and decided to share ([runner.md](runner.md)). Nobody's
  program runs; only text goes in and out. On a volunteer's PC these run in an **OS sandbox** (with the full
  graphics card) or in the VM sandbox.

**An OS sandbox is strong, but weaker than a VM.** It is built from the operating system's own isolation
features, so it shares the owner's kernel and graphics driver: a bug in either could let a process out. That's
acceptable for AI jobs, where the only program inside is our pinned llama-server and the input is text. It is
**not** acceptable for code, so code never uses it.

## The OS sandbox (AI jobs only)

| System | What it uses | Status |
| --- | --- | --- |
| **Windows** | An AppContainer (the sandbox Windows uses for its own apps) with **no capabilities** at all: no network, no access to the owner's files, plus a job object that limits the number of processes and stops everything together. Only the model's folder, the llama-server folder and our own program are made readable to it (an access-list entry for the sandbox's own identity; no admin rights needed). | Tested on a real PC: the self-test passes, and llama-server is as fast inside as outside, both with CUDA and with **Vulkan** (the build AMD and Intel PCs use). Vulkan ran on that PC's NVIDIA RTX 3070 and on its small **integrated** AMD Radeon. Separate AMD graphics cards and Intel graphics have **not** been tried. |
| **Linux** | bubblewrap: its own empty network namespace (not even loopback to the host), all capabilities dropped, and an **empty file system** in which only these exist, read-only: the system's programs, libraries and drivers (`/usr`, `/lib`, `/sys` and a few files of `/etc`), the model, llama-server and our own program, plus the GPU device files (`/dev/dri`, `/dev/kfd`, NVIDIA's). | Self-test and relay pass under WSL2; CI runs them on every push. Landlock and seccomp filters: **not yet**. |
| **macOS** | `sandbox-exec` with a profile that denies all outgoing network (also to the Mac's own services), allows only accepting the worker's connection on localhost, and denies **reading every file** except macOS's own libraries and drivers, the model, llama-server and our own program. It writes no files at all. Of the folders above its own it can see that they exist (and their size and dates), not what is in them. | CI runs the self-test and llama-server with the Metal GPU inside it on Apple Silicon (a virtual M1). Not yet tried on a volunteer's Mac. |

How the worker talks to llama-server: on Windows and Linux the sandbox has no network at all, so the worker
can't even reach it over loopback. A small relay inside the sandbox (standard-library Python, `broker.py`)
carries the worker's connections over the process's stdin/stdout pipes instead. Nothing is opened from the
sandbox to the PC: we never use `CheckNetIsolation LoopbackExempt` (it needs admin rights and opens loopback in
both directions). On macOS llama-server accepts the connection on localhost directly; it can't open one.

**What can still be read inside.** Everything not listed here is closed, including other disks, USB sticks and the
temp folder:

- **Windows:** what Windows shows to every sandboxed app: `C:\Windows`, and in `C:\Program Files` the names of the
  programs and those programs' files that allow it. A disk or USB stick formatted as FAT or exFAT has no access
  lists, so this sandbox may be able to read it. We have not tested that: assume it can.
- **Linux:** the installed programs, libraries and drivers, and the hardware information in `/sys`.
- **macOS:** macOS's own libraries, frameworks and drivers, and the names in the top folder of the disk. With
  Homebrew's Python, also the programs installed with Homebrew.

So a job could learn which system, and on Windows and Linux which programs, the PC has. It has no internet to send that
anywhere: only its answer leaves the sandbox.

**Environment variables.** People often keep keys and tokens in them, so the sandbox gets none of the worker's own, except
the few that say which graphics card to use and where its driver is.

**Other programs on macOS.** A program inside can't look up which other programs run, how they were started or what is in their
environment variables, and it can't end them. (On Windows and Linux the sandbox never allowed that.)

**Known open points on macOS.** The sandbox closes files, the network and other programs, not every service of the system: a
program inside could still ask macOS for the clipboard or send events to other apps. We have not closed these yet, because doing
so can break the graphics card and has to be tried on a real Mac.

**A model starts more slowly inside the sandbox on macOS.** The graphics card's programs (Metal shaders) are compiled again at every
start, because macOS only reuses them if it may write to its shader cache, and we don't allow that: all of the user's programs
share that cache, so a job could change what other programs load. On GitHub's small virtual Mac this costs 20–30 seconds at each model
start (24 December 2026). Nobody has measured it on a real Mac yet.

What was tried on that virtual Mac, for whoever continues: a cache that can only be read doesn't help (about 20 s, compiled again).
The variable `DIRHELPER_USER_DIR_SUFFIX` (undocumented) does give one start a cache folder of its own, and the shared one stayed
untouched. A folder that a sandboxed start filled itself was reused in the same folder: 17.6 s, then 0.1 s. But a copy of a folder filled
**outside** the sandbox wasn't recognised: 16–20 s, compiled again. Open question: does a folder filled **inside** the sandbox still work
after it is copied to another place? If so, every start could get a fresh copy, and nothing would pass between jobs. We only build that if a
real Mac turns out to be slow too.

**Is the graphics card really used on a Mac?** The first time an engine is used in the sandbox, and again after a macOS update, the
worker asks llama.cpp whether it sees the graphics card in there. If not, models run on the processor, and `shanidar worker status` and
`shanidar sandbox check` say so.

**The self-test (fail-closed).** Before the first AI job, and again every week, the worker starts a small check
inside the sandbox. The sandbox is used only if **all** of these come out right:

- it can't reach the internet;
- it can't connect to a port the worker itself listens on (no way back to the PC);
- it can't read a test file placed next to the worker's own settings;
- it can't read a second test file placed **outside** the home folder (in `C:\Users\Public`, `/var/tmp` or `/private/tmp`),
  and on Linux and macOS it can't list other disks or read the PC's list of users either. If no test file can be put
  outside the home folder, the test fails;
- it can't see a variable the worker puts in its own environment for this test;
- on macOS, it can't look up the worker's own process (its arguments and environment) or send it a signal;
- it **can** read the folder it is meant to read (otherwise the test proves nothing).

If any check fails, or the check gives no answer within a minute, the PC reports no OS sandbox and takes AI
jobs from others only through the VM sandbox, if it has one. `shanidar sandbox check` runs the self-test again
and shows each result.

**Ubuntu 24.04 and later** restrict unprivileged user namespaces with AppArmor, and bubblewrap needs them. The
worker detects this and says so. We **never** ask a volunteer to switch that protection off: such a PC can still
take AI jobs from others through the VM sandbox (Docker with gVisor or Kata), or just run its owner's own models.
(Our CI machines switch it off, because they are thrown away after each run.)

**The graphics card is only claimed when it's really used.** Before starting a model, the worker asks llama.cpp,
from inside the sandbox, which graphics cards it can see. If there are none (a missing driver, for example), the
model runs on the processor, the worker says why, and the PC stops telling the group that its sandbox has a
graphics card.

A volunteer can turn the OS sandbox off: `SHANIDAR_AI_SANDBOX=off`.

## The VM sandbox and plain containers (code, and AI jobs without an OS sandbox)

Each PC reports one level for code, worked out from its Docker setup (`docker info`). Nothing is assumed;
without evidence the answer is the weaker one. It shows on the **Computers** page.

| Level | What it is | Typical PCs |
| --- | --- | --- |
| **VM sandbox** (`vm`) | The job's container runs inside a virtual machine, or under gVisor, a sandbox kernel that stands in for the real one. Code in the job only ever talks to that VM or sandbox kernel, never to the owner's own operating system. | Windows with Docker Desktop (WSL2 or Hyper-V), any Mac with Docker Desktop/OrbStack/Colima, Linux with gVisor (`runsc`) or Kata Containers installed. |
| **Container** (`container`) | A normal Docker container. It's separated from the rest of the PC by the operating system, but it shares the owner's kernel: a kernel bug could let a job out. | Linux with plain Docker, Docker inside a WSL2 distribution. |

**GPUs and other people's code on volunteers' PCs.** Agent code (Run Python, script plugins started by an agent)
is **CPU-only** there: no GPU is passed into the VM sandbox for it. **Docker batch and training jobs** (Labs,
sweeps, script plugins run directly) get a volunteer's NVIDIA GPU **only if the volunteer switched that on for this PC.
It is off until then** (user decision, 2027-01-01; before, they could use it). The PC checks this itself before it starts a container, and
again while the job runs, whatever the group's server says. It therefore also covers the owner's own programs that come through the group.

Why it is a question at all: with the GPU, the program reaches the graphics driver, on Windows through WSL2 GPU paravirtualization, on
Linux through the NVIDIA container runtime. **Neither is a documented security boundary for untrusted code.** A
bug in the graphics driver could let such a job out of its sandbox. Details and the options:
[gpu-sandbox-research.md](gpu-sandbox-research.md).

Every job container also gets: no network, a read-only system, no admin rights, CPU/memory/process limits,
only its own two empty folders, and only images the PC's owner allows.

A PC also reports, separately, how it can answer other people's AI jobs: `isolation_ai` is `os-sandbox`,
`vm` (llama-server in a container in the VM sandbox) or `none`.

## What each one protects, and what it doesn't

**VM sandbox**
- ✅ The owner's files, programs, accounts and network are out of the job's reach, even through most kernel bugs.
- ✅ The job can't see the owner's other programs or other jobs.
- ❌ It does **not** hide the job from the owner. Inputs, code and results are inside a VM on the owner's
  hardware, and the owner could inspect it.
- ❌ It's not perfect: VM escapes are rare but exist. That's why the other limits (no network, read-only, no
  rights) apply as well.

**OS sandbox** (AI jobs only)
- ✅ No network, no way back to the PC, none of the owner's files readable; checked by the self-test.
- ✅ Only Shanidar's pinned llama-server runs in it, with a checksum-verified model; no one's code.
- ❌ It shares the owner's kernel and graphics driver, so it is a thinner wall than a VM. That's why code
  never runs in it.
- ❌ Like every sandbox, it does not hide the job from the owner.

**Container**
- ✅ The same limits as the VM sandbox, enforced by the operating system.
- ❌ It shares the owner's kernel, so it's a thinner wall for the owner than a VM.
- ❌ Like the VM sandbox, it does not hide the job from the owner.

## Which work goes where

On top of this table: volunteers' PCs only work for accounts the host marked as student or researcher, and a PC set to
`only_my_jobs` only for its owner ([pilot.md](pilot.md#who-may-use-volunteers-pcs)).

| Work | Trusted PCs, or your own PC | Volunteers' PCs |
| --- | --- | --- |
| Anything that uses your **Files** or **Knowledge** (agent runs with Files, their model calls and code) | yes | **never** |
| Agent **model calls** from runs without Files | yes | only in the **OS sandbox** or the **VM sandbox** |
| Agent **code** (Run Python, script plugins) from runs without Files | yes, normal rules | only in a **VM sandbox** |
| Other private work | yes | never |
| Community chat and embeddings (other people's AI jobs) | yes | only in the **OS sandbox** or the **VM sandbox** (no network, model read-only); never the volunteer's own Ollama |
| Other public jobs (code: Docker batch and training jobs, Labs, sweeps, script plugins run directly) | yes | yes, in containers, on the processor |
| GPU for these jobs | a PC the host marked as trusted: yes. Your own PC: if you switched it on there | **only if the volunteer switched it on**: the program then reaches their graphics driver, which is **not a documented security boundary** ([why](gpu-sandbox-research.md)) |
| GPU for agent code | trusted: yes. Your own PC: if you switched it on there | **never** (CPU-only) |

## Nothing is saved on the volunteer's PC

After every job the worker deletes that job's folder: its input, checkpoint and output. Leftovers from a crash
are deleted the next time the worker starts. Job containers are removed when they stop (`--rm`), and their system
is read-only, so nothing is written inside them either. The worker never writes job content (programs, prompts,
outputs) to its own output or log files: only job ids, timings and errors. All of that content goes to the
coordinator, which keeps your chats and agent history; you can also keep your own copy (`shanidar agents sync`).

What this does **not** cover:
- While a job runs, its data is on that PC (in memory, and in the job's folder), and the owner could look.
- **An AI answer's conversation stays in the PC's memory for a while.** The model keeps the last conversation it worked on until the next one
  replaces it or the model is unloaded, normally after 5 minutes without a question. We don't write it to disk. Someone else's question can't
  get text from it; it can only be answered faster if it begins with the same words. In the sandbox no conversations before the last one are
  kept (until 30 December 2026 llama-server kept up to 8 GB of them).
- **Ollama** is a separate program with its own logs. In normal use it doesn't write prompts to disk, but with
  debug logging switched on it can. Shanidar doesn't control that, which is why other people's AI jobs never
  go to a volunteer's Ollama: only to Shanidar's own llama-server in a sandbox, whose error lines are kept in
  memory only. Ollama also keeps earlier conversations in memory, more than one.
- Operating-system features outside our control (swap/page file, crash dumps, backup software) could keep
  fragments of memory.

## Your saved chats

Chats on the web page are saved on the group's server, in its database, so you can open them on any device: chats with community models, with models on
your own PC, and with your own API key. Pictures and answers about your documents aren't saved there; the chat shows that something is missing. Only you can
open your chats in Shanidar, not the person who runs the group either. But whoever runs the server could read its database, and its backups contain the chats too.

To answer, a job needs the whole conversation. Its text is removed from the job about half a minute after the answer, and then only the chat has it. You can delete
one chat or all of them at any time. Backups made before that keep them until they are deleted. The computer that answers has the text in memory while it works,
and a provider you use with your own key has rules of its own.

**Chats that aren't saved there.** You can also keep a chat only in this browser, or nowhere. The server still passes the text on, and a job needs it while it runs. When the
answer has ended, the server removes the question and the answer after half a minute; after about a minute more they are out of all its files. If your connection breaks, it waits half
a minute for you, then it ends the answer. If it is restarted in the middle, it removes the text at the next start. A backup made in that time leaves the text out. What stays is a
line in Jobs with the model, the time and the computer. Such chats are never shared for training. Overwritten text can leave traces on a disk, above all on an SSD.

## Your own copy of your history

Chats and agent runs are kept on the coordinator. To keep your own copy on your PC as well:

```
shanidar agents sync                 # into ~/.shanidar/history (Windows: C:\Users\<you>\.shanidar\history)
shanidar agents sync --to D:\my-ai-history
```

It downloads every agent run, with all its steps, and every chat, as one JSON file each (`agents/run-<id>.json`, `saved-chats/chat-<id>.json`).
Requests from programs that belong to no chat go into `chats/chat-<id>.json`. Run it again any time: it only fetches what is new or has
changed since last time, including runs that were still going. The files are readable by your account only.
You only ever get **your own** history (an admin's sync is also just their own). What a program
sends to a provider with your own key, outside a chat, isn't stored, so it isn't in it. A chat you delete in the group stays in your copy.

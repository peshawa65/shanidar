# Shanidar's model runner

Installing the `shanidar` command: [cli.md](cli.md).

Shanidar can run open models itself, without Ollama. It uses llama.cpp's own `llama-server`: upstream builds,
MIT-licensed, pinned to one release. Shanidar doesn't contain its own inference code. Ollama keeps working as an
optional second engine for PCs that already have it.

```
shanidar pull gemma3:4b      # download into ~/.shanidar/models (Windows: C:\Users\<you>\.shanidar\models)
shanidar run gemma3:4b       # chat in the terminal, on this PC only
shanidar list                # what's downloaded
shanidar rm gemma3:4b
shanidar serve               # OpenAI-compatible API at http://127.0.0.1:11435/v1 (this PC only)
```

`shanidar pull --on-my-pcs MODEL` still asks your worker PCs to download a model through the coordinator.

## What gets downloaded, and how it's checked

- **llama-server**: build `b12809` from github.com/ggml-org/llama.cpp, the right one for this PC's GPU, picked
  automatically:

  | This PC has | Backend | Memory a model may use |
  | --- | --- | --- |
  | NVIDIA GPU | Vulkan (39 MB), or CUDA if this PC already has it | free VRAM, measured |
  | AMD Radeon or Intel GPU | Vulkan | the card's VRAM, minus 15% headroom |
  | Apple Silicon Mac | Metal | 2/3 of the unified memory (`SHANIDAR_UNIFIED_MEMORY_SHARE`), minus 15% |
  | no usable GPU (incl. Intel Macs) | CPU | — |

  The GPU is found from the Windows display-adapter registry, Linux `/sys/class/drm`, or macOS `sysctl`
  (`shanidar/runner/gpu.py`); with several, the strongest real one wins. `SHANIDAR_GPU_MEMORY_MB` overrides the
  memory figure, `SHANIDAR_LLAMA_BACKEND=cpu|vulkan|cuda|metal` forces a backend, `SHANIDAR_RUNNER_CPU=1` keeps
  models off the GPU, and `SHANIDAR_LLAMA_SERVER` points to your own build. ROCm isn't pinned: AMD uses Vulkan.
- **A model never outlives Shanidar.** If the program is force-killed, its llama-server ends too: Windows does that itself, and on
  Linux and macOS a tiny helper process waits for it.
- **CUDA or Vulkan on NVIDIA?** New PCs get Vulkan: it is a 39 MB download instead of about 760 MB, and costs about 10% of the
  speed. Measured on an RTX 3070 Laptop, plugged in, 22 December 2026 (medians of 3 alternating runs):

  | | CUDA | Vulkan |
  | --- | --- | --- |
  | gemma3:4b, answering | 96 tok/s | 88 tok/s |
  | qwen2.5:7b, answering | 65 tok/s | 57 tok/s |
  | qwen2.5:7b, reading a 3,500-token question | 2,320 tok/s | 2,050 tok/s |

  To use CUDA, set `SHANIDAR_LLAMA_BACKEND=cuda` once and start a model (driver 551+ on Windows, 570+ on Linux). A PC that has CUDA
  keeps using it, also after updates. If an NVIDIA PC has no working Vulkan (some Linux systems), Shanidar takes CUDA by itself.
- **If the GPU won't start a model** (an old driver, not enough graphics memory), the runner tries once more on the CPU,
  slower but answering, and says so. It remembers that model's GPU failure, so it doesn't fail the same way every
  time: `shanidar run MODEL --retry-gpu` tries the GPU again. Failures inside the OS sandbox (other people's AI
  jobs) are kept apart, so they never slow down your own chats, or the other way round. `shanidar sandbox check`
  lists them, and `shanidar sandbox check --retry-gpu` tries the GPU again there. If the PC's normal memory ran out, that isn't
  the graphics card's fault: nothing is remembered, and the CPU, which would need even more, isn't tried.
- **Any other open model**: see "Models from anywhere" below.
- **Models on our own list**: GGUF files from Hugging Face. Each name maps to one repository pinned to a commit, one file per
  role, and that file's sha256 and size (`shanidar/runner/catalog.py`).

| Name | Source | Size | Can |
| --- | --- | --- | --- |
| `gemma3:4b` | ggml-org/gemma-3-4b-it-GGUF (Q4_K_M + vision projector) | 3.3 GB | chat, images |
| `llama3.1:8b` | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF (Q4_K_M) | 4.9 GB | chat, tools |
| `qwen2.5-coder:7b` | Qwen/Qwen2.5-Coder-7B-Instruct-GGUF (q4_k_m) | 4.7 GB | chat, tools |
| `smollm2:135m` | bartowski/SmolLM2-135M-Instruct-GGUF (Q8_0) | 0.1 GB | chat (tiny, for tests) |
| `all-minilm` | second-state/All-MiniLM-L6-v2-Embedding-GGUF (Q8_0) | 25 MB | embeddings |

Downloads resume after an interruption. A file whose sha256 doesn't match the pinned one is deleted, never used.
Archives are unpacked only if nothing in them points outside their folder. Each model's licence is shown when it's
pulled, and it's the model's own licence, not Shanidar's.

## How it runs

- One `llama-server` at a time, started when a model is first needed and stopped after 5 minutes unused
  (`SHANIDAR_RUNNER_IDLE_S`). Asking for another model stops the first. That matters on 8 GB GPUs.
- It listens on `127.0.0.1` only, on a random free port, with every layer on the GPU.
- **Earlier conversations**: when you switch between chats, the last ones are kept in normal memory (at most 1 GB), so going back to one is
  faster. In the sandbox only the current one is kept.
- **Context length**: by default the largest that fits in free GPU memory next to the model. It's read from the
  model's own shape in the GGUF header, between 2,048 and 32,768 tokens, and never more than the model was trained
  for. `SHANIDAR_CTX=8192` fixes it.
- Tools use the model's own chat template (`--jinja`). Images need a model with a vision projector (`gemma3:4b`).
- Shanidar never writes prompts to disk: the server's output is discarded, and only its error lines are kept, in
  memory.

## On a worker

A worker answers chat, embedding and download jobs with the runner for every model downloaded with `shanidar pull`,
and with Ollama for models only Ollama has. `SHANIDAR_MODEL_BACKEND=ollama` or `=shanidar` forces one engine.
The coordinator needs no change: jobs and results look the same either way.

## Speed on the dev laptop

RTX 3070 Laptop 8 GB, measured 2026-12-12 **on battery** (Windows "Balanced" power plan, so the GPU was power
limited and absolute speeds are lower than when plugged in). Both engines ran under the same conditions, one at a
time with the GPU to itself, with the same model, prompt, `temperature 0` and 256 output tokens, three runs each,
after a warm-up.

| Model | Engine | Generating | Reading a 2,700-token prompt | Load time | GPU memory |
| --- | --- | --- | --- | --- | --- |
| gemma3:4b (Q4_K_M) | Shanidar runner (llama.cpp b12809, CUDA 12.4) | 14.4 tok/s | ~1,000 tok/s | 20 s (first start) | 4.4 GB with a 29,952-token context |
| gemma3:4b | Ollama 0.40.21 | 14.4 tok/s | ~930 tok/s | 11 s | 3.9 GB with its default 4,096-token context |
| qwen2.5:7b (Q4_K_M) | Shanidar runner | 8.7 tok/s | | 10 s | 6.3 GB with a 32,768-token context |
| qwen2.5:7b | Ollama 0.40.21 | 8.8 tok/s | | 12 s | 4.7 GB with 4,096 |

Time until the first word appears, qwen2.5:7b, four fresh short questions: runner 0.17–0.38 s, Ollama 0.22–0.38 s.

The two engines are the same speed. That's expected, since Ollama is built on the same llama.cpp code. The runner
uses more GPU memory because it picks a much larger context (7–8× Ollama's default) when there's room. Set
`SHANIDAR_CTX=4096` to match Ollama's memory use. With a very short prompt the "reading" rate isn't meaningful for
either engine, because fixed start-up time per request dominates it (and llama-server re-uses an identical prompt
from its cache). Ollama also reuses a cached prompt prefix between requests, which makes repeated long prompts look
much faster.

Tool calling through the runner (qwen2.5:7b, `--jinja`): asked "What's the weather in Erbil right now?" with a
`get_weather(city)` tool, it called `get_weather({"city": "Erbil"})`. Given the tool's result it answered: *"The
current temperature in Erbil is 31 degrees Celsius and the sky is clear."*

Vision through the runner (gemma3:4b + its projector), with a half-red/half-blue test image: *"The left half of the
image is a vibrant red, while the right half is a deep blue."*

## The sandboxed engine (volunteers' PCs)

A volunteer's PC answers **other people's** chat and embedding jobs only with the sandboxed engine. That's
llama-server in a Docker container, using the official llama.cpp server image of the stable `v1.1.0` release,
pinned by digest. (The native runner uses build `b12809`, one build after `v1.1.0`; upstream publishes container
images for releases, not for every build.) The PC owner's own jobs, and trusted PCs, use the normal runner.

- It only starts on a PC with a **VM-level sandbox** (isolation `vm`, see `docs/isolation.md`). On Linux it uses the
  gVisor or Kata runtime.
- The model folder is mounted **read-only**, and it's the only thing of the PC the container sees.
- It has a read-only system, no Linux capabilities, no privilege escalation, a non-root user, and memory, CPU and
  process limits (the owner's limits file applies).
- **No network** except one port published on `127.0.0.1`, which only the worker uses. The container sits on its own
  Docker network (`shanidar-llm`) with outbound NAT and container-to-container traffic switched off. Before first
  use the worker **checks** that a container on that network can't reach the internet, and refuses to start if it
  can.
- **No logs**: Docker's log driver is `none`, and the container is removed when it stops.
- Only models downloaded with `shanidar pull` can run there; models only Ollama has are never offered to others.

Setting it up on a volunteer's PC (the image is large, so it's the owner's choice):

```
shanidar sandbox status      # isolation level, and whether the image is downloaded
shanidar sandbox pull        # download the pinned image
shanidar sandbox check       # prove the sandbox network has no internet
```

Honest limits:
- It protects the volunteer's PC from the job and keeps nothing on it afterwards. It does **not** hide the job from
  the PC's owner while it runs.
- GPUs: NVIDIA only, using the CUDA image, which needs Docker GPU support. **AMD GPUs on Windows and all Macs run
  CPU-only in the sandbox**, so slowly. GPU + gVisor needs gVisor's GPU proxy, and Kata runs CPU-only.
- When a sandboxed model fails to load there are no logs to show (by design). Run the same model with `shanidar run`
  to see the error.

## Models from anywhere

```
shanidar pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF            # Hugging Face: picks a version that fits this PC
shanidar pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q5_K_M     # or choose one; a huggingface.co page address works too
shanidar pull https://example.org/model.gguf --sha256 <64 characters>
shanidar pull D:\Downloads\model.gguf                               # a file on this PC (copied; --move deletes the original)
shanidar share <name>                                               # let it answer other people's questions too (--off: stop)
```

Before anything is downloaded you see what it is, its size, its licence, whether it fits this PC, and what can and can't be
checked. Then it asks. (`--yes` skips the question.) The web page does the same through `/models/lookup`.

**Only GGUF files.** Pickle files (`.bin`, `.pt`, `.pth`, `.ckpt`) are refused because opening one can run hidden programs.
`.safetensors` is a safe format, but our engine can't run it. Most models have a GGUF version on Hugging Face.

**What "checked" means**

| Shown as | Meaning |
| --- | --- |
| checked against Shanidar's own list | We chose this file and pinned its checksum. |
| matches the publisher's checksum | The file is what the publisher put on Hugging Face, at a fixed version. It says nothing about whether the publisher can be trusted. |
| matches the checksum you gave | As good as the place you got the checksum from. |
| no checksum to compare with | Nobody vouches for it. Shanidar records its own checksum, which only shows later changes. |

**Can a model file be dangerous?** Yes. It isn't a program, but the engine has to read it, and engines have had bugs that let a
specially made file take over the program opening it (for llama.cpp for example CVE-2025-49847 and CVE-2026-33298; both are
fixed in the version we pin, but the next one won't be). A checksum doesn't protect against that. So:

- Every model that isn't on our own list runs **only inside your system's sandbox**, also for your own chats: no internet,
  no access to your files, and no way back to your PC except its answers. The graphics driver is still shared
  ([isolation.md](isolation.md)).
- If the sandbox can't be used on a PC, such models are refused there. The models on our own list still work.
- The sandbox doesn't make a model honest: it can still give wrong or harmful answers.

**Who can use them.** Only you, until you `shanidar share` one. Then other members' questions may use it on your PC, in the same
sandbox.

**Links.** Your PC does the downloading, never the coordinator. Links into private networks (your router, other devices,
Tailscale addresses) are refused. If you type such a link yourself in the terminal, it asks you first.

**Models that need you to accept terms** (some from Google or Meta): Shanidar doesn't sign in to Hugging Face for you. It tells
you which file to download in your browser and how to add it.

**Ollama's library.** Shanidar doesn't download from it directly: Ollama's terms (August 2026) don't allow automated access
without permission. With Ollama installed, `ollama pull <name>` works as before and Shanidar can use the model.

## Which model for agents?

Agents need a model that calls tools reliably and copes with a small context. We tried three on one laptop (RTX 3070, 8 GB) on
24 December 2026: read eight files and list one word from each, and find one value in a long result. **A few runs each, on one
laptop, with 4,096 tokens of context**, so this is an impression and not a measurement:

| Model | How it did |
| --- | --- |
| `qwen2.5:7b` | Good. All eight words in every run that finished; it read long results piece by piece. Once it guessed a value it hadn't seen yet. |
| `llama3.1:8b` | Varied, from none to all eight words. It asks for everything at once and has **invented** words. Check its answers. |
| `qwen3:4b` | Poor. It thought out loud until its reply was cut off, and called no tool. |

We improved how agents work after some of these runs, and didn't repeat them all. For the coding assistant see
[coding-agent.md](coding-agent.md).

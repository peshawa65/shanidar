# `shanidar code` — terminal coding assistant

A small Claude Code-like assistant that works in the folder you start it in, powered by any Shanidar model.

```
cd my-project
shanidar                                        # the same as `shanidar code`: with a model on this PC, no key and no server needed
shanidar code -p "fix the failing test"         # one task, then exit
shanidar code --model local/llama3.1:8b
shanidar code --model openai/gpt-4o-mini        # code leaves your PC: warning + one confirmation
```

Without a sign-in to a group it uses the models on this PC, through Shanidar's own engine: the one you used last, else `qwen2.5-coder:7b`, else another that can use
tools. With a key and a server that answers it goes through that server. Set your own default with `SHANIDAR_CODE_MODEL`.

The first time in a folder it asks whether it may work there. In a folder you said no to, a system folder, the top of a drive or your home folder it only chats: the model
gets no tools, and `AGENTS.md` and skills aren't read.

**Stopping:** Esc or Ctrl+C stops the answer; the session goes on, and what was said so far stays. Ctrl+C twice at the input leaves.

**Questions:** Enter means yes for a change to a file, because `/undo` takes it back, and no for a command and everything else. "No, and tell it what to do instead" gives
the assistant your words. Without a terminal, for example in a pipe, everything is plain text, and every question is answered with no.

In the interactive session:

| Command | What it does |
| --- | --- |
| `/undo`, `/undo answer` | takes back the last change, or everything the last answer changed |
| `/diff` | shows what the assistant changed in this session |
| `/plan`, `/plan off` | plan mode: only read and make a plan; nothing changes until you approve it |
| `/allowed`, `/allowed clear` | shows the commands that may run again without a question, or takes them all back |
| `/skill NAME what to do` | does a task with the instructions of a skill |
| `/skills`, `/skills on NAME`, `/skills off NAME` | lists skills, turns one on or off |
| `/sessions`, `/forget NUMBER` | lists the saved sessions of this project, or deletes one |
| `/model [name]` | shows or switches the model; `community/NAME` is one of your group, after `shanidar login` |
| `/trust`, `/trust off` | lets it work with the files in this folder, or only chat here. The answer is remembered for this folder |
| `/clear` | starts a new conversation; changes in your files stay |
| `/help`, `/exit` | |

## Fewer questions: allowing one command

Tests are run again and again. When the assistant wants to run `pytest`, `python -m pytest`, `python -m unittest` or `python FILE.py`, you can answer **a** (always): then
**exactly this command** runs again without a question, in this session only.

**Know what you allow:** a test runner runs the project's code as you, and that code can do anything you can do. What we make sure of is that nothing decides what
runs without you having seen it:

- Only those programs, with a short list of harmless options (`-q`, `-x`, `--lf`, `-k word`, a test file …). Nothing with `|`, `>`, `&`, `;`, quotes, variables or paths outside the
  project. Never deleting, installing, the network or git. They run without a shell.
- Changes you approved as a diff don't ask again; the question under the diff says that the command may run them.
- It **does** ask again when a file changed in any other way, when a file that decides what runs changed (such as `conftest.py` or `pyproject.toml`, even if you approved it),
  when another command ran in between, and after 20 times without a word from you.
- Not offered with a model that isn't on this PC.
- `/allowed` shows it and `/allowed clear` takes it back. No text can grant it: not `AGENTS.md`, not the model, not a saved session.

## Plan first

`shanidar code --plan`, or `/plan` in a session: the assistant can only read. It ends with a plan, marked as the model's own text. If you approve it, the assistant starts,
**and still asks before every change and every command**. You can also type what should be different.

## Taking changes back

`/undo` works without git. It puts a file back only if it is still exactly as the assistant left it. If you or a command changed it since, it
says so and touches nothing. The assistant is told what you took back.

**Not covered:** what a command did (`run_command`), such as a formatter or a program that writes files.

## Saved sessions

Sessions are saved **on this PC only**, in `~/.shanidar/code`, readable by you only. They contain the conversation, including the parts of
your files the assistant read, and what `/undo` needs.

```
shanidar code --continue        # go on with the last session of this project
shanidar code --continue ?      # choose from the list
shanidar code --sessions        # the list
shanidar code --forget 2        # delete one (or: all)
shanidar code --no-save         # don't save this one
```

- **Secrets:** what came from files that look like secrets (`.env*`, `*.key`, `*.pem`) isn't saved, and neither are the values in them where
  they turn up again. You see a line saying so. A password that you type into your message yourself, or that stands in an ordinary file,
  can't be recognised and is saved.
- Sessions are never sent anywhere by themselves and are never used for training. If you continue one with a model that isn't on this PC, you
  are asked first, because the conversation so far goes there too.
- They stay until you delete them.

## Where things run

- **The model** runs where the model name says: `local/…` on your own PC (free; the default. With plain `shanidar` the
  text stays on this PC; if you work through a group's server, it passes through that server and is stored there),
  `community/…` on other people's PCs, `<provider>/…` with your own API key.
- **The tools always run here, in the CLI, on your PC.** The coordinator and workers only ever see the
  conversation text (what the model asked for and what the tools returned), never your disk.

With a non-local model, the CLI prints a warning that files it reads and command output will be sent off the PC,
and asks once per session. After that, each file read / listing / search still asks before its result is sent,
unless you pass `--yes-reads`. With `local/` models, reads are free.

## Tools

| Tool | What it does | Asks you? |
| --- | --- | --- |
| `list_files` | recursive listing (max 400 entries) | no (local model) |
| `read_file` | numbered lines, `offset`/`limit`; long files in pieces that fit the model, refuses binary files | no (local model) |
| `search` | regular-expression search over files, optional `glob` (max 100 matches) | no (local model) |
| `write_file` | create/overwrite a file — shows a diff first | **every time** |
| `edit_file` | replace **one exact** occurrence of `old_string` — shows a diff | **every time** |
| `run_command` | shell command in the project folder (`cmd.exe` on Windows, `sh` elsewhere), timeout 120 s (max 600); of a long output the model gets the start, the end and the lines that look like errors, and can read the rest | **every time** |

For a command only a clear yes counts; Enter, anything else, or end of input means no. For a change at a terminal, Enter means yes.

`edit_file` fails (and tells the model why) if `old_string` is missing, appears more than once, or equals
`new_string`, so a guessed edit cannot silently change the wrong place.

## AGENTS.md: notes from the project

If the folder you start in has an `AGENTS.md`, the assistant reads it: many projects use that file to say how their code is
written, built and tested. You see a line saying it was loaded. Only the first 8,000 characters are used, and only a real file in that folder
(not a link to somewhere else). `--no-agents-md` leaves it out.

Whoever wrote the project wrote that text, not you, and it could be hostile. So it only informs the model:

- it can't approve anything: every change and every command still asks **you**, showing exactly what will happen;
- it can't open hidden files: naming `.env` in `AGENTS.md` doesn't unlock it, only naming it in your own message does;
- it can't choose the model or the PC your code goes to, and with a model that isn't on this PC you are asked before the
  file is sent, like for any other file.

These rules are in the program, not just in what the model is told. A hostile file can still talk a model into *proposing* something bad,
so read what you approve.

## Skills: instructions for one kind of task

A skill is a folder with a `SKILL.md`: a name, a description and instructions, for example how release notes are written here
([the format](https://agentskills.io/specification)). You choose it, the model doesn't:

```
/skill release-notes write them for version 2
```

- **Yours** go into `~/.shanidar/skills/NAME/SKILL.md` and are on.
- **A project's** (`.shanidar/skills/NAME/SKILL.md`) were written by strangers, so they are **off**. `/skills on NAME` shows you the whole text and asks. When anything in
  the skill's folder changes, for example after `git pull`, it is off again, and you see what changed. If you have one of the same name, yours is used;
  the project's is `project:NAME`.
- **A skill is only text.** It can't approve anything: every change and command still asks you. `allowed-tools` is ignored. Other files in its folder are named, but
  not used and never started by us. If the model proposes to run one, you are asked every time.
- **Room:** a skill may take half of what is free next to your work: about 2,500 characters with a context of 4,096 tokens, at most 8,000. A longer one isn't used at all,
  because the part cut off could be the important one.
- A conversation, also a saved one, holds only the name and checksum. After `/skills off` or a change its text is left out, and you see a line about it.
- With a model that isn't on this PC you are asked before a skill is sent.
- Only you can turn a project's skill on, by typing it: not a file, not the model, not `-p`, not a pasted block of several lines. A paste of exactly one line can't be told from
  typing, but the question still comes. `--no-skills` leaves all of them out.
- Folders with links, more than 200 files or more than 5 MB are refused.

As with `AGENTS.md`, a hostile skill that you turned on can still talk the model into *proposing* something bad. So read what you turn on and what you approve.
MCP servers aren't supported. Why, and what would have to be true first: [threat model](skills-mcp-threat-model.md).

## Long sessions, long files, long output

A model can only take in so much at once (its context; often 4,096 tokens with Ollama, which is a few pages). The assistant asks the PC that runs the model how
much that is, and then:

- **A long conversation:** the oldest results are sent as one line each, then whole older steps. What **you** wrote is always sent in full. You see a line when it
  starts. Your session itself, and what is saved, stays complete.
- **A long file** is read in pieces of whole lines, and the model is told where to read on.
- **A long output of a command:** the model gets its start, its end and the lines that look like errors, with their line numbers, and can read the rest
  (`read_output`). The whole output is kept in memory until you leave; it isn't saved.

Shortening is done by fixed rules, not by a model, so nothing is made up. The same rules are used for agents (`shanidar/fitting.py`).

## Safety rules

- A file that exists is only overwritten as a whole if the assistant has read all of it, not just a part. Line ends stay as they are, and files that aren't UTF-8 text
  are not changed.

- Paths outside the folder are refused (`..`, absolute paths, and symlinks that point out — paths are resolved
  before the check, and listings/searches never descend into symlinked folders).
- Hidden unless you name them in your own message: `.git`, `.venv`, `venv`, `node_modules`, `__pycache__`,
  and files matching `.env*`, `*.key`, `*.pem`. E.g. "check my .env" unlocks `.env` for that conversation.
- Commands are shown verbatim before you approve them. There is no extra sandbox for approved commands —
  they run as you, like typing them yourself.

- **Nothing can hide on the screen.** A terminal obeys some characters instead of showing them (they erase a line or turn the reading direction around). Everything
  the assistant prints shows them as text, such as `\x1b`. A command that contains one is refused before you are asked, and so is one too long to check
  (over 2,000 characters or 20 lines). A command of several lines has a mark in front of each line, and long gaps are shown as `<200 spaces>`.

## Help for small local models

Small models make predictable mistakes; the CLI guards against them:

- **Edits before reading.** Models often send "read, edit, run" in one step, editing a file they have not
  seen. In a step that mixes reads with changes/commands, only the reads run; the rest are answered "skipped:
  look at the read results first".
- **A failed change stops the step.** If an edit is refused, later calls in the same step (e.g. "run it") are
  skipped, so the model can't report a run of unchanged code as a fix.
- **Tool calls written as text.** Some models (qwen2.5-coder in Ollama) write the call as JSON in the reply
  instead of a real tool call. A reply that is, or ends with, JSON naming one of the six tools is treated
  as that call, and so is every such ``` block in a longer reply, in order. They still go through the same approvals.
- **Quotes that weren't escaped.** A change to code with a docstring often arrives as text that isn't valid JSON. It is read if there is no doubt where each
  part begins and ends; you see the diff and are asked as always. In any doubt nothing is guessed: you see a line saying so, and the model is asked once to
  send it again.
- **Repeating a file.** A change or command that stands in a file the assistant read isn't taken as its own proposal when it only repeats it.
- **Showing instead of changing.** Models often write the finished code into their answer and ask you to approve it, without calling a
  tool. If no file was changed, the assistant is asked to use the tool; you then see the diff and are asked as always.
- **A change that doesn't fit.** If the text to replace isn't in the file, the model gets the file as it is now, to try again. Line numbers it
  copied along are removed.
- **A broken file is noticed.** After a change to a Python or JSON file, its form is checked (it isn't run). You and the model are told if there is
  a syntax error.
- **Saying instead of doing.** If a reply ends with "I'll fix this by …" and no tool call, the assistant is asked to go on, at most
  twice per message of yours. You see a line when that happens.

## Live results (laptop, RTX 3070 8 GB, 2026-12-08)

Task: `stats.py` divides by `len(numbers) + 1`; "find the bug, fix it with edit_file, run it".

- Tool layer: correct in every run — reads, refusals of bad edits, approval prompts, command output (`3.0`).
- `llama3.1:8b`: finds the bug in its explanation, but sends wrong `old_string`s and then claims success.
- `hermes3:8b`: explains the fix, doesn't apply it.
- `qwen2.5-coder:7b` (the default): read the file, named the bug, sent the correct `edit_file` (as JSON text,
  accepted), the diff was approved and the file was fixed (`python stats.py` → `4.0`), ~36 s including model
  load. It then repeated the same edit (refused: already applied) and stopped without running the file
  itself. One earlier run emitted the call with a stray extra `}`; that is now tolerated.

Tried again on 24 December 2026 (`qwen2.5-coder:7b`, a similar one-line bug, 9 runs on the same laptop): it fixed the bug in 5 of 9. It
sometimes says the bug is fixed when it isn't, so look at the diff and the output yourself. It didn't follow the project's docstring
rule from `AGENTS.md` in any run.

Honest takeaway: 7–8B local models are good enough for small, well-described fixes, not for real refactors.
Bigger local models (needs more VRAM, e.g. a 16 GB card) or a provider model via your own key do much better;
the CLI is the same either way.

## How we measure it

**The number to quote: `qwen2.5-coder:7b`, the default, gets 16 of 36 right** (the twelve `check` tasks, three runs each, 28 December 2026, a laptop with an RTX 3070
and 8 GB). So more than half are wrong. These tasks are only used to check a
finished version: nobody looks at how the model fails in them while improving the assistant. Another model, `qwen2.5:7b`, gets 14 of 36:
with so few runs that is no real difference.

`scripts/code_eval` has ten more small tasks, each with a check that decides right or wrong. `run.py` lets the assistant solve them with a model on
your PC, several times, in throwaway folders. Programs run only inside Shanidar's own sandbox, because a model wrote them.

`qwen2.5-coder:7b` on one laptop (RTX 3070, 8 GB), three runs of each task, same random seeds, 26 December 2026:

| | right | no file changed at all |
| --- | --- | --- |
| before | 3 of 30 | 13 |
| now | **10 of 30** | 6 |

A bigger context (8,192 instead of 4,096 tokens) made no difference: these tasks are small, and the longest prompt had 2,453 tokens. So a
7B model still gets most of these small tasks wrong. Check what it does, and use a bigger model for anything that matters.

We improved the assistant while looking at these same ten tasks, so they don't say how it does on others. Measured again on 28 December 2026, with long conversations,
allowed commands and plan mode added (`e7d3b49`): still 10 of 30. On 30 December, after changes with quotes that weren't escaped could be read: 12 of 30, against 10 of 30
just before with the same seeds. That is a small difference and could be chance.

Two tasks with a file or a log bigger than the model's memory, three runs each, 27 December 2026:

| | before shortening | now |
| --- | --- | --- |
| `qwen2.5-coder:7b` | 0 of 6 | **3 of 6** (the log every time, the long file never) |
| `qwen2.5:7b` | 2 of 6 | **5 of 6** (but the log takes it 70 to 98 seconds) |

There are three sets: `tasks` (the ten above, for working on the assistant), `long` (two that are bigger than a small context) and `check`: twelve others that
are only used to check a finished version. Of those, no log is stored, so that nobody improves the assistant for exactly these. The
number at the top comes from this set.

## Where the ideas come from

Working in the terminal like this was made popular by Claude Code. Some ideas, such as shortening long histories and reading `AGENTS.md`, we also saw in
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (MIT licence). The code here is our own.

## Tests

`tests/test_code_agent.py`: path escapes, symlinks, hidden/secret files, exact-match edits, approve/reject via
stdin, command timeout and truncation, off-PC warning, a scripted fake model doing read → edit → run → done,
a hostile `AGENTS.md`, batch guards, JSON-text tool calls, REPL commands, CLI wiring.

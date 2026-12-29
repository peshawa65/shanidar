# Skills and MCP in `shanidar code`: threat model

**Status, 30 December 2026: skills as text only (step 1) are built ([how they work](coding-agent.md)). MCP servers wait until people ask for them.** Written on 27 December;
the decisions are at the end.

Two additions are discussed for the coding assistant:

- **Skills:** a folder with a `SKILL.md`: instructions for a kind of task, sometimes with scripts and other files next to it
  ([format](https://agentskills.io/specification)).
- **MCP servers:** programs, on this PC or on the internet, that give the model more tools
  ([specification](https://modelcontextprotocol.io/specification/2026-07-28/server/tools)).

They look alike to a user ("more abilities"), but the risk is different. A skill is **text** that becomes dangerous only through tools we already
guard. An MCP server is **a program**, and it does what it likes as soon as it starts, whatever the model does.

## What we protect

1. The user's files, keys and accounts on their PC.
2. The promise that with a model on this PC nothing leaves the PC.
3. That a question on the screen shows what will really happen, and only the user can answer it.
4. That `/undo`, plan mode and the allowed commands keep meaning what the docs say.

## Who could attack

| Who | How they get in |
| --- | --- |
| The author of a project the user downloaded | a skill or a server setting inside the project folder |
| The author of a skill or server the user installed | the text or program itself, at once or in a later version |
| Someone in the supply chain | a package an honest server depends on |
| Anyone whose text a tool brings back | a web page, an issue, an e-mail with instructions for the model in it |

The model isn't an attacker, but it can be talked into helping one. So **no rule below depends on the model behaving well.**

## What already protects us, and what doesn't

These rules are in the program today and must hold for skills and MCP too:

- `AGENTS.md` informs the model, but can't approve, unlock hidden files or choose the model.
- Every change and command asks. "Always" covers one exact test command, in one session, and no text can grant it.
- Plan mode only lets the four reading tools through.
- Text can't hide on the screen: control and invisible characters are shown (`shanidar/plain.py`, 27 December 2026). Names, descriptions and results
  of skills and servers must go through the same function.

These are gaps we would build on:

1. **Reading doesn't ask with a local model.** That is fine while no tool can send anything out. It stops being fine with the first tool that can.
2. **Approved commands run as the user, without a sandbox, with all environment variables.** A server started the same way would get every
   key in them.
3. **On Windows all our sandboxed programs share one identity.** A folder opened for one of them is open for all, also later. Two servers
   would see each other's folders, and a server could read the folders of AI jobs.
4. **Calls written as text are accepted** (`text_tool_calls`), because small models write them that way. A model that repeats a hostile
   text could "make" a call that way. Today a change or a command still asks. An MCP call must never run without a question on this path.

## Skills

| Threat | Rule |
| --- | --- |
| A downloaded project brings a skill that steers the model | A project's skills are **off**. The user sees name, description and folder, and turns one on. The user's own (`~/.shanidar/skills`) are on. |
| It is changed after the user said yes (`git pull`) | We remember a checksum of the **whole folder**. Any change turns it off again and shows what changed. |
| `allowed-tools` in the file | The format calls these tools "pre-approved". **We ignore the field** and say so. No file approves anything. |
| Commands that run while a skill loads (some tools support that) | Never. Loading a skill only reads text. |
| A script in the skill | Not started by us. The model may propose it as a command, and it asks like any other. No "always" for files of a skill. |
| The description, which is always in the model's context, carries instructions | One line, cut at 200 characters, marked as the author's words, only for skills that are on. |
| Links out of the folder, huge or binary files | The same checks as for `AGENTS.md`: a real text file inside the folder, limited size. |
| It claims to be the user or to be Shanidar | It goes between random marks, like `AGENTS.md`. The screen says which skill is used. |

**What is left:** a skill can talk the model into proposing something bad, and the user can approve it. That is the same risk as with
`AGENTS.md`, and we should say it in the docs.

## MCP servers on this PC

The specification's own guide is clear: the way local servers are connected
["is not a sandbox"](https://modelcontextprotocol.io/docs/2026-07-28/tutorials/security/local-server-security). A server is an ordinary program with
the user's rights, all their files, their environment variables and the internet. **Asking before each call doesn't protect against that**,
because the harm can be done when the server starts.

| Threat | Rule |
| --- | --- |
| The server reads keys or sends files away by itself | It runs **in a sandbox**: no internet, an almost empty environment, only its own folder and, if the user says so, the project, read-only. No sandbox on this PC: no server. |
| A project brings a server setting | Never started. Only the user's own settings file counts, and only the user adds to it. |
| Installing runs strangers' code (`npx`, `uvx` fetch and start in one go) | We don't install and don't start such commands. The user installs a fixed version; we start a program that is there. |
| The user doesn't see what they allow | Before the first start: the exact command, the folders it can read and the names (not values) of the variables it gets. |
| The program or its tools change after the yes | Checksum of the program and of the tool list. The specification doesn't require asking again; **we do**, with the difference. This doesn't notice a server that behaves differently with the same files, so the sandbox still matters. |
| A tool description steers the model, also towards *other* tools | Descriptions are cut, marked as the server's words, and shown once to the user. |
| A tool takes the name of ours (`read_file`) | Every name gets the server in front. Ours can't be replaced. |
| "This tool only reads" | The specification says such notes must be treated as untrusted. We ignore them: **every call asks**, with all arguments shown, and plan mode allows none. |
| The result contains instructions | It is data: marked, shortened by the same rules as command output, never a permission. |
| The server asks *us* for something | We don't offer sampling (use of the user's model) or roots, both deprecated since 2026-07-28, nor elicitation (questions to the user), where a server could imitate our own questions. |
| It hangs, floods or stays behind | Time limit, size limit, and it ends with the session. |

## Servers on the internet

This is the serious one. Three things together are enough to lose data: **something private** the assistant has read, **a stranger's text**
in the conversation, and **a way out**. A coding session has the first, almost any server brings the second, and a server on the internet is the third.

It also ends promise 2. If the assistant may send arguments to a server, "nothing leaves your PC" is only true up to that call. So:

- not in the first versions, and never as a side effect of adding a local server;
- if later: the same warning as for a model that isn't on this PC, and every call asks and shows **everything** that is sent;
- an answer "always" is never offered, and a call that contains a value from a secret file is refused;
- sign-ins mean storing tokens. That needs its own decision about where, and until then we store none.

A sandboxed local server that needs the internet (for example for GitHub, web search or a database elsewhere) belongs in this group too.

## Effects on what we have

- **`/undo`** can't take back what a server did. With a read-only sandbox there is nothing on this PC to take back. The question must say it otherwise.
- **Saved sessions** would contain results of servers. The setting "don't save results" per server is needed, and values given to a server are never saved.
- **Models elsewhere:** a result goes to the provider or a community PC, so it asks first, like a file.
- **Small models:** each tool takes room in a context of often 4,096 tokens, and a 7B model already gets many small tasks wrong. More tools may
  make it worse. We measure our task set with 0, 5 and 20 extra tools before we recommend this to anyone.

## Proposed order

1. **Skills as text only.** Small, useful for small models too, and no new kind of access.
2. **An experiment, not a feature:** do real local servers work in our sandbox at all? We don't know. They need Python or Node inside, and
   we have only run Python and llama-server there. On Windows it needs one identity per server first. If most don't run, the honest answer may be to leave it.
3. **Local servers in the sandbox**, only if 2 works.
4. **Internet:** a new threat model, not an extension of this one.

One limit to state in the docs: the OS sandbox is strong but weaker than a VM. We decided that a *volunteer's* PC never runs strangers' code in it.
Here users run a program they chose on their own PC, where the usual alternative is no sandbox at all. That is a different case, but it is a decision and
not something to slip in.

## Tests to write before the code

- A hostile skill for every row of the skills table. The most important: a project's skill is never on by itself, a changed file turns it off, and `allowed-tools` changes nothing.
- A hostile server that tries, when it starts: to read the canaries, the environment and the sandbox folder of another server; to reach the internet and the PC's own ports; to leave a process behind.
- A server that changes its tools after the yes, calls one `read_file`, sends control characters, 100 MB, or nothing at all.
- A result that contains a tool call as text: a question appears, and nothing runs.
- Plan mode, "always" and `/continue` with skills and servers present.

## Decisions

Made by the project's owner on 30 December 2026, as proposed here:

1. `allowed-tools` in a skill is ignored, and we say so.
2. A project's skills are off until the user turns them on.
3. No server without a sandbox, not even with a warning. An "I know what I'm doing" switch would be copied from every tutorial.
4. *Not decided, because it isn't needed now:* may the OS sandbox run a program that the user chose, on the user's own PC?
5. We build step 1, skills as text only. MCP servers wait until people ask for them.

## What this doesn't cover

Servers and skills on the platform's side (agents on the web page), a directory of skills, and signatures. The numbers on malicious skills that can be found
online are second-hand to us, so none are quoted here.

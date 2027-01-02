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

**Macs with an Intel chip aren't supported yet.** A part that Shanidar needs (the package `cryptography`) isn't offered ready-made for them any more. The installer says so before
it downloads anything. Macs with an Apple chip (M1 and later) work.

On a fresh Windows, a free part may be missing that the AI engine needs: the **Microsoft Visual C++ Redistributable**. Shanidar tells you before it downloads a model.
Get it from Microsoft: https://aka.ms/vs/17/release/vc_redist.x64.exe. It asks for administrator rights; Shanidar itself never does, and never starts that installer.

Then open a **new** terminal. Run the same command again to update. Remove it with `uv tool uninstall shanidar`; your models stay in
the folder `.shanidar` in your user folder until you delete it.

## First steps

Go to a project's folder and type:

```
shanidar
```

That's all. You need no account, no key and no server: it uses a model on this PC, free, and your text stays here.

- **No model yet?** It shows two or three that fit your PC, with their sizes. You choose one, or "Not now".
- **It asks once for each folder** whether it may work there, and remembers the answer. If you say no, it only chats. Change it any time with
  `/trust` and `/trust off`.
- **Another model, any time:** type `/model`. It shows the models on this PC, those that could be downloaded and fit it, and takes any other from Hugging Face. Esc stops a
  download; the part that is here is kept. `/model NAME` takes that one, and asks before it downloads it.
- **Some models can only chat**, gemma3:4b for example. It says so, offers one that can work with files, and lets you go on chatting.
- **An answer with sources:** `/web how do caves form`. See "Answers with sources" below.
- **In a system folder, at the top of a drive or in your home folder** it only chats too: a project is a folder further down.
- **As administrator** it warns you, because a command you allow then has full rights over the PC.

More about working on files: [coding-agent.md](coding-agent.md). Other commands for this PC:

```
shanidar run                      # only chat; with several models you choose from a list
shanidar pull gemma3:4b           # download an AI model (3.3 GB)
shanidar run gemma3:4b            # chat with this one; if it's missing, it asks whether to download it
shanidar run gemma3:4b "Say hello"        # one answer, and the end. Or: shanidar run gemma3:4b < question.txt
shanidar run gemma3:4b "How do caves form?" --web        # an answer with sources, from Wikipedia and research papers
shanidar help all                 # every command, in groups
shanidar pull hf.co/ORG/REPO      # any open GGUF model from Hugging Face (runner.md explains what is checked)
shanidar serve                    # an OpenAI-compatible API for your own programs, at http://127.0.0.1:11435/v1
shanidar rm gemma3:4b
```

## Answers with sources

`/web QUESTION` in `shanidar`, or `shanidar run MODEL "a question" --web`. It works with every model, also small ones that can't use tools: the program searches and reads, the
model makes the search words and writes the answer.

- **Where it looks:** English Wikipedia, and the summaries of research papers from arXiv and Crossref. No account and no key. It isn't the whole web: no news, shops or opening
  hours. Of a paper it only has the summary, and the list of sources says "summary only".
- **Only when you ask for it,** for this one question.
- **Who sees what:** Wikipedia, arXiv and Crossref get the search words and see this PC's internet address, as when you open a website. The words are made from
  your question and your last short questions in this conversation; nothing else is sent. If the model isn't on this PC, its computer gets your question and the texts that were found.
- **With your files:** if the assistant may work with files in this session, or something was pasted, you see the exact search words first and can change them. Enter means no. The search
  itself never gets your files or the conversation.
- **Afterwards every command is asked again,** also those you allowed, because strangers wrote parts of the text that is in the conversation now. `/clear` ends that.
- **If nothing is found,** the model answers alone and the answer says so. If the service can't be reached, there is no answer.
- **Check the sources.** The model chooses the numbers, it can misread a text, and a website can be wrong or try to mislead it.

## Your group

Made an account on a group's web page? Sign in with the same name and password:

```
shanidar login https://group.example      # asks for your name and password; the password isn't stored
shanidar chat "What is a GPU?"            # one question to a model of the group
shanidar code --model community/NAME      # the assistant with a model of the group: what it reads leaves this PC
                                          # (or /model community/NAME while it runs; it asks first)
shanidar jobs                             # your work there
shanidar logout                           # ends this login, here and on the server
```

- **Signing in changes nothing about `shanidar` alone**: it still uses a model on this PC.
- **The login is a key in `~/.shanidar/login.json`.** On macOS and Linux only you can read it; on Windows it has the rights of your user folder. It is sent
  only to the address you signed in to, and never on to another one.
- **Several servers, or a script:** `--url` and `--key`, or `SHANIDAR_URL` and `SHANIDAR_API_KEY`. These count more than the login.
- **Forgot the password?** The person who runs the group makes a reset link for you. If you run the group yourself, on the server's own PC:
  `shanidar reset-password NAME`.

Join a group with this PC and work for it: `shanidar --url https://... worker join --code ABCD-EFGH-JKMN`, then
`shanidar worker start`. Read [join-as-volunteer.md](join-as-volunteer.md) first.

`shanidar run MODEL "a question"` writes only the answer to stdout (with `--web` also its sources); that a model is loading, and notes, go to stderr. If there is no answer, it ends with exit code 1.
With `--web` the question must be one line of at most 300 characters: search words made from a longer text, a document for example, would go out without you seeing them.

In a script or a pipe nothing ever asks a question: a command that would have to ask ends with one sentence and exit code 1.

**One graphics card, one model.** If this PC also works for a group, or another program uses the card, a second model is slow or doesn't start. Shanidar says so before it
starts. Its own models are unloaded after 5 minutes without a question.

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

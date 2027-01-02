"""What `shanidar --help` says: the few commands for every day first. `shanidar help all` shows every command, in groups."""
EVERYDAY = """Shanidar: AI on your own PC, and together with others.

  shanidar                          talk to an AI, and let it help with the files in this folder
  shanidar run                      only chat, with a model on this PC
  shanidar run gemma3:4b "Say hi"   one answer. With --web: from Wikipedia and papers, with sources
  shanidar pull gemma3:4b           download a model
  shanidar list                     the models on this PC
  shanidar login                    sign in to your group
  shanidar chat "What is a GPU?"    one question to a model of your group
  shanidar jobs                     your work in the group, and how it stands
  shanidar worker status            this PC as part of a group
  shanidar help all                 every command

More about one command: shanidar pull --help
"""
GROUPS = {
    "Models on this PC": ("run", "pull", "list", "rm", "share", "serve", "sandbox"),
    "Assistant and chat": ("code", "chat", "models", "agents", "knowledge", "plugins"),
    "Your group: work and results": ("jobs", "job", "cancel", "groups", "group", "sweep", "submit-train", "submit-echo", "pulls", "balance", "usage"),
    "Your account and keys": ("login", "logout", "set-password", "connect", "connections", "disconnect", "fallback"),
    "This PC in a group": ("worker", "workers"),
    "For the person who runs the group": ("admin", "add-user", "reset-password", "backup", "restore", "erase-deleted"),
}
FALLBACK = {"job": "one job, with its result", "jobs": "your recent jobs", "groups": "your split jobs", "group": "one split job, with its pieces",
            "workers": "the PCs in the group", "balance": "your credits", "connections": "providers you added a key for", "disconnect": "remove a provider's key",
            "submit-echo": "a test job that only answers", "add-user": "make an account"}


def everything(commands: dict[str, str | None]) -> str:
    """`commands`: name -> its help text, from the parser, so that no command can be forgotten here."""
    rest = dict(commands)
    out = "Every command. More about one: shanidar NAME --help\n"
    for title, names in GROUPS.items():
        out += f"\n{title}\n"
        for n in names:
            if n in rest:
                out += f"  {n:<14} {rest.pop(n) or FALLBACK.get(n, '')}\n"
    if rest:
        out += "\nOther\n" + "".join(f"  {n:<14} {h or ''}\n" for n, h in rest.items())
    return out

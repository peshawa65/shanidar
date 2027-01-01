# Running a pilot (a club, a class, a lab)

For a first pilot of **3 to 5 people**. The host is the person whose PC runs the coordinator.

## How members reach the host's PC

**Recommended: Tailscale machine sharing.** The host shares **one machine** (the coordinator PC) with each member.
Members don't join the host's private network: Tailscale says sharing gives them "access to only the shared machine
in your tailnet, and nothing else", and the shared machine can't open connections back to them. It works on every
plan, including the free one, and can be revoked per person. Set it up once with
[tailscale.md, section 3](tailscale.md#3-let-members-in-share-this-one-machine).

Inviting members **into** your Tailscale network isn't recommended: they would be on the same network as your other
devices, so your access rules alone would have to keep them out. Never use Tailscale Funnel: it puts the coordinator
on the public internet.

## Host checklist

**A day before**
- [ ] Sharing works: test the address from a phone or PC that is **not** in your own Tailscale account.
- [ ] Sign-up is by invite only: `$env:SHANIDAR_OPEN_SIGNUP = "0"` in the terminal, before `scripts\start.ps1`.
- [ ] At least one trusted PC with a model is online (usually the host's own), so the first chat always works.
- [ ] Do one whole sign-up and one whole PC join yourself, with a spare invite and code.

- [ ] Mark your own account, or you can't use the volunteers' PCs either: `shanidar admin mark admin student` (or
      `researcher`). See "Who may use volunteers' PCs" below.

**Just before**
- [ ] **Back up:** `shanidar backup --keep 7`, and copy the file to a second disk. It contains secrets
      ([backup.md](backup.md)). Repeat every day of the pilot.
- [ ] **Keep the PC awake and plugged in.** If it sleeps, everything stops for everyone. Windows: Settings > System >
      Power: sleep "Never" while plugged in, and don't close the lid. Postpone Windows updates.
- [ ] Set `SHANIDAR_URL` to the address members use, then make the links and codes:

```
$env:SHANIDAR_URL = "https://<machine>.<tailnet>.ts.net"       # in PowerShell; your admin key in SHANIDAR_API_KEY
shanidar admin invite --count 5 --pilot "Club pilot" --for student    # one personal sign-up link each (shown once)
shanidar admin join-code --uses 5 --pilot "Club pilot"         # one code for their PCs
```

- [ ] Send each member, **privately**: the Tailscale share link, their own sign-up link, the join code, and the
      member guide below. A sign-up link works once and expires after 30 days; a join code expires after 3 days
      (`--hours` changes that).

**During**
- [ ] Look at the **Computers** page: who is online, and in which sandbox.
- [ ] At a meeting, everyone is using their keyboard, so their PCs only do their own work. To see PCs help each
      other, leave one alone for 2 minutes, or set `share_while_in_use` to `true` on one.
- [ ] After you update Shanidar: ask members to close start-worker and run the installer again with `-Update`.
- [ ] `shanidar admin stats --pilot "Club pilot"` shows the numbers.

**After**
- [ ] Members run `.\shanidar worker leave` in the install folder; you revoke the Tailscale shares.

## Member guide (one page, to send)

> **Welcome to the Shanidar pilot.** Shanidar is a community AI: we lend each other our computers' spare time.
> You got three things from your host: a Tailscale link, a sign-up link and a join code.
>
> **1. Connect (5 minutes).** Install Tailscale from tailscale.com and sign in with your own account (free). Open the
> Tailscale link from your host and accept. You now reach the host's Shanidar PC and nothing else of theirs.
>
> **2. Sign up (1 minute).** Open your sign-up link, choose a name and a password. Try a chat. Don't put anything
> private in it: community answers run on other members' computers.
>
> **3. Share your PC (optional; 5 minutes plus a download of about 3.4 GB).** On Windows, open PowerShell:
>
> ```
> winget install --id astral-sh.uv -e
> ```
>
> Close it, open a new one, put your host's address and your join code between the quotation marks, and run:
>
> ```
> $address = "https://shanidar.example.net"
> $code = "K7QM-4XHT-9PRA"
> irm "$address/install/worker.ps1" -OutFile install-worker.ps1
> powershell -ExecutionPolicy Bypass -File install-worker.ps1 -Url $address -Code $code
> ```
>
> When it asks for your account name, type the name from step 2. Say yes to the model if you want your PC to answer
> AI questions. Then open **start-worker** in the folder it shows. Linux or Mac: see the full guide.
>
> **What this does to your PC.** Other members' AI questions run in a sandbox that was tested on your PC: no internet,
> none of your files, nothing kept. While you use your PC, only your own requests run. If Docker is running, other
> members' training jobs can run too, in closed containers. They use your graphics card only if you allow it: the installer
> asks, and Enter means no. Close Docker if you want none of these jobs.
>
> **Stop any time:** close the start-worker window. To leave for good: `cd $env:LOCALAPPDATA\Shanidar`, then
> `.\shanidar worker leave`.
>
> **Something wrong?** Run `.\shanidar worker status` in that folder and send your host what it says. The full guide
> is at your host's address, followed by `/install/guide.md`.

## Who may use volunteers' PCs

For now, computers that members share only work for **students and researchers**. You, the host, say who that is:

```
shanidar admin invite --count 5 --pilot "Club pilot" --for student     # the new accounts are marked from the start
shanidar admin mark sara researcher                                    # or mark an account later; "none" takes it back
shanidar admin users                                                   # everyone, and their mark
shanidar admin marks                                                   # who set which mark, and when
```

- **A mark is your word, not proof.** Shanidar doesn't check anyone's student card. If you tell volunteers that their PCs help
  students and researchers, it is true only as far as your marks are.
- **Without a mark**, a member still has their own PC, their own API keys and your trusted computers. Only other volunteers'
  computers are closed to them, for every kind of work, and they are told so in one sentence.
- Accounts from before this rule, your own, and accounts the installer makes for a new PC start **without** a mark.
- To switch the rule off for the whole group, start the coordinator with `SHANIDAR_VOLUNTEERS_FOR=everyone`.

**"Only my jobs."** A member can use their own PC in the group without sharing it: `"only_my_jobs": true` in the PC's
`limits.json`. Then it works for nobody else, on a trusted PC too, and the Computers page and the numbers don't count it as shared.

## Which PCs may work for others

Whoever owns a PC can read what it is asked. So a PC only works for other members once **you agreed to it**:

- **It joined with your join code.** That is your agreement.
- **It was added with only an account** (for example from the desktop app or an older installation): it works for its owner alone, and
  is shown as waiting, until you approve it. If you say no, its owner is told that instead of "waiting". You can still change it later.

```
shanidar admin pcs               # every PC, whose it is, and whether you agreed
shanidar admin approve 7         # let PC 7 work for other members
shanidar admin approve 7 --revoke    # take it back, also for a PC that joined with a code; others' jobs on it move elsewhere at once
shanidar admin marks             # the record: marks, invites and approvals
```

Your own trusted PCs don't need this.

## Codes and accounts

- **People** sign up with their link or code (or `POST /auth/signup` with `"invite"`). Their account is tagged with
  the pilot's name. It also works when open sign-up is switched off.
- **PCs** join with the join code ([join-as-volunteer.md](join-as-volunteer.md)). A member who types their account
  name while joining keeps one account; otherwise the PC gets a new account of its own, and both are counted.
- **Numbers**: `shanidar admin stats` prints them, `--json` gives every figure with its definition, and the web
  page's admin panel shows the same data (`GET /admin/stats`).

## What the numbers are, and aren't

They're **counts only**: no message text, no prompts, no names, no per-person rows. The admin's own accounts
(your testing) are left out unless you add `--include-admin`. Every answer carries its definitions:

| Figure | Meaning |
| --- | --- |
| accounts / new / active | accounts in scope; created in the window; made at least one AI request, agent run or job in the window |
| AI requests | chat requests in the window (agent runs' model calls included) plus requests to outside providers |
| where | local = the person's own PC, community = other people's PCs, provider = their own key with an outside AI company |
| volunteer PCs / joined / online now / with the AI sandbox | PCs not run by the platform (in a pilot: joined with its codes) |
| PCs only for their owner | of those volunteer PCs, the ones set to "only my jobs": they help nobody else |
| online-hours | clock hours in which a volunteer PC sent at least one heartbeat. It means "available", not "busy" |
| jobs moved after a PC failure | jobs put back in the queue because their PC failed or vanished, then run elsewhere; and how many then succeeded |
| handed back by owners | jobs a PC's owner took back (pause), and how many another PC finished |

Honest caveats:
- In a small pilot, a count of 1 or 2 can still point to a person if the room knows who did what. Share the
  totals, not breakdowns of tiny groups.
- Online-hours only exist from the moment this feature was installed.
- Requests that went straight to a provider count from the gateway's log; nothing is known about their content.

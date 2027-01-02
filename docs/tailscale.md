# Connecting machines with Tailscale

Tailscale puts every machine (this laptop, the gaming PC, later the Xeon and old PCs, even a friend's PC abroad) on one private network. Workers reach the coordinator without an ISP router, port forwarding or anything exposed to the public internet.

## 1. Coordinator machine (this laptop for now)

1. Sign in once: run `tailscale up` (or click the Tailscale tray icon → Log in) and finish in the browser.
2. Keep the coordinator bound to localhost and let Tailscale publish it **only to your tailnet**, with HTTPS:
   ```powershell
   .venv\Scripts\python.exe -m uvicorn shanidar.coordinator.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
   tailscale serve --bg 8000
   tailscale serve status        # shows https://<machine>.<tailnet>.ts.net
   ```
   `serve` is tailnet-only. Never use `tailscale funnel` here — that would publish it to the whole internet.

## 2. Your own machines

1. Install Tailscale and sign in to the **same** tailnet (`winget install --id Tailscale.Tailscale -e`, then `tailscale up`).
2. Copy the project (or `git clone` it), then `uv sync`.
3. Register once against the coordinator URL from step 1, with the admin key (registered as **trusted**):
   ```powershell
   $env:SHANIDAR_URL = "https://<machine>.<tailnet>.ts.net"
   uv run python -m shanidar.worker.agent --name gaming-pc --api-key <key>
   ```
4. Optional: `--auto-pause`: while you use that PC, only your own jobs run on it.

## 3. Let members in: share this one machine

For other people, use Tailscale's **machine sharing**, not an invitation into your tailnet. (Checked against
Tailscale's documentation on 2026-12-22; not yet tried with a second person.)

- Tailscale: "Sharing gives the recipient access to only the shared machine in your tailnet, and nothing else."
- By default a shared machine "can receive incoming connections... but cannot start connections" to them.
- "Sharing is available for all plans." The member needs a Tailscale account of their own (free) in which they are
  the owner or an admin, which is the case for a personal account.

**Before you share anything, limit the port.** Shared people should reach the coordinator's web address and not, for
example, Windows file sharing. In the admin console > Access controls, use rules like these (merge them with any
you already have, and use the console's preview and tests before saving):

```jsonc
{
  "grants": [
    // your own devices: full access, as today
    { "src": ["autogroup:member"], "dst": ["*"], "ip": ["*"] },
    // people you shared a machine with: only its HTTPS address
    { "src": ["autogroup:shared"], "dst": ["*"], "ip": ["tcp:443"] }
  ]
}
```

`"dst": ["*"]` doesn't open your other machines: shared people only ever reach machines you shared with them. If your
policy still has the rule that lets everyone reach everything (`"src": ["*"]`), remove it, or it wins over the limit
above. Use `autogroup:member` for your own devices, not `autogroup:admin`: Tailscale lists the owner as a separate role
(`autogroup:owner`), while `autogroup:member` covers every direct member and leaves out the people you share with.

The default policy also has a `nodeAttrs` entry that allows Funnel. Delete that entry too: Shanidar never uses Funnel,
which would put the coordinator on the public internet.

**Then share:** admin console > Machines > the coordinator PC > Share. Send each member their own single-use link
(unused links expire after 30 days). They must use the **full** name, `https://<machine>.<tailnet>.ts.net`; short names
don't work across a share. To remove someone: the same page > Revoke.

**Two traps**
- **Don't tag the coordinator machine.** Tailscale: "A machine cannot be shared with a tag". (An earlier version of
  this page told you to tag it. That only fits a tailnet without shared members.)
- **Key expiry.** Check on the Machines page when the coordinator PC's key expires. If that falls inside the pilot,
  renew it or turn expiry off for that machine, or everyone is cut off that day.

**Test it** with an account that isn't yours before inviting anyone: the web page should open, and nothing else on that
PC, or on your other devices, should answer.

Tailscale only protects the *network path*. Job access is still controlled by the platform's own worker tokens, the
private-job rule, and the sandboxes ([isolation.md](isolation.md)).

Sources: [sharing](https://tailscale.com/kb/1084/sharing), [serve](https://tailscale.com/kb/1312/serve),
[grants](https://tailscale.com/docs/reference/syntax/grants), [tags](https://tailscale.com/kb/1068/tags).

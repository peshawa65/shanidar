# Join this Windows PC to a Shanidar coordinator as a volunteer worker.
#
#   powershell -ExecutionPolicy Bypass -File install-worker.ps1 -Url https://<coordinator> -Code ABCD-EFGH-JKMN
#
# What it does (and doesn't):
#   * checks for uv (Python manager) and Docker (optional) and tells you what is missing - it never installs
#     system software for you;
#   * installs Shanidar into its own folder (default %LOCALAPPDATA%\Shanidar), nothing system-wide;
#   * joins this PC with your one-time code (as an untrusted volunteer) and writes a limits file you can edit;
#   * tests the AI sandbox built into Windows, and offers (asks first) to download an AI model;
#   * does NOT start anything automatically at login; it creates start-worker.cmd for you to run.
#
# Later, when your group updates Shanidar: close the start-worker window and run it again with -Url ... -Update.
param(
    [Parameter(Mandatory = $true)][string]$Url,
    [string]$Code = '',
    [string]$Name = '',     # what this PC is called in the group (asked; never the computer's own name by itself)
    [string]$Source = '',   # default: <Url>/install/shanidar.zip, the exact code the coordinator runs
    [string]$InstallDir = (Join-Path $env:LOCALAPPDATA 'Shanidar'),
    [string]$Account = '',  # the name you signed up with on the web page (asked; the password is asked, never stored)
    [string]$ApiKey = $env:SHANIDAR_API_KEY,   # or: add this PC to that account with an API key
    [string]$WorkerHome = (Join-Path $env:USERPROFILE '.shanidar\worker'),   # this PC's worker settings
    [string]$Model = 'ask',                                     # download this AI model? ask | no | gemma3:4b ...
    [ValidateSet('ask', 'yes', 'no')][string]$Sandbox = 'ask',  # only if Windows' own sandbox can't be used: Docker's
    [switch]$Update                                             # already joined: only install the group's current version
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Have($cmd) { [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
$CanAsk = [Environment]::UserInteractive -and -not [Console]::IsInputRedirected
function Yes($question) { $CanAsk -and ((Read-Host "$question [y/N]") -match '^\s*(y|yes)\s*$') }

# People paste addresses without https://, with a slash, or a whole invite link: keep just the server.
$Url = $Url.Trim()
if ($Url -notmatch '^https?://') { $Url = "https://$Url" }
try { $Url = ([Uri]$Url).GetLeftPart([UriPartial]::Authority) } catch { Say "'$Url' is not a web address." 'Red'; exit 1 }
if (-not $Code -and -not $Update) { Say 'A join code is needed: -Code ABCD-EFGH-JKMN (ask the person who runs your group).' 'Red'; exit 1 }

Say "Shanidar volunteer setup -> $Url" 'Cyan'

# 1. Requirements -------------------------------------------------------------------------------------------
if (-not (Have 'uv')) {
    Say "uv (the Python installer we use) is not installed. Install it, open a NEW terminal, and run this again:" 'Yellow'
    Say "    winget install --id astral-sh.uv -e        (or see https://docs.astral.sh/uv/)" 'Yellow'
    exit 1
}
$docker = $false
if (Have 'docker') { try { $docker = [bool](& docker version --format '{{.Server.Version}}' 2>$null) } catch { } }
if ($docker) { Say "  Docker: running (other people's training jobs can run on this PC too, in containers without internet)" 'Green' }
else { Say "  Docker: not running. That's fine: it's optional, and only for other people's training jobs, not for AI questions" }
try { Invoke-WebRequest "$($Url.TrimEnd('/'))/health" -UseBasicParsing -TimeoutSec 10 | Out-Null; Say "  Your group: reachable" 'Green' }
catch { Say "Cannot reach $Url ($($_.Exception.Message)). Check the address (and Tailscale, if your group uses it)." 'Red'; exit 1 }

# llama.cpp needs Microsoft's C++ runtime. Most PCs have it; a fresh Windows may not. We only say it: installing it needs administrator rights
$system = if (Test-Path "$env:SystemRoot\Sysnative") { "$env:SystemRoot\Sysnative" } else { "$env:SystemRoot\System32" }
if (@('MSVCP140.dll', 'VCRUNTIME140.dll', 'VCRUNTIME140_1.dll') | Where-Object { -not (Test-Path (Join-Path $system $_)) }) {
    Say "  A free part of Windows is missing, the Microsoft Visual C++ Redistributable. Without it, AI models can't run on this PC." 'Yellow'
    Say '  Get it from Microsoft: https://aka.ms/vs/17/release/vc_redist.x64.exe (it asks for administrator rights). You can do that later too.' 'Yellow'
}

# 2. Install into its own folder ----------------------------------------------------------------------------
$start = Join-Path $InstallDir 'start-worker.cmd'
$short = Join-Path $InstallDir 'shanidar.cmd'
$joined = Test-Path (Join-Path $WorkerHome 'worker.json')
if ($joined -and -not $Update) {
    Say "This PC has already joined (settings in $WorkerHome)." 'Yellow'
    Say "  To start sharing:                 $start"
    Say "  To get the group's newer version: run this again with -Update instead of -Code"
    Say "  To join again with a new code:    first run  & `"$short`" worker leave"
    exit 1
}
if ($Update -and -not $joined) { Say "This PC hasn't joined yet, so there is nothing to update: use -Code." 'Red'; exit 1 }
if (-not $Source) { $Source = "$($Url.TrimEnd('/'))/install/shanidar.zip" }
$venv = Join-Path $InstallDir 'venv'
$py = Join-Path $venv 'Scripts\python.exe'
New-Item -ItemType Directory -Force $InstallDir | Out-Null
Say "Installing Shanidar into $InstallDir (uv may download its own Python 3.12 into its cache)..."
# --clear: a first try that stopped halfway (a mistyped code, no internet) must not block the next one
& uv venv $venv --python 3.12 --quiet --clear
if ($LASTEXITCODE -ne 0) { Say 'Creating the Python environment failed (see above). If Shanidar is running, close its window first.' 'Red'; exit 1 }
# refresh: the address stays the same when the group updates, so never reuse an older download
& uv pip install --python $py --quiet --refresh-package shanidar --reinstall-package shanidar "shanidar @ $Source"
if ($LASTEXITCODE -ne 0) { Say "Installing from $Source failed (see above)." 'Red'; exit 1 }
if ($Update) { Say "Updated. Start sharing again: $start" 'Green'; exit 0 }

# 3. Owner limits (first, so the very first capabilities sent already respect them), then join ----------------
$home_ = $WorkerHome
$env:SHANIDAR_WORKER_HOME = $home_        # paths go through the environment, never into code or a pipe: a Windows
$env:PYTHONIOENCODING = 'utf-8'           # user name with non-English letters must not break anything
& $py -c "import os, psutil; from pathlib import Path; from shanidar.worker.limits import write_default; write_default(Path(os.environ['SHANIDAR_WORKER_HOME']), psutil.cpu_count(logical=False) or 1, psutil.virtual_memory().total / 2**30)"
if ($LASTEXITCODE -ne 0) { Say "Couldn't write the limits file in $home_ (see above)." 'Red'; exit 1 }
if (-not $Account -and -not $ApiKey -and $CanAsk) {
    Say ''
    Say 'Did you already sign up on the web page? Then this PC should belong to that account.' 'Cyan'
    $Account = (Read-Host 'Your account name (or just press Enter to make a new account)').Trim()
}
$joinArgs = @('-m', 'shanidar.worker.agent', '--url', $Url, '--join', $Code, '--home', $home_, '--register-only')
if ($Name) { $joinArgs += @('--name', $Name) }
if ($Account) { $joinArgs += @('--account', $Account) }   # asks for the password itself
elseif ($ApiKey) { $joinArgs += @('--api-key', $ApiKey) }
& $py @joinArgs
if ($LASTEXITCODE -ne 0) { Say 'Joining failed (see the message above). Nothing is left running; fix it and run the same command again.' 'Red'; exit 1 }

# 4. Start script and a short command -----------------------------------------------------------------------
# Paths are written relative to the script or %USERPROFILE%, so names like C:\Users\<non-English name> survive cmd's old encodings.
$homeInCmd = if ($home_.StartsWith($env:USERPROFILE + '\')) { '%USERPROFILE%' + $home_.Substring($env:USERPROFILE.Length) } else { $home_ }
Set-Content -Encoding Oem $start (@('@echo off', 'title Shanidar - close this window to stop sharing',
    "`"%~dp0venv\Scripts\python.exe`" -m shanidar.worker.agent --url $Url --home `"$homeInCmd`" --auto-pause",
    'if errorlevel 1 pause') -join "`r`n")
Set-Content -Encoding Oem $short (@('@echo off', "set `"SHANIDAR_WORKER_HOME=$homeInCmd`"", "set `"SHANIDAR_URL=$Url`"",
    '"%~dp0venv\Scripts\shanidar.exe" %*') -join "`r`n")
$cli = Join-Path $venv 'Scripts\shanidar.exe'

# 5. Where other people's AI questions run: Windows' own sandbox if its self-test passes, else Docker's ------
Say ''
Say "Testing this PC's AI sandbox (about 20 seconds)..."
$state = $null
$ErrorActionPreference = 'Continue'      # Windows PowerShell stops at anything a program writes to its error output
try { $state = (& $cli sandbox status --json 2>$null) | ConvertFrom-Json } catch { }
$ErrorActionPreference = 'Stop'
if ($state -and $state.os_sandbox.ok) {
    Say '  AI sandbox: ready. It is built into Windows, and the test passed: from inside it there is no internet, no' 'Green'
    Say '  way back to this PC, and none of your files. Other members'' AI questions only ever run there.' 'Green'
} elseif ($state) {
    Say "  Windows' own AI sandbox can't be used on this PC: $($state.os_sandbox.reason)" 'Yellow'
    if ($state.missing -eq 'image') {
        $gb = '{0:N1}' -f ($state.image_mb / 1024)
        Say "  Docker's virtual machine can do it instead, after a one-time download of about $gb GB." 'Cyan'
        if ($Sandbox -eq 'yes' -or ($Sandbox -eq 'ask' -and (Yes "  Download it now (about $gb GB)?"))) {
            & $cli sandbox pull
            if ($LASTEXITCODE -eq 0) { & $cli sandbox check }
        } else { Say "  Skipped. Any time later: & `"$short`" sandbox pull" 'Yellow' }
    } elseif ($state.missing -ne 'model') {
        Say '  So this PC takes no AI questions from other members for now. You can still use Shanidar, and run models for yourself.' 'Yellow'
    }
} else { Say "  The test didn't finish. Try it later: & `"$short`" sandbox check" 'Yellow' }

# 6. A model to answer with -----------------------------------------------------------------------------------
if ($state -and -not $state.models) {
    if ($Model -eq 'ask') {
        $Model = 'no'
        Say ''
        Say 'To answer AI questions, this PC needs an AI model. gemma3:4b is a 3.3 GB download. You can use it too.' 'Cyan'
        if (Yes 'Download gemma3:4b now (3.3 GB)?') { $Model = 'gemma3:4b' }
    }
    if ($Model -ne 'no') {
        & $cli pull $Model
        if ($LASTEXITCODE -ne 0) { Say "The download didn't finish. Try again any time (it continues): & `"$short`" pull $Model" 'Yellow' }
    } else { Say "Until you download one, this PC answers no AI questions: & `"$short`" pull gemma3:4b" 'Yellow' }
}
if ($docker -and (Have 'nvidia-smi')) {
    Say ''
    Say "May programs that come through the group use this PC's graphics card?" 'Cyan'
    Say "  What it's good for: students and researchers can train their models on it."
    Say '  The risk: their program runs in a closed container, but it reaches your graphics driver. A fault in the driver could'
    Say '  let it out of the container, to your files and programs. Nobody has proven that wall.'
    Say '  AI questions use the card either way. Programs need this yes, also your own if you send them through the group.'
    if (Yes '  Allow it?') { & $cli worker allow-gpu-programs --yes }
    else { Say "  Not allowed. You can change that any time: & `"$short`" worker allow-gpu-programs" }
}

Say ''
Say 'Done. This PC has joined as a volunteer. Nothing runs until you start it.' 'Green'
Say "  Start sharing:   open  $start"
Say '                   Keep its window open; close it to stop.'
Say "  Your limits:     $home_\limits.json   (processors, memory, graphics card, hours; changes apply in seconds)"
Say "  Other commands:  cd `"$InstallDir`"   then"
Say '                     .\shanidar worker status      what this PC is doing, and why'
Say '                     .\shanidar worker pause       stop taking work (resume: continue)'
Say '                     .\shanidar worker leave       leave for good'
Say "  What runs here and what we can see: $Url/install/guide.md"

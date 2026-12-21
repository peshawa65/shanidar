# Writing Shanidar plugins

A plugin is something you build once and run many times: a reusable AI instruction or a small Python program. You can keep it private (your own tools and research code) or share it with everyone.

## Two kinds

| Kind | What it is | What running it does |
| --- | --- | --- |
| **prompt** | An instruction for an AI model (a system prompt), with a suggested model | Starts a **chat job**: your instruction + the user's input go to the model. Counts toward the free chat limit like any community chat |
| **script** | A short Python program | Starts a **sandboxed batch job** on a worker PC, in the image `shanidar/py-numpy:1` (Python 3.12 + numpy) |

## The script contract: `INPUT` and `output()`

Shanidar adds a few lines in front of your code, so you write only the logic:

```python
# INPUT is already defined: whatever the user passed (a string, a number, a list or a dict), or None
text = INPUT["text"] if isinstance(INPUT, dict) else str(INPUT or "")
output({"characters": len(text)})   # call output() once with anything JSON-serialisable
```

- `INPUT` — the run's input, decoded from JSON. A plain-text input arrives as a string.
- `output(obj)` — writes your result; the user sees exactly this object. Call it once, at the end.
- Printing (`print(...)`) goes to the job log, which the user can read for debugging.
- If you don't call `output()`, or the script raises an error, the job fails and the error appears in the log.

Examples to copy: [`examples/plugins/word_stats.py`](../examples/plugins/word_stats.py) (text statistics, works with Kurdish/Arabic script), [`examples/plugins/csv_stats.py`](../examples/plugins/csv_stats.py) (numpy column statistics from CSV text), [`examples/plugins/summarizer.prompt.md`](../examples/plugins/summarizer.prompt.md) (a prompt plugin).

[Unit converter](../examples/plugins/unit_converter.py) takes `{"value": 5, "from": "km", "to": "mi"}` and returns `{"value": 3.107, "unit": "mi"}`. Results are rounded to three decimal places. Use two units from the same group (case-sensitive):

- Length: mm, cm, m, km, in, ft, mi
- Mass: g, kg, oz, lb
- Volume: mL, L, m3, US gal
- Temperature: °C (C), °F (F), K

## Sandbox limits (script plugins)

Scripts run on other people's computers, so they are locked down:

| Limit | Value |
| --- | --- |
| Network | **none** — no internet, no local network. Pass data in through `INPUT` |
| Filesystem | read-only, except a private temp folder and the result file |
| User | non-root, no Linux capabilities, no privilege escalation |
| CPUs | 1–4 (default 1) |
| Memory | 64 MB – 4 GB (default 512 MB) |
| Code size | 20,000 characters |
| Input size | 8,000 characters of JSON per run (prompt plugins: up to 32,000 characters of text) |
| Code + input together | must fit one command line on the worker: about 26,000 characters of code and 28,000 of code + input **after quoting**. Quotes (`"`) and backslashes (`\`) count roughly double, so code or input full of them hits the limit sooner — the run is refused with a clear "too large" error (HTTP 413) |
| Libraries | Python standard library + numpy. Nothing can be installed at run time |

## Private and public

- **Private** (default): only you can see and run it. Good for research code and personal tools.
- **Public**: listed in the plugin directory for everyone — but **only versions an admin has approved**. Every new version of a public plugin goes back to review; until it's approved, other people keep getting the last approved version. The reviewer sees the exact code, and each version stores its SHA-256 fingerprint, so what was reviewed is exactly what runs.
- **Install** a plugin to keep it in your list. **Fork** a plugin to get your own private copy you can change.
- **Archive** hides a plugin instead of deleting it, so past runs and forks keep their history.

## Who runs your input

By default every plugin run is **"trusted PCs only"**: it goes to the platform's own trusted machines, because a plugin's input may be private (your documents, your data). If your input isn't sensitive, choose **community compute** (`--community`) to let volunteer PCs run it too — they can see the input.

## Command line

```powershell
# write and test privately
shanidar plugins create --name "Word stats" --kind script --file examples\plugins\word_stats.py --description "Words and sentences"
shanidar plugins run word-stats --input "Shanidar shares computers." --wait
shanidar plugins run csv-stats --input-file data.csv --wait            # input = the file's text
shanidar plugins run word-stats --input-json "{\"text\": \"hi\", \"top\": 3}" --wait

# prompt plugins
shanidar plugins create --name "Summarizer" --kind prompt --file examples\plugins\summarizer.prompt.md --model gemma3:4b
shanidar plugins run summarizer --input-file report.txt --wait          # answer streams as it is written

# new version, then share it (goes to review)
shanidar plugins update word-stats --file word_stats.py --changelog "count sentences ending in ؟"
shanidar plugins publish word-stats          # unpublish to make it private again

# use other people's plugins
shanidar plugins list                        # -q TEXT to search, --mine, --installed, --kind script
shanidar plugins show csv-stats              # see the exact code before running it
shanidar plugins install csv-stats
shanidar plugins fork csv-stats --new-slug my-csv-stats

# admins
shanidar plugins review-queue
shanidar plugins review word-stats 2 approve --note "looks good"
```

Tip for PowerShell: JSON in `--input-json` needs escaped quotes (`\"`). It is usually easier to put the input in a file and use `--input-file`.

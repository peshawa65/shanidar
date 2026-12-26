# Knowledge: ask questions about your own documents

Knowledge lets you ask questions in plain words about **your own** documents: meeting notes, guidelines,
policies, reading lists, spreadsheets. It answers **only from those documents** and shows you exactly where each
answer came from. If the answer isn't in your documents, it tells you so instead of making something up.

You don't need to know anything about AI to use it.

## How to use it

1. Put your documents in a **Files** workspace (on the web page: *Files*, or `shanidar` on your computer).
   It reads plain text (`.txt`), Markdown (`.md`), **PDF** and spreadsheet tables (`.csv`).
2. Make the workspace into a **knowledge collection** and let it read your files. This takes a minute or two
   the first time; after that, only new or changed files are read again.
3. **Ask a question.** You get a short answer with numbers like [1], and under it the sources: the file
   name and the page (for a PDF), the section (for notes with headings) or the rows (for a table).

From the command line:

```
shanidar knowledge create "Health centre" --workspace "My files"
shanidar knowledge index "Health centre"            # run again after you add or change files
shanidar knowledge ask "Health centre" "When is the next staff meeting?"
```

A real example (sample documents, on a laptop):

```
Q: At what temperature does the autoclave run?
A: The autoclave runs at 134 degrees Celsius for 3 minutes. [1]
   Sources: [1] infection control.pdf, page 2

Q: How many parking spaces does the health centre have?
A: This isn't in your documents.
```

## Can I trust the answers?

- **Check the source.** Every answer shows the file and page it used. For anything that matters, especially
  in medicine, open that page and read it yourself. The AI can misread or summarise badly; your document is the
  authority, not the AI.
- **"Not in your documents" is a real answer.** It means nothing in your files clearly answered the question.
  It doesn't mean the answer doesn't exist; it may just not be in what you uploaded.
- **It doesn't know anything else.** It doesn't use the internet or general knowledge, only your files. That's
  deliberate: you can always see where an answer came from.
- **It is not a medical device.** Don't use it to diagnose or treat patients. Use it to find things in your
  own guidelines, notes and policies quickly.

## Who can see my documents?

- Your documents and the searchable copy made from them are kept on the **Shanidar server**, in your account.
  Nobody else's account can open them.
- Reading and answering run **only on computers the platform trusts, or on your own PC**, **never on
  volunteers' computers**. This is the same rule as for Files.
- If you choose an outside AI company's model yourself (with your own key), the passages needed for the answer
  are sent to that company. Shanidar warns you when that's the case.
- **Don't upload what you're not allowed to share.** For patient information: only with permission, and
  de-identified (names, dates of birth and ID numbers removed), as your rules require.

## What it can't do yet

- **Scanned PDFs** (pictures of pages) have no text to read. Use a PDF with real text, or a text copy.
- **PDFs in Arabic script** (used by many languages): the text is made searchable whichever way the PDF stores its letters. But **some of them,
  when saved as PDF by Word, still come out badly**, with spaces inside words: in our tests with one such language only 23–66% of the words were right. Save such a
  document as plain text (`.txt`, UTF-8) instead, which is read exactly.
- **PDFs you indexed before 23 December 2026:** if they hold text in Arabic script, it may have been stored in a form no question can match.
  Those files are marked in the collection. Index the collection again and they are read again; nothing is re-read until you do.
- **Word and PowerPoint files** aren't read yet. Save them as PDF first.
- Each question stands alone: it doesn't remember your previous question yet.
- Finding the passages is exact (every one is compared), and runs beside everything else: other people's requests don't wait
  for it. On the dev laptop it takes about 0.4 s for 5,000 passages, and about 1.5 s for 20,000.
- Limits per person: 20 collections, 20,000 passages per collection, 60,000 in total (on the coordinator's disk, up to about
  300 MB). A typical 10-page document is about 20-40 passages, so one collection holds roughly 5,000 pages.

## For administrators

- Answers use `community/qwen2.5:7b` by default (`SHANIDAR_KNOWLEDGE_MODEL`); passages are found with
  `nomic-embed-text` (`SHANIDAR_KNOWLEDGE_EMBED_MODEL`). Both must be on a trusted computer, or on the user's own.
- A passage counts as relevant above a similarity of 0.5 (`SHANIDAR_KNOWLEDGE_MIN_SCORE`). On our sample
  documents the right passages scored 0.68–0.84. When nothing clears the bar, no model is called at all.
- Speed on the dev laptop (RTX 3070, sample documents): reading 2 files took about 2 minutes the first time, mostly
  loading the models; answers took 10–55 seconds (the first one includes loading the answer model).
- API: `POST/GET /knowledge`, `GET/DELETE /knowledge/{id}`, `POST /knowledge/{id}/index`,
  `POST /knowledge/{id}/ask`. Agents can use a collection as the `search_knowledge` tool.

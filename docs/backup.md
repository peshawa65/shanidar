# Backup and restore

Run these on the PC where the coordinator runs.

```
shanidar backup                      # one file in ~/.shanidar/backups (Windows: C:\Users\<you>\.shanidar\backups)
shanidar backup --to E:\backups --keep 7
shanidar restore C:\Users\<you>\.shanidar\backups\shanidar-backup-20261212-031500.zip
```

## What is in a backup

The database (accounts, jobs, agent history, the credit ledger, plugins, join codes), user files, results,
logs and checkpoints of jobs, `secret.key` (it decrypts members' saved provider keys) and `admin.key`. Worker
settings, process logs and PID files are not included.

**A backup contains secrets and is not encrypted.** Anyone who can read it can sign in as any member and use
their provider keys. On Windows the file is restricted to your account; on Linux/macOS it is mode 600. Keep it
off shared folders, email and git. Copy it to a second disk as well, because a backup on the same disk is
lost together with that disk.

## Backing up while the coordinator runs

That's fine. For a few milliseconds the backup holds the database's write lock and takes the database
(SQLite's online backup API) and the user files at the same moment, so they always match. Requests just wait
that long. Every user file is checked against the checksum the database has for it, and the archive is read
back and verified before it gets its final name.

`--keep N` then deletes older backups beyond the newest N. It only deletes files that this command made for
this coordinator: the name pattern and the manifest inside must both match. Anything else in the folder is
left alone.

New backups don't copy the database's free space, so they contain no text that was deleted before.

## Restoring

1. Stop the coordinator: `powershell -ExecutionPolicy Bypass -File scripts\stop.ps1`.
   Restore refuses while any process has the database open.
2. `shanidar restore <file>` checks every checksum and the database's integrity **before** changing anything.
   A damaged archive, or one with unexpected paths in it (such as `../`), is refused.
3. Your current data is **moved aside**, never overwritten, to `data/before-restore-<time>/`. If the swap fails
   halfway, everything is put back. Delete that folder once you're happy; it contains secrets too.
4. Start the coordinator again.

After a restore, everything is as it was when the backup was made: PCs that joined later must join again, and
passwords, API keys, revoked keys and join codes are back to their state at that time.

## Text that was deleted

Deleting a chat, a file or an agent run removes its text from the database file, usually within about a minute. Text deleted with a version from before
2027 can still be in the file's free space. To remove that too, once:

1. Stop the coordinator.
2. `shanidar erase-deleted`. It checks the free space, makes a backup and rewrites the database. Chats, files and accounts stay.
3. Start the coordinator again.

What this can't do: backups made before a deletion still contain the text, until you delete them. And a disk can keep traces of overwritten data, above
all an SSD. Encrypting the disk helps against that.

Use `--data DIR` with each command if the data folder isn't the default `data/`.

# csv-stats: mean / min / max / count for every numeric column of a CSV.
# Input:  the CSV text itself (first row = column names), e.g. "city,temp\nLima,19\nOslo,4"
#         or {"csv": "...", "delimiter": ";"}
# Output: {"rows": n, "columns": {"temp": {"count": 2, "mean": 29.0, "min": 27.0, "max": 31.0}, ...},
#          "skipped": ["city"]}     <- columns that are not numbers
import csv
import io

import numpy as np

data = INPUT if isinstance(INPUT, dict) else {"csv": INPUT or ""}
reader = csv.reader(io.StringIO(str(data.get("csv", "")).strip()), delimiter=data.get("delimiter", ","))
rows = [r for r in reader if any(cell.strip() for cell in r)]
if not rows:
    output({"error": "empty CSV"})
    raise SystemExit

header, body = [h.strip() for h in rows[0]], rows[1:]
columns, skipped = {}, []
for i, name in enumerate(header):
    cells = [r[i].strip() for r in body if i < len(r) and r[i].strip()]
    try:
        values = np.array([float(c) for c in cells], dtype=float)
    except ValueError:
        skipped.append(name)
        continue
    if values.size == 0:
        skipped.append(name)
        continue
    columns[name] = {"count": int(values.size), "mean": round(float(values.mean()), 4),
                     "min": float(values.min()), "max": float(values.max())}

output({"rows": len(body), "columns": columns, "skipped": skipped})

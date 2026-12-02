"""Run quality checks over everything in data/ and write data/quality_report.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from regime_lab.config import DATA_DIR
from regime_lab.data.quality import check

rows = []
for path in sorted(DATA_DIR.glob("*/*.parquet")):
    r = check(pd.read_parquet(path))
    expected = r.rows + r.missing_bars
    biggest = max(r.gaps, key=lambda g: g[2]) if r.gaps else None
    rows.append({
        "venue": path.parent.name, "file": path.stem, "rows": r.rows,
        "first": r.first, "last": r.last, "missing_bars": r.missing_bars,
        "coverage_pct": round(100 * r.rows / expected, 3) if expected else 0,
        "gaps": len(r.gaps),
        "largest_gap": f"{biggest[2]} bars after {biggest[0]}" if biggest else "",
        "duplicates": r.duplicates, "out_of_order": r.out_of_order, "bad_ohlc": r.bad_ohlc,
        "non_positive_price": r.non_positive_price, "zero_volume_bars": r.zero_volume_bars,
        "ok": r.ok,
    })
report = pd.DataFrame(rows)
report.to_csv(DATA_DIR / "quality_report.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print(report.to_string(index=False))

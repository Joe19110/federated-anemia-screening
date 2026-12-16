"""Data-quality audit of the raw Puskesmas Baja registers (original tabs only)."""
import sys
import pandas as pd

x = pd.read_excel(sys.argv[1], sheet_name=["2024", "2025", "2026"], header=[0, 1])
rows = []
for yr, d in x.items():
    d.columns = [a if str(b).startswith("Unnamed") else b for a, b in d.columns]
    d = d[pd.to_numeric(d["No"], errors="coerce").notna()]
    content = [c for c in d.columns if c not in ("No", "Nama")]
    dup = d.duplicated(subset=content, keep="first").sum()
    hb = d["HB"].astype(str).str.strip()
    tested = ~hb.str.lower().str.contains("tidak diperiksa|nan")
    anem = hb.str.lower().str.startswith("anemia")
    numeric_hb = pd.to_numeric(d["HB"], errors="coerce").notna().sum()
    bb_missing = pd.to_numeric(d["BB"], errors="coerce").isna().mean()
    dd = d[~d.duplicated(subset=content, keep="first")]
    hb2 = dd["HB"].astype(str).str.strip().str.lower()
    t2 = ~hb2.str.contains("tidak diperiksa|nan"); a2 = hb2.str.startswith("anemia")
    rows.append(dict(year=yr, records=len(d), exact_duplicates=int(dup),
                     unique_records=len(dd), unique_hb_tested=int(t2.sum()), unique_anemia=int(a2.sum()),
                     hb_tested=int(tested.sum()), hb_numeric_values=int(numeric_hb),
                     anemia_any=int(anem.sum()), weight_missing_pct=round(100 * bb_missing, 1)))
    print(yr, hb.value_counts().head(8).to_dict())
res = pd.DataFrame(rows)
res.to_csv(sys.argv[2], index=False)
print(res.to_string(index=False))

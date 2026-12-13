"""Make the two SYNTHETIC demo files for the Puskesmas page of the app.

Every value is drawn at random. No row is a real patient, and nothing comes from the Puskesmas registers
or IFLS. The files only exist so the upload, duplicate removal and report can be shown in a demo.

  app/demo/contoh_register_SINTETIS.xlsx   the e-Kohort layout (two header rows, Hb as a category,
                                           a Nama column with placeholder names, some duplicate rows)
  app/demo/contoh_template_SINTETIS.csv    the recommended format (Hb in g/dL with the test date,
                                           blood pressure, a few duplicates and typing errors)
Usage: python make_demo_files.py app/demo
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

OUTDIR = Path(sys.argv[1] if len(sys.argv) > 1 else "app/demo")
OUTDIR.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
MONTHS = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Ags", "Sep", "Okt", "Nov", "Des"]
VILLAGES = ["DESA CONTOH A", "DESA CONTOH B", "DESA CONTOH C", "DESA CONTOH D"]
HB_CATS = ["Tidak Anemia (>=11)", "Tidak diperiksa Hb", "Anemia Ringan (10-10,9)", "Anemia Sedang (7-9,9)"]


def woman(i):
    lmp = pd.Timestamp("2026-03-20") + pd.Timedelta(days=int(rng.integers(0, 230)))
    h = round(float(rng.normal(152, 5.5)), 0)
    w = round(float(rng.normal(56, 9)), 0)
    visits = sorted({lmp + pd.Timedelta(days=int(d)) for d in rng.integers(40, 270, rng.integers(1, 7))})
    visits = [v for v in visits if v <= pd.Timestamp("2026-12-10")] or [lmp + pd.Timedelta(days=40)]
    return dict(no=i, nama=f"Contoh {i:03d}", desa=VILLAGES[rng.integers(0, 4)], age=int(rng.integers(18, 42)),
                grav=int(rng.choice([1, 1, 2, 2, 3, 4])), lmp=lmp, bb=w if rng.random() > 0.25 else None,
                tb=h if rng.random() > 0.25 else None, lila=round(float(rng.normal(26, 3)), 0),
                lila_given=rng.random() > 0.3,
                hb=rng.choice(HB_CATS, p=[0.42, 0.50, 0.05, 0.03]), visits=visits)


rows = [woman(i) for i in range(1, 61)]
for j in rng.choice(60, 8, replace=False):          # exact copies, as found in the real registers
    rows.append(dict(rows[j]))
for j in rng.choice(60, 4, replace=False):          # the same woman entered again with another weight
    r = dict(rows[j])
    r["bb"] = (r["bb"] or 55) + 1
    r["visits"] = r["visits"][:1]
    rows.append(r)
order = rng.permutation(len(rows))
rows = [rows[k] for k in order]

wb = Workbook()
ws = wb.active
ws.title = "2026"
top = (["No", "Nama", "Prov", "Kab/Kota", "Kec", "Pukesmas", "Desa/Kel", "Sumber Pembiayaan", "Usia Ibu",
        "Kehamilan Ke-", "Jarak Kehamilan", "HPHT", "BB", "TB", "LILA", "IMT", "Skrining Imunisasi TT", None,
        "Pemeriksaan Lab", None, None, "2026"] + [None] * 11)
sub = ([None] * 16 + ["Status Imunisasi", "Tanggal Imunisasi", "HB", "Protein Urin", "Gula Darah"] + MONTHS)
ws.append(top)
ws.append(sub)
for c in range(1, 17):
    ws.merge_cells(start_row=1, end_row=2, start_column=c, end_column=c)
ws.merge_cells(start_row=1, end_row=1, start_column=17, end_column=18)
ws.merge_cells(start_row=1, end_row=1, start_column=19, end_column=21)
ws.merge_cells(start_row=1, end_row=1, start_column=22, end_column=33)
for cell in list(ws[1]) + list(ws[2]):
    cell.font = Font(bold=True)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
for k, r in enumerate(rows, start=1):
    bmi = r["bb"] / (r["tb"] / 100) ** 2 if r["bb"] and r["tb"] else None
    imt = "-" if bmi is None else "BB Kurang" if bmi < 18.5 else "BB Normal" if bmi < 25 else "BB Lebih" if bmi < 30 else "Obesitas"
    lila = f"{'KEK' if r['lila'] < 23.5 else 'Normal'} ({int(r['lila'])})" if r["lila_given"] else "KEK ()"
    month_cells = [None] * 12
    for v in r["visits"]:
        if v.year == 2026:
            month_cells[v.month - 1] = v.strftime("%Y-%m-%d")
    ws.append([k, r["nama"], "BANTEN", "KOTA CONTOH", "KECAMATAN CONTOH", "CONTOH", r["desa"], "JKN", r["age"],
               r["grav"], "2 Tahun 0 Bulan" if r["grav"] > 1 else "0 Tahun 0 Bulan", r["lmp"].strftime("%Y-%m-%d"),
               r["bb"], r["tb"], lila, imt, "TT 2", None, r["hb"], "Negatif", "Normal < 200"] + month_cells)
note = wb.create_sheet("Keterangan")
note.append(["DATA SINTETIS untuk demo aplikasi. Semua nilai dibuat acak. Bukan data pasien sungguhan."])
note.append(["SYNTHETIC data for the app demo. Every value is random. No row is a real patient."])
wb.save(OUTDIR / "contoh_register_SINTETIS.xlsx")

# recommended format: numbers, not categories, and the Hb test date
t = []
for i in range(1, 41):
    lmp = pd.Timestamp("2026-03-01") + pd.Timedelta(days=int(rng.integers(0, 220)))
    visit = min(lmp + pd.Timedelta(days=int(rng.integers(50, 260))), pd.Timestamp("2026-12-10"))
    h, w = round(float(rng.normal(152, 5.5)), 1), round(float(rng.normal(56, 9)), 1)
    sbp = int(rng.normal(112, 12))
    t.append(dict(patient_code=f"S-{i:03d}", puskesmas="CONTOH", village=VILLAGES[rng.integers(0, 4)],
                  district="KOTA CONTOH", province="BANTEN", region=None, urban=1, age=int(rng.integers(18, 42)),
                  gravida=int(rng.choice([1, 1, 2, 2, 3])), lmp_date=lmp.date(), visit_date=visit.date(),
                  weight=w, height=h, muac=round(float(rng.normal(26, 3)), 1), sbp=sbp, dbp=int(sbp * 0.64),
                  pulse=int(rng.normal(87, 10)), iron=int(rng.random() > 0.3), iron_n=int(rng.integers(0, 90)),
                  n_visits=int(rng.integers(1, 7)), education=int(rng.integers(1, 5)), n_symptoms=int(rng.integers(0, 6)),
                  self_health=int(rng.choice([1, 2, 2, 2, 3])), days_bed=int(rng.choice([0, 0, 0, 1, 3])),
                  prior_hb=None, hb_value=round(float(rng.normal(11.2, 1.3)), 1), hb_test_date=visit.date()))
t[4]["height"] = 15.2          # typing errors the report should catch
t[9]["weight"] = 6.5
t[12]["hb_value"] = None       # Hb not done yet
t[12]["hb_test_date"] = None
t += [dict(t[k]) for k in (2, 7, 20)]   # exact copies
pd.DataFrame(t).to_csv(OUTDIR / "contoh_template_SINTETIS.csv", index=False)
print("wrote", OUTDIR / "contoh_register_SINTETIS.xlsx", len(rows), "rows;", OUTDIR / "contoh_template_SINTETIS.csv", len(t), "rows")

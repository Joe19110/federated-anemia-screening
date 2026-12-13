"""Puskesmas data tools for the demo app.

Reads a register (the e-Kohort Excel layout with two header rows, or the CSV template), removes names and
ID numbers, removes duplicate rows, stores records in a local SQLite database, scores one woman with the
screening model, and builds the report the engineers need before federated training.

Nothing here sends data anywhere. The database file stays in app/local_data on this computer.
"""
import datetime as dt
import hashlib
import io
import json
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).parent
DB_PATH = Path(os.environ.get("PUSKESMAS_DB", APP / "local_data" / "puskesmas.db"))
MODEL_PATH = APP / "data" / "screening_model.json"
DEMO_REGISTER = APP / "demo" / "contoh_register_SINTETIS.xlsx"


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


# columns that identify a person: dropped as soon as a file is read, never shown or stored
IDENTIFYING = {"nama", "namaibu", "namapasien", "nik", "noktp", "nokk", "alamat", "alamatlengkap", "nohp", "notelp",
               "telepon", "nohandphone", "namasuami", "suami", "nobpjs", "nojkn", "norm", "norekammedis"}

# register (Indonesian) and template (English) column names -> standard field
COLMAP = {
    "prov": "province", "provinsi": "province", "kabkota": "district", "kabupatenkota": "district",
    "kec": "subdistrict", "kecamatan": "subdistrict", "pukesmas": "puskesmas", "puskesmas": "puskesmas",
    "desakel": "village", "desa": "village", "kelurahan": "village", "usiaibu": "age", "umur": "age",
    "usia": "age", "kehamilanke": "gravida", "gravida": "gravida", "hpht": "lmp_date", "bb": "weight",
    "beratbadan": "weight", "tb": "height", "tinggibadan": "height", "lila": "muac_raw", "imt": "bmi_category",
    "hb": "hb_raw", "kadarhb": "hb_raw", "tanggalperiksahb": "hb_test_date", "tglperiksahb": "hb_test_date",
    "tekanandarah": "bp_raw", "td": "bp_raw", "sistole": "sbp", "diastole": "dbp", "nadi": "pulse",
    "ttd": "iron_n", "tabletfe": "iron_n", "jumlahttd": "iron_n",
}
FIELDS = [  # standard schema: field, description (also the CSV template header)
    ("patient_code", "Patient code from the register (not a name or NIK)"),
    ("puskesmas", "Puskesmas"), ("village", "Village (desa/kelurahan)"), ("district", "Kab/Kota"),
    ("province", "Province"), ("region", "Java, Sumatra, Bali-NusaTenggara or Kalimantan-Sulawesi-East"),
    ("urban", "1 = city (kota), 0 = regency (kabupaten)"),
    ("age", "Age, years"), ("gravida", "Pregnancy number (kehamilan ke-)"),
    ("lmp_date", "First day of last period (HPHT), YYYY-MM-DD"), ("visit_date", "Date of the visit, YYYY-MM-DD"),
    ("weight", "Weight (BB), kg"), ("height", "Height (TB), cm"), ("muac", "Upper-arm circumference (LILA), cm"),
    ("sbp", "Systolic blood pressure, mmHg"), ("dbp", "Diastolic blood pressure, mmHg"), ("pulse", "Pulse, per min"),
    ("iron", "Has received iron tablets this pregnancy, 1/0"), ("iron_n", "Number of iron tablets received"),
    ("n_visits", "Antenatal visits so far"),
    ("education", "0 none, 1 primary, 2 junior high, 3 senior high, 4 diploma or university"),
    ("n_symptoms", "Number of symptoms in the last 4 weeks"), ("self_health", "Self-rated health, 1 very healthy to 4 unhealthy"),
    ("days_bed", "Days in bed in the last 4 weeks"), ("prior_hb", "Earlier Hb result, g/dL"),
    ("hb_value", "Hb result, g/dL"), ("hb_test_date", "Date of the Hb test, YYYY-MM-DD"),
]
FIELD_NAMES = [f for f, _ in FIELDS]
NORM_FIELDS = {norm(f): f for f in FIELD_NAMES}
NUMERIC = ["urban", "age", "gravida", "weight", "height", "muac", "sbp", "dbp", "pulse", "iron", "iron_n", "n_visits",
           "education", "n_symptoms", "self_health", "days_bed", "prior_hb", "hb_value"]
DATES = ["lmp_date", "visit_date", "hb_test_date"]
RANGES = {"age": (12, 55), "gravida": (1, 20), "height": (120, 190), "weight": (30, 150), "bmi": (12, 60),
          "muac": (15, 45), "sbp": (70, 200), "dbp": (40, 130), "pulse": (40, 160), "iron_n": (0, 400),
          "n_visits": (0, 30), "education": (0, 4), "n_symptoms": (0, 20), "self_health": (1, 4), "days_bed": (0, 31),
          "prior_hb": (4, 20), "hb_value": (4, 20), "ga_weeks": (0, 45)}
EDUCATION = {0: "None", 1: "Primary (SD)", 2: "Junior high (SMP)", 3: "Senior high (SMA)", 4: "Diploma or university"}
SELF_HEALTH = {1: "Very healthy", 2: "Somewhat healthy", 3: "Somewhat unhealthy", 4: "Unhealthy"}
REGIONS = ["Java", "Sumatra", "Bali-NusaTenggara", "Kalimantan-Sulawesi-East"]
PROVINCES = ["ACEH", "SUMATERA UTARA", "SUMATERA BARAT", "RIAU", "KEPULAUAN RIAU", "JAMBI", "SUMATERA SELATAN",
             "KEPULAUAN BANGKA BELITUNG", "BENGKULU", "LAMPUNG", "DKI JAKARTA", "BANTEN", "JAWA BARAT", "JAWA TENGAH",
             "DI YOGYAKARTA", "JAWA TIMUR", "BALI", "NUSA TENGGARA BARAT", "NUSA TENGGARA TIMUR", "KALIMANTAN BARAT",
             "KALIMANTAN TENGAH", "KALIMANTAN SELATAN", "KALIMANTAN TIMUR", "KALIMANTAN UTARA", "SULAWESI UTARA",
             "GORONTALO", "SULAWESI TENGAH", "SULAWESI BARAT", "SULAWESI SELATAN", "SULAWESI TENGGARA", "MALUKU",
             "MALUKU UTARA", "PAPUA", "PAPUA BARAT", "PAPUA BARAT DAYA", "PAPUA TENGAH", "PAPUA PEGUNUNGAN",
             "PAPUA SELATAN"]
PROVINCE_REGION = {
    "Java": ["DKI JAKARTA", "JAKARTA", "JAWA BARAT", "JAWA TENGAH", "DI YOGYAKARTA", "YOGYAKARTA", "JAWA TIMUR", "BANTEN"],
    "Sumatra": ["ACEH", "SUMATERA UTARA", "SUMATERA BARAT", "RIAU", "JAMBI", "SUMATERA SELATAN", "BENGKULU", "LAMPUNG",
                "KEPULAUAN BANGKA BELITUNG", "BANGKA BELITUNG", "KEPULAUAN RIAU"],
    "Bali-NusaTenggara": ["BALI", "NUSA TENGGARA BARAT", "NUSA TENGGARA TIMUR"],
}
# provinces the main IFLS did not sample; the model transferred worse there (AUROC 0.61 in IFLS East)
EASTERN = ["NUSA TENGGARA TIMUR", "KALIMANTAN TIMUR", "SULAWESI TENGGARA", "MALUKU", "MALUKU UTARA", "PAPUA",
           "PAPUA BARAT", "PAPUA BARAT DAYA", "PAPUA TENGAH", "PAPUA PEGUNUNGAN", "PAPUA SELATAN", "KALIMANTAN UTARA",
           "GORONTALO", "SULAWESI BARAT", "SULAWESI TENGAH", "SULAWESI UTARA"]
# inputs of the screening model, as raw fields (25 model columns are built from these 19)
MODEL_INPUTS = [("Gestational age and trimester", "ga_weeks"), ("Age", "age"), ("Pregnancy number", "gravida"),
                ("Height", "height"), ("City or regency", "urban"), ("Weight", "weight"), ("BMI", "bmi"),
                ("Systolic BP", "sbp"), ("Diastolic BP", "dbp"), ("Pulse", "pulse"), ("Iron tablets (yes/no)", "iron"),
                ("Iron tablets (count)", "iron_n"), ("Antenatal visits", "n_visits"), ("Education", "education"),
                ("Symptoms, last 4 weeks", "n_symptoms"), ("Self-rated health", "self_health"),
                ("Days in bed, last 4 weeks", "days_bed"), ("Region", "region"), ("Earlier Hb", "prior_hb")]
HB_CATEGORIES = {"not_anemic": "Not anemic (category only)", "mild": "Mild anemia (category only)",
                 "moderate": "Moderate anemia (category only)", "severe": "Severe anemia (category only)",
                 "anemic": "Anemic, grade not given", "numeric": "Numeric Hb value", "not_tested": "Not tested",
                 "missing": "Empty", "unreadable": "Unreadable entry"}


# ---------------------------------------------------------------- reading files

def _flatten(cols):
    out = []
    for c in cols:
        if not isinstance(c, tuple):
            out.append(str(c).strip())
            continue
        a, b = (str(x).strip() for x in c)
        if b.startswith("Unnamed") or b.lower() == "nan" or b == "":
            out.append(a)
        elif re.fullmatch(r"(19|20)\d\d", a):
            out.append(f"visit_{a}_{b}")  # monthly visit columns sit under a year header
        else:
            out.append(b)
    return out


def _known(cols):
    return sum(1 for c in cols if norm(c) in COLMAP or norm(c) in NORM_FIELDS or norm(c) in IDENTIFYING)


def read_upload(data, filename):
    """Return {sheet name: raw DataFrame}. Handles one or two header rows."""
    name = filename.lower()
    sheets = {}
    if name.endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", dtype=object)
        sheets["csv"] = df
    else:
        xl = pd.ExcelFile(io.BytesIO(data))
        for sh in xl.sheet_names:
            one = pd.read_excel(xl, sheet_name=sh, dtype=object)
            if one.shape[0] == 0 or one.shape[1] == 0:
                continue
            best = one
            try:
                two = pd.read_excel(xl, sheet_name=sh, header=[0, 1], dtype=object)
                two.columns = _flatten(two.columns)
                if _known(two.columns) > _known(one.columns):
                    best = two
            except Exception:  # noqa: BLE001  (a sheet with one header row can fail here)
                pass
            best.columns = _flatten(best.columns)
            if _known(best.columns) >= 2:  # skip notes and other sheets that are not a register
                sheets[sh] = best
    return sheets


def looks_like_copy(sheet):
    return bool(re.search(r"imputa|edit|final|copy|salin", sheet.lower()))


# ---------------------------------------------------------------- cleaning

def _num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def _date(s):
    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return pd.NaT
        if isinstance(v, (dt.date, dt.datetime, pd.Timestamp)):
            return pd.Timestamp(v)
        t = str(v).strip()
        if not re.search(r"\d", t) or t.startswith("#"):
            return pd.NaT
        iso = re.match(r"\d{4}-\d{2}-\d{2}", t)
        return pd.to_datetime(t if not iso else iso.group(0), errors="coerce", dayfirst=not iso)
    out = s.map(one)
    out = pd.to_datetime(out, errors="coerce")
    return out.where((out.dt.year >= 1990) & (out.dt.year <= 2100))


def parse_hb(v):
    """Register Hb cell -> (numeric value or nan, category)."""
    t = str(v).strip().lower()
    if t in ("", "nan", "none", "-", "nat"):
        return np.nan, "missing"
    m = re.fullmatch(r"(\d{1,2}(?:[.,]\d+)?)\s*(g/dl|gr/dl|g%)?", t)
    if m:
        return float(m.group(1).replace(",", ".")), "numeric"
    if "tidak diperiksa" in t or "tidak periksa" in t or "belum" in t:
        return np.nan, "not_tested"
    if "tidak anemia" in t or t.startswith("normal"):
        return np.nan, "not_anemic"
    if "ringan" in t:
        return np.nan, "mild"
    if "sedang" in t:
        return np.nan, "moderate"
    if "berat" in t:
        return np.nan, "severe"
    if t.startswith("anemia"):
        return np.nan, "anemic"
    return np.nan, "unreadable"


def region_of(province):
    if province is None or (not isinstance(province, str) and pd.isna(province)) or not str(province).strip():
        return None
    p = str(province).upper().strip()
    for r, provs in PROVINCE_REGION.items():
        if p in provs:
            return r
    return "Kalimantan-Sulawesi-East" if p and p != "NAN" else None


def standardize(raw, source, sheet):
    """Map one raw sheet to the standard schema.

    Returns (std DataFrame with a record_key per row, dict of what was done)."""
    d = raw.copy()
    d = d.loc[:, [c for c in d.columns if not str(c).startswith("Unnamed")]]
    info = dict(source=source, sheet=sheet, rows_read=0, dropped_columns=[], blank_rows=0)
    if "No" in d.columns:  # the register numbers each row; rows without a number are footers or blanks
        keep = pd.to_numeric(d["No"], errors="coerce").notna()
        info["blank_rows"] = int((~keep).sum())
        d = d[keep]
    d = d.dropna(how="all")
    info["rows_read"] = len(d)
    ident = [c for c in d.columns if norm(c) in IDENTIFYING]
    info["dropped_columns"] = ident
    d = d.drop(columns=ident)
    content = [c for c in d.columns if norm(c) not in ("no", "nomor")]
    # one key per row from every remaining cell, so identical rows get the same key (the paper's audit rule)
    key_text = ["\x1f".join("" if pd.isna(v) else str(v) for v in row) for row in d[content].itertuples(index=False)]
    keys = pd.Series([hashlib.sha256(t.encode()).hexdigest()[:24] for t in key_text], index=d.index)

    out = pd.DataFrame(index=d.index)
    by = {}
    for c in d.columns:
        k = norm(c)
        f = COLMAP.get(k) or NORM_FIELDS.get(k)
        if f and f not in by:
            by[f] = c
    for f in FIELD_NAMES + ["muac_raw", "hb_raw", "bp_raw", "bmi_category"]:
        out[f] = d[by[f]] if f in by else np.nan
    for f in ["patient_code", "puskesmas", "village", "district", "province", "region"]:
        out[f] = out[f].map(lambda v: None if pd.isna(v) else str(v).strip())
    for f in NUMERIC:
        out[f] = _num(out[f])
    for f in DATES:
        out[f] = _date(out[f])
    # LILA is stored as text such as "Normal (26)" or "KEK ()"
    muac_txt = out["muac_raw"].astype(str).str.extract(r"(\d+(?:[.,]\d+)?)")[0].str.replace(",", ".")
    out["muac"] = out["muac"].fillna(pd.to_numeric(muac_txt, errors="coerce"))
    # blood pressure written as 110/70
    bp = out["bp_raw"].astype(str).str.extract(r"(\d{2,3})\s*/\s*(\d{2,3})")
    out["sbp"] = out["sbp"].fillna(pd.to_numeric(bp[0], errors="coerce"))
    out["dbp"] = out["dbp"].fillna(pd.to_numeric(bp[1], errors="coerce"))
    hb = out["hb_raw"].map(parse_hb)
    out["hb_category"] = [c for _, c in hb]
    out["hb_value"] = out["hb_value"].fillna(pd.Series([v for v, _ in hb], index=out.index))
    out.loc[out.hb_value.notna(), "hb_category"] = "numeric"
    # visit dates in the monthly columns
    vcols = [c for c in d.columns if str(c).startswith("visit_")]
    if vcols:
        vd = d[vcols].apply(_date)
        out["n_visits"] = out["n_visits"].fillna(vd.notna().sum(axis=1).astype(float))
        out["visit_date"] = out["visit_date"].fillna(vd.max(axis=1))
    if out["region"].isna().all():
        out["region"] = out["province"].map(region_of)
    if out["urban"].isna().all() and out["district"].notna().any():
        dist = out["district"].astype(str).str.upper()
        out["urban"] = np.where(dist.str.startswith("KOTA"), 1.0, np.where(dist.str.startswith("KAB"), 0.0, np.nan))
    out["bmi"] = out.weight / (out.height / 100) ** 2
    out = add_gestation(out)
    out["row_no"] = pd.to_numeric(d["No"], errors="coerce").values if "No" in d.columns else np.arange(1, len(d) + 1)
    out["record_key"] = keys.values
    out["source"] = source
    out["sheet"] = sheet
    out["entry_type"] = "upload"
    info["visit_columns"] = len(vcols)
    return out.drop(columns=["muac_raw", "bp_raw"]), info


def add_gestation(out):
    """Weeks pregnant on the Hb test date (or the visit date when there is no test)."""
    ref = out["hb_test_date"].fillna(out["visit_date"])
    wk = (ref - out["lmp_date"]).dt.days / 7
    out["ga_weeks"] = wk.where(wk.between(0, 45))
    out["trimester"] = np.select([out.ga_weeks <= 13, out.ga_weeks < 28, out.ga_weeks >= 28], [1, 2, 3], np.nan)
    out.loc[out.ga_weeks.isna(), "trimester"] = np.nan
    return out


def find_duplicates(std, rule):
    """Mark duplicate rows. rule 'exact': every cell the same (except the row number).
    rule 'same_woman': also the same village, age, pregnancy number and HPHT; keeps the most complete row.
    Returns (exact mask, same-woman mask, index of the row each duplicate repeats)."""
    first = std.reset_index().groupby("record_key")["index"].transform("first")
    orig = pd.Series(first.values, index=std.index)
    dup_exact = std.record_key.duplicated(keep="first")
    dup_woman = pd.Series(False, index=std.index)
    if rule == "same_woman":
        k = ["puskesmas", "village", "age", "gravida", "lmp_date"]
        ok = std[["age", "lmp_date"]].notna().all(axis=1)
        filled = std[FIELD_NAMES].notna().sum(axis=1)
        order = std.assign(_f=filled)[~dup_exact & ok].sort_values("_f", ascending=False, kind="stable")
        lead = order.index.to_series().groupby([order[c].fillna("") if c in ("puskesmas", "village") else order[c]
                                               for c in k], dropna=False).transform("first")
        later = lead != order.index.to_series()
        dup_woman.loc[later[later].index] = True
        orig.loc[later[later].index] = lead[later]
    return dup_exact, dup_woman, orig


# ---------------------------------------------------------------- model

PRIORITY_TEXT = {"High": "High: predicted anemic, test her first",
                 "Medium": "Medium: possible anemia, test her soon",
                 "Low": "Low: routine Hb test"}


def load_model():
    """The base model trained on IFLS (version 0)."""
    if not MODEL_PATH.exists():
        return None
    m = json.load(open(MODEL_PATH))
    m.setdefault("version", 0)
    return m


def model_matrix(df):
    """Standard records -> the 25 model inputs as a float array (nan where unknown)."""
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)  # noqa: E731
    tri = num("trimester")
    ga_m = num("ga_weeks") / 4.345
    reg = df["region"].fillna("Java") if "region" in df else pd.Series("Java", index=df.index)
    nv = num("n_visits")
    prior = num("prior_hb")
    cols = dict(tri2=np.where(tri.notna(), (tri == 2).astype(float), np.nan),
                tri3=np.where(tri.notna(), (tri == 3).astype(float), np.nan),
                ga=ga_m, ga2=(ga_m - 5) ** 2, any_anc=np.where(nv.notna(), (nv > 0).astype(float), np.nan),
                prior_hb=prior, prior_hb_missing=prior.isna().astype(float),
                **{f"reg_{r}": (reg == r).astype(float) for r in REGIONS[1:]})
    for f in ["age", "gravida", "height", "urban", "weight", "bmi", "sbp", "dbp", "pulse", "iron", "iron_n",
              "education", "n_symptoms", "self_health", "days_bed"]:
        cols[f] = num(f)
    for f, (lo, hi) in RANGES.items():  # a typing error (height 15.2) counts as missing, not as a real value
        if f in cols:
            v = pd.Series(np.asarray(cols[f], dtype=float), index=df.index)
            cols[f] = v.where(v.between(lo, hi) | v.isna())
    if "prior_hb" in cols:
        cols["prior_hb_missing"] = pd.Series(np.asarray(cols["prior_hb"], dtype=float), index=df.index).isna().astype(float)
    from_model = load_model()["features"] if MODEL_PATH.exists() else list(cols)
    return np.column_stack([np.asarray(cols[f], dtype=float) for f in from_model])


def standardized(X, model):
    Xi = np.where(np.isnan(X), np.array(model["medians"]), X)
    return (Xi - np.array(model["means"])) / np.array(model["sds"])


def score_df(df, model):
    """Predicted Hb, risk and priority for every row. Missing inputs get the IFLS median, as in training.
    Priority: High when the predicted Hb is below her trimester cutoff (in IFLS this caught 41% of anemic
    women with 84% specificity); Medium down to the threshold that caught 80% of anemic women; Low below."""
    X = model_matrix(df)
    n_missing = np.isnan(X[:, :-1]).sum(axis=1)
    pred = model["intercept"] + standardized(X, model) @ np.array(model["coef"])
    tri = pd.to_numeric(df["trimester"], errors="coerce").to_numpy() if "trimester" in df else np.full(len(df), np.nan)
    cutoff = np.where(tri == 2, model["cutoffs"]["2"], model["cutoffs"]["1"])
    risk = cutoff - pred
    t80 = model["operating_points"]["0.8"]["threshold"]
    prio = np.select([risk >= 0, risk >= t80], ["High", "Medium"], "Low")
    return pd.DataFrame(dict(pred_hb=pred, cutoff=cutoff, risk=risk, priority=prio, flagged=(risk >= t80).astype(float),
                             n_missing_inputs=n_missing), index=df.index)


def score(rec, model):
    """One woman (dict) -> dict with pred_hb, cutoff, risk, priority, flagged, n_missing_inputs, trimester_known."""
    r = score_df(pd.DataFrame([rec]), model).iloc[0].to_dict()
    tri = rec.get("trimester")
    r["trimester_known"] = tri is not None and not pd.isna(tri)
    r["flagged"] = bool(r["flagged"])
    return r


def client_id(province, city, puskesmas):
    return f"{puskesmas.strip().upper()} ({city.strip().upper()}, {province.strip().upper()})"


def scoped_keys(std, client):
    """Record keys that include the Puskesmas, so two Puskesmas never share a key."""
    return std.record_key.map(lambda k: hashlib.sha256(f"{client}\x1f{k}".encode()).hexdigest()[:24])


def woman_label(df):
    """How the Puskesmas finds her: patient code, else register sheet and row number."""
    out = []
    for code, sheet, rn in zip(df.get("patient_code", pd.Series(None, index=df.index)),
                               df.get("sheet", pd.Series(None, index=df.index)),
                               pd.to_numeric(df.get("row_no", pd.Series(np.nan, index=df.index)), errors="coerce")):
        if code is not None and not (isinstance(code, float) and np.isnan(code)) and str(code).strip():
            out.append(str(code).strip())
        else:
            sh = "" if sheet is None or (isinstance(sheet, float) and np.isnan(sheet)) or sheet == "csv" else f" {sheet}"
            out.append(f"Register{sh} No. {int(rn)}" if not pd.isna(rn) else "(no number)")
    return pd.Series(out, index=df.index, dtype=object)


# ---------------------------------------------------------------- database

COLUMNS = (["record_key", "entry_type", "source", "sheet", "entered_at", "client", "row_no"] + FIELD_NAMES +
           ["bmi", "ga_weeks", "trimester", "hb_raw", "hb_category", "bmi_category", "pred_hb", "risk", "flagged",
            "priority", "model_version", "anemic_actual", "label_source", "result_entered_at"])
TEXT = {"record_key", "entry_type", "source", "sheet", "entered_at", "client", "patient_code", "puskesmas", "village",
        "district", "province", "region", "lmp_date", "visit_date", "hb_test_date", "hb_raw", "hb_category",
        "bmi_category", "priority", "label_source", "result_entered_at"}


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, check_same_thread=False)
    cols = ", ".join(f'"{c}" {"TEXT" if c in TEXT else "REAL"}' for c in COLUMNS[1:])
    con.execute(f"CREATE TABLE IF NOT EXISTS records (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                f"record_key TEXT UNIQUE, {cols})")
    have = {r[1] for r in con.execute("PRAGMA table_info(records)")}
    for c in COLUMNS:  # a database from an older version of the app gets the new columns
        if c not in have:
            con.execute(f'ALTER TABLE records ADD COLUMN "{c}" {"TEXT" if c in TEXT else "REAL"}')
    con.execute("CREATE TABLE IF NOT EXISTS imports (id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, source TEXT, "
                "sheet TEXT, rows_read INTEGER, names_removed TEXT, exact_duplicates INTEGER, "
                "same_woman_duplicates INTEGER, already_in_db INTEGER, saved INTEGER)")
    have = {r[1] for r in con.execute("PRAGMA table_info(imports)")}
    if "client" not in have:
        con.execute("ALTER TABLE imports ADD COLUMN client TEXT")
    con.execute("CREATE TABLE IF NOT EXISTS models (version INTEGER PRIMARY KEY, created_at TEXT, n_train INTEGER, "
                "n_clients INTEGER, note TEXT, model_json TEXT)")
    con.commit()
    return con


def current_model(con):
    """The newest published model, or the IFLS base model."""
    row = con.execute("SELECT model_json FROM models ORDER BY version DESC LIMIT 1").fetchone()
    return json.loads(row[0]) if row else load_model()


def model_history(con):
    base = load_model()
    rows = [dict(version=0, created_at="", n_train=base["n_train"] if base else None, n_clients=12,
                 note="Base model trained on IFLS3-5 (paper)")]
    for v, at, n, k, note in con.execute("SELECT version, created_at, n_train, n_clients, note FROM models ORDER BY version"):
        rows.append(dict(version=v, created_at=at, n_train=n, n_clients=k, note=note))
    return pd.DataFrame(rows)


def save_model_version(con, model, note):
    v = (con.execute("SELECT MAX(version) FROM models").fetchone()[0] or 0) + 1
    model = dict(model, version=v)
    con.execute("INSERT INTO models VALUES (?,?,?,?,?,?)", (v, dt.datetime.now().isoformat(timespec="seconds"),
                int(model.get("n_train_update", 0)), int(model.get("n_clients_update", 0)), note, json.dumps(model)))
    con.commit()
    return v


def existing_keys(con, keys):
    keys = list(keys)
    found = set()
    for i in range(0, len(keys), 500):
        chunk = keys[i:i + 500]
        q = f"SELECT record_key FROM records WHERE record_key IN ({','.join('?' * len(chunk))})"
        found |= {r[0] for r in con.execute(q, chunk)}
    return found


def _sql_value(c, v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or (not isinstance(v, str) and pd.isna(v)):
        return None
    if isinstance(v, (pd.Timestamp, dt.datetime, dt.date)):
        return pd.Timestamp(v).strftime("%Y-%m-%d")
    if c in TEXT:
        return str(v)
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    return float(v)


def with_labels(df):
    """Known outcome per woman: from a numeric Hb (WHO trimester cutoff) or the register's Hb category."""
    out = df.copy()
    cut = np.where(pd.to_numeric(out.trimester, errors="coerce") == 2, 10.5, 11.0)
    hbv = pd.to_numeric(out.hb_value, errors="coerce")
    from_value = np.where(hbv.notna(), (hbv < cut).astype(float), np.nan)
    cat = out.hb_category.map({"not_anemic": 0.0, "mild": 1.0, "moderate": 1.0, "severe": 1.0, "anemic": 1.0})
    lab = pd.Series(from_value, index=out.index).fillna(cat)
    src = np.where(hbv.notna(), "Hb value", np.where(cat.notna(), "register category", None))
    keep = out.get("label_source")
    if keep is not None:  # results entered by the Puskesmas stay marked as such
        src = np.where(keep.notna() & (keep == "entered by Puskesmas"), keep, src)
        manual = pd.to_numeric(out.get("anemic_actual"), errors="coerce")
        lab = lab.fillna(manual)
    out["anemic_actual"] = lab
    out["label_source"] = src
    return out


def insert(con, df):
    """Insert rows; rows whose record_key is already stored are skipped. Returns the number saved."""
    now = dt.datetime.now().isoformat(timespec="seconds")
    before = con.total_changes
    rows = []
    for rec in df.to_dict("records"):
        rec["entered_at"] = rec.get("entered_at") or now
        rows.append([_sql_value(c, rec.get(c)) for c in COLUMNS])
    q = f"INSERT OR IGNORE INTO records ({', '.join(chr(34) + c + chr(34) for c in COLUMNS)}) VALUES ({','.join('?' * len(COLUMNS))})"
    con.executemany(q, rows)
    con.commit()
    return con.total_changes - before


def save_result(con, rec_id, hb_value=None, test_date=None, anemic=None):
    """The Puskesmas reports the real result for one woman: an Hb value (g/dL) with its date, or only
    anemic yes/no from a test that gives no number."""
    row = pd.read_sql("SELECT * FROM records WHERE id = ?", con, params=(int(rec_id),))
    if row.empty:
        return False
    r = row.iloc[0].to_dict()
    for c in DATES:
        r[c] = pd.to_datetime(r[c], errors="coerce")
    if hb_value is not None:
        r["hb_value"], r["hb_test_date"] = float(hb_value), pd.Timestamp(test_date or dt.date.today())
        r["hb_category"] = "numeric"
        g = add_gestation(pd.DataFrame([r])).iloc[0]   # trimester on the test date decides the cutoff
        r["ga_weeks"], r["trimester"] = g.ga_weeks, g.trimester
        cut = 10.5 if r["trimester"] == 2 else 11.0
        r["anemic_actual"] = float(r["hb_value"] < cut)
    else:
        r["anemic_actual"] = float(bool(anemic))
        r["hb_category"] = "anemic" if anemic else "not_anemic"
    con.execute('UPDATE records SET hb_value=?, hb_test_date=?, hb_category=?, ga_weeks=?, trimester=?, '
                'anemic_actual=?, label_source=?, result_entered_at=? WHERE id=?',
                (_sql_value("hb_value", r.get("hb_value")), _sql_value("hb_test_date", r.get("hb_test_date")),
                 r["hb_category"], _sql_value("ga_weeks", r.get("ga_weeks")), _sql_value("trimester", r.get("trimester")),
                 r["anemic_actual"], "entered by Puskesmas", dt.datetime.now().isoformat(timespec="seconds"), int(rec_id)))
    con.commit()
    return True


def rescore(con, model, client=None):
    """Score every stored woman again with the given model version."""
    df, _ = read_all(con)
    if client is not None:
        df = df[df.client == client]
    if df.empty:
        return 0
    sc = score_df(df, model)
    con.executemany("UPDATE records SET pred_hb=?, risk=?, flagged=?, priority=?, model_version=? WHERE id=?",
                    [(float(a), float(b), float(c), str(d), float(model.get("version", 0)), int(i))
                     for a, b, c, d, i in zip(sc.pred_hb, sc.risk, sc.flagged, sc.priority, df.id)])
    con.commit()
    return len(df)


def log_import(con, info, exact, woman, already, saved, client=None):
    con.execute("INSERT INTO imports (at, source, sheet, rows_read, names_removed, exact_duplicates, "
                "same_woman_duplicates, already_in_db, saved, client) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (dt.datetime.now().isoformat(timespec="seconds"), info["source"], info["sheet"], info["rows_read"],
                 ", ".join(info["dropped_columns"]), int(exact), int(woman), int(already), int(saved), client))
    con.commit()


def read_all(con, client=None):
    if client is None:
        df = pd.read_sql("SELECT * FROM records ORDER BY id", con)
        imp = pd.read_sql("SELECT * FROM imports ORDER BY id", con)
    else:
        df = pd.read_sql("SELECT * FROM records WHERE client = ? ORDER BY id", con, params=(client,))
        imp = pd.read_sql("SELECT * FROM imports WHERE client = ? ORDER BY id", con, params=(client,))
    for c in DATES:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df, imp


def manual_key(rec):
    parts = [str(rec.get(f)) for f in ["client"] + FIELD_NAMES]
    return "m" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:23]


def template_csv():
    return pd.DataFrame(columns=FIELD_NAMES).to_csv(index=False).encode()


def template_guide():
    return pd.DataFrame(FIELDS, columns=["column", "what to enter"])


# ---------------------------------------------------------------- engineers: check and retrain

def training_rows(df):
    """Women with a measured Hb (g/dL) and a known trimester on the test date."""
    hbv = pd.to_numeric(df.hb_value, errors="coerce")
    return df[hbv.between(*RANGES["hb_value"]) & pd.to_numeric(df.trimester, errors="coerce").notna()]


def check_model(df, model):
    """How the model did on women whose real result is known. Returns overall and per-Puskesmas tables."""
    from sklearn.metrics import roc_auc_score
    d = with_labels(df)
    d = d[d.anemic_actual.notna()].copy()
    if d.empty:
        return None, None
    sc = score_df(d, model)
    d = d.join(sc[["risk", "priority", "pred_hb"]], rsuffix="_now")

    def summ(g):
        y = g.anemic_actual.astype(int)
        hi, me = g.priority_now == "High", g.priority_now.isin(["High", "Medium"])
        auc = roc_auc_score(y, g.risk_now) if y.nunique() == 2 else np.nan
        sens = lambda f: f[y == 1].mean() if (y == 1).any() else np.nan  # noqa: E731
        spec = lambda f: (~f)[y == 0].mean() if (y == 0).any() else np.nan  # noqa: E731
        hbv = pd.to_numeric(g.hb_value, errors="coerce")
        return pd.Series({"women with a result": len(g), "anemic": int(y.sum()), "AUROC": auc,
                          "High: share of anemic caught": sens(hi), "High: share of non-anemic cleared": spec(hi),
                          "High: share actually anemic": y[hi].mean() if hi.any() else np.nan,
                          "High+Medium: share of anemic caught": sens(me),
                          "mean predicted minus measured Hb": (g.pred_hb_now - hbv).mean() if hbv.notna().any() else np.nan})
    overall = summ(d)
    per = pd.DataFrame({c: summ(g) for c, g in d.groupby(d.client.fillna("(no Puskesmas)"))}).T
    return overall, per


def federated_update(df, model, rounds=30, local_steps=5, prior=1.0):
    """FedAvg across Puskesmas, starting from the current model. Each Puskesmas takes gradient steps on its
    own women (ridge loss pulled toward the current model with strength `prior`); only the weights are
    averaged, weighted by the number of women. Feature scaling stays that of the base model."""
    tr = training_rows(df)
    w0 = np.r_[model["intercept"], model["coef"]]
    w = w0.copy()
    clients = []
    for c, g in tr.groupby(tr.client.fillna("(no Puskesmas)")):
        Z = np.hstack([np.ones((len(g), 1)), standardized(model_matrix(g), model)])
        clients.append((c, Z, pd.to_numeric(g.hb_value).to_numpy(float)))
    if not clients:
        return None
    n = np.array([len(y) for _, _, y in clients], float)
    # each Puskesmas picks a step size its own data can take safely (1 / largest curvature)
    steps = [1.0 / (np.linalg.eigvalsh(Z.T @ Z / len(y)).max() + prior) for _, Z, y in clients]
    for _ in range(rounds):
        locals_ = []
        for (_, Z, y), lr_c in zip(clients, steps):
            wl = w.copy()
            for _ in range(local_steps):
                g = Z.T @ (Z @ wl - y) / len(y) + prior * (wl - w0)
                wl -= lr_c * g
            locals_.append(wl)
        w = np.average(np.array(locals_), axis=0, weights=n)
    new = dict(model, intercept=float(w[0]), coef=w[1:].tolist(), n_train_update=int(n.sum()),
               n_clients_update=len(clients), clients_update=[c for c, _, _ in clients],
               name=f"{model.get('name', 'model')}; updated with {int(n.sum())} confirmed results from "
                    f"{len(clients)} Puskesmas")
    return new


def compare_update(df, model, k=5, **kw):
    """Cross-validated before/after: train the update without one fold of women, test on that fold."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    tr = training_rows(df).reset_index(drop=True)
    if len(tr) < 20:
        return None
    y = pd.to_numeric(tr.hb_value).to_numpy(float)
    cut = np.where(pd.to_numeric(tr.trimester) == 2, 10.5, 11.0)
    old = score_df(tr, model).pred_hb.to_numpy()
    new = np.zeros(len(tr))
    for a, b in KFold(min(k, len(tr) // 4), shuffle=True, random_state=0).split(tr):
        m = federated_update(tr.iloc[a], model, **kw)
        new[b] = score_df(tr.iloc[b], m).pred_hb.to_numpy()
    anemic = (y < cut).astype(int)
    auc = lambda p: roc_auc_score(anemic, cut - p) if 0 < anemic.sum() < len(anemic) else np.nan  # noqa: E731
    rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))  # noqa: E731
    return pd.DataFrame({"current model": [rmse(old), auc(old), float(np.mean(old - y))],
                         "updated model": [rmse(new), auc(new), float(np.mean(new - y))]},
                        index=["Hb error (RMSE, g/dL)", "AUROC for anemia", "mean predicted minus measured Hb"])


# ---------------------------------------------------------------- report

def plural(n, one, many):
    return f"{n} {one if n == 1 else many}"


def anemic_by_who(df):
    """Anemia from a numeric Hb and the trimester on the test date (WHO: <11.0, <10.5 in the 2nd, <11.0)."""
    cut = np.where(df.trimester == 2, 10.5, 11.0)
    return pd.Series(np.where(df.hb_value.notna() & df.trimester.notna(), (df.hb_value < cut).astype(float), np.nan),
                     index=df.index)


def build_report(df, imp):
    n = len(df)
    rep = {"n": n, "created": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
    if n == 0:
        return rep
    rep["puskesmas"] = sorted(df.puskesmas.dropna().unique().tolist())
    rep["by_entry"] = df.entry_type.value_counts().to_dict()
    rep["lmp_range"] = [str(df.lmp_date.min())[:10], str(df.lmp_date.max())[:10]] if df.lmp_date.notna().any() else None
    rep["imports"] = imp

    cat = df.hb_category.fillna("missing").map(HB_CATEGORIES).value_counts()
    rep["hb_categories"] = cat.rename_axis("Hb entry").reset_index(name="Records")
    rep["hb_categories"]["Share"] = (rep["hb_categories"].Records / n).map("{:.1%}".format)
    num = df.hb_value.between(*RANGES["hb_value"])
    dated = num & df.hb_test_date.notna()
    ready_label = dated & df.lmp_date.notna() & df.trimester.notna()
    core = pd.concat([pd.to_numeric(df[c], errors="coerce").between(*RANGES[c]) for c in ["age", "gravida", "height", "weight"]],
                     axis=1).all(axis=1)
    ready = ready_label & core
    rep["label"] = dict(hb_numeric=int(num.sum()), hb_numeric_with_date=int(dated.sum()),
                        label_ready=int(ready_label.sum()), training_ready=int(ready.sum()),
                        anemic_who=int(anemic_by_who(df[ready]).sum()) if ready.any() else 0)

    rows = []
    for label, f in MODEL_INPUTS:
        if f == "region":
            s = df.region
            present = s.notna()
            rows.append(dict(input=label, field=f, present=int(present.sum()), share=present.mean(),
                             mean=None, sd=None, min=None, max=None, out_of_range=0))
            continue
        s = pd.to_numeric(df[f], errors="coerce")
        present = s.notna()
        lo, hi = RANGES.get(f, (-np.inf, np.inf))
        bad = present & ~s.between(lo, hi)
        rows.append(dict(input=label, field=f, present=int(present.sum()), share=present.mean(),
                         mean=s.mean(), sd=s.std(), min=s.min(), max=s.max(), out_of_range=int(bad.sum())))
    cov = pd.DataFrame(rows)
    rep["coverage"] = cov
    rep["inputs_complete"] = int((cov.share >= 0.8).sum())

    fix = []
    cat_only = df.hb_category.isin(["not_anemic", "mild", "moderate", "severe", "anemic"]).sum()
    if cat_only:
        fix.append(f"Hb is recorded only as a category in {cat_only} records ({cat_only / n:.0%}). The model is "
                   "trained on Hb in g/dL, so the number from the meter should be written down too.")
    if num.sum() > dated.sum():
        fix.append(f"{plural(int(num.sum() - dated.sum()), 'numeric Hb result has', 'numeric Hb results have')} no test date. Without the date the "
                   "trimester at the test, and so the WHO cutoff, is unknown.")
    nt = (df.hb_category == "not_tested").sum()
    if nt:
        fix.append(f"{nt} records ({nt / n:.0%}) say the woman was not tested. These cannot be used for training, "
                   "and they are the women a screening model is meant to help.")
    miss = df.hb_category.isin(["missing", "unreadable"]).sum()
    if miss:
        fix.append(f"{plural(miss, 'record has', 'records have')} an empty or unreadable Hb cell.")
    for _, r in cov.iterrows():
        if r.out_of_range:
            fix.append(f"{r.input}: {plural(r.out_of_range, 'value is', 'values are')} outside the plausible range "
                       f"{RANGES[r.field][0]}-{RANGES[r.field][1]}. Check {'it' if r.out_of_range == 1 else 'them'} "
                       "in the register before training.")
    absent = cov[cov.share == 0].input.tolist()
    if absent:
        fix.append(f"Not recorded at all: {', '.join(absent)}. The model fills these with the IFLS median, which "
                   "lowers accuracy.")
    part = cov[(cov.share > 0) & (cov.share < 0.8)]
    if len(part):
        fix.append("Missing in more than 20% of records: " +
                   ", ".join(f"{r.input} ({1 - r.share:.0%})" for r in part.itertuples()) + ".")
    if len(imp):
        ex, wo = int(imp.exact_duplicates.sum()), int(imp.same_woman_duplicates.sum())
        if ex or wo:
            fix.append(f"{ex} exact duplicate rows and {wo} repeat rows for the same woman were removed when "
                       "the files were imported. Fix the source register so they do not come back.")
    east = df.province.astype(str).str.upper().isin(EASTERN).sum()
    if east:
        fix.append(f"{plural(east, 'record comes', 'records come')} from provinces outside the main IFLS. The model's AUROC fell to 0.61 "
                   "in eastern Indonesia, so it should be retrained with local data before use there.")
    if 0 < ready.sum() < 10:
        fix.append("Fewer than 10 records are ready for training, so the summary below is close to one "
                   "woman's own values. Wait for more records before sharing it.")
    rep["fixes"] = fix

    stats = {}
    R = df[ready]
    for _, f in MODEL_INPUTS:
        if f == "region":
            stats["region"] = {str(k): int(v) for k, v in R.region.value_counts().items()}
            continue
        s = pd.to_numeric(R[f], errors="coerce").dropna()
        stats[f] = dict(n=int(len(s)), sum=float(s.sum()), sumsq=float((s ** 2).sum()))
    hbv = R.hb_value
    stats["hb_value"] = dict(n=int(hbv.notna().sum()), sum=float(hbv.sum()), sumsq=float((hbv ** 2).sum()))
    rep["summary"] = dict(
        schema="fl-anemia client summary v1", created=rep["created"], puskesmas=rep["puskesmas"], n_records=n,
        n_training_ready=int(ready.sum()), n_anemic_who=rep["label"]["anemic_who"],
        hb_entries={k: int(v) for k, v in df.hb_category.fillna("missing").value_counts().items()},
        duplicates_removed_at_import=int(imp.exact_duplicates.sum() + imp.same_woman_duplicates.sum()) if len(imp) else 0,
        input_coverage={r.field: round(float(r.share), 3) for r in cov.itertuples()},
        standardization_stats_training_ready=stats,
        note="Aggregates only, no individual records. The sums and sums of squares are what the server's first "
             "round needs to standardize the inputs, as in the Flower deployment.")
    return rep


def report_html(rep):
    css = ("body{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;color:#222;line-height:1.45}"
           "h1{font-size:22px}h2{font-size:17px;margin-top:28px;border-bottom:1px solid #ccc}"
           "table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 8px}"
           "th{background:#f2f2f2}.k{font-size:26px;font-weight:bold}.box{display:inline-block;margin-right:28px}")
    if rep["n"] == 0:
        return f"<html><head><style>{css}</style></head><body><h1>Puskesmas data report</h1><p>No records.</p></body></html>"
    L = rep["label"]
    cov = rep["coverage"].copy()
    cov["share"] = cov.share.map("{:.0%}".format)
    for c in ["mean", "sd", "min", "max"]:
        cov[c] = cov[c].map(lambda v: "" if v is None or pd.isna(v) else f"{v:.1f}")
    cov = cov.drop(columns=["field"]).rename(columns={"input": "Model input", "present": "Records with a value",
                                                      "share": "Share", "mean": "Mean", "sd": "SD", "min": "Min",
                                                      "max": "Max", "out_of_range": "Out of range"})
    imp = rep["imports"]
    imp_html = (imp.drop(columns=["id"]).assign(at=imp["at"].str.replace("T", " ")).rename(columns={
        "at": "Imported", "source": "File", "sheet": "Sheet", "rows_read": "Rows read",
        "names_removed": "Columns removed (names, IDs)", "exact_duplicates": "Exact duplicates",
        "same_woman_duplicates": "Same-woman repeats", "already_in_db": "Already in database",
        "saved": "Saved"}).to_html(index=False)
                if len(imp) else "<p>No files imported. All records were entered by hand.</p>")
    fixes = "".join(f"<li>{f}</li>" for f in rep["fixes"]) or "<li>Nothing to fix.</li>"
    verdict = ("Ready for local training." if L["training_ready"] >= 30 else
               "Not enough records yet for local training." if L["training_ready"] else
               "Not ready for training: no record has a numeric Hb with a test date and HPHT.")
    return f"""<html><head><meta charset="utf-8"><title>Puskesmas data report</title><style>{css}</style></head><body>
<h1>Puskesmas data report for model training</h1>
<p>Created {rep['created']}. Puskesmas: {', '.join(rep['puskesmas']) or 'not given'}.
This report holds counts and summary numbers only. No names, ID numbers or individual records are in it.</p>
<div class="box"><div class="k">{rep['n']}</div>records</div>
<div class="box"><div class="k">{L['hb_numeric']}</div>numeric Hb results</div>
<div class="box"><div class="k">{L['training_ready']}</div>ready for training</div>
<div class="box"><div class="k">{rep['inputs_complete']} of {len(MODEL_INPUTS)}</div>model inputs recorded in 80%+ of records</div>
<h2>Verdict</h2><p><b>{verdict}</b> A record is ready when it has Hb in g/dL, the test date, HPHT (so the trimester
and WHO cutoff are known), and a plausible age, pregnancy number, height and weight. Ready records with anemia by the WHO
cutoffs: {L['anemic_who']}.</p>
<h2>What to fix first</h2><ol>{fixes}</ol>
<h2>Hb entries</h2>{rep['hb_categories'].to_html(index=False)}
<h2>Model inputs</h2><p>The screening model uses these 19 inputs. Missing ones are filled with the median from
the training data, which costs accuracy.</p>{cov.to_html(index=False)}
<h2>Imported files and duplicates removed</h2>{imp_html}
<h2>For the engineers</h2><p>The file client_summary.json has the counts and, for the training-ready records,
the sum and sum of squares of each input. The server's first round uses these to standardize inputs across
Puskesmas without seeing any record. Training then runs at the Puskesmas, and only model weights leave it.</p>
</body></html>"""

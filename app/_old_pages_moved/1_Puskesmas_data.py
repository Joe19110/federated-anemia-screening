"""Anemia screening portal (sidebar page "Puskesmas data").

Puskesmas staff log in with their province, city and Puskesmas name. They upload their antenatal register or
add women by hand; every woman is screened from her first-visit data and gets a priority, so staff know whom
to test first. When the real Hb result comes back, staff enter it, and it goes to the engineers.

Engineers log in with a password. They see each Puskesmas as one client, check how the model did against the
confirmed results, retrain it across Puskesmas with federated averaging, and publish the new version.

Everything is kept in app/local_data/puskesmas.db on this computer. Names and ID numbers are never stored.
"""
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import puskesmas_lib as P  # noqa: E402

st.set_page_config(page_title="Anemia screening portal", layout="wide")
ENGINEER_PASSWORD = os.environ.get("FL_ENGINEER_PASSWORD", "engineer")
con = P.connect()
PRIO_ORDER = {"High": 0, "Medium": 1, "Low": 2}


@st.cache_data(show_spinner=False)
def read_cached(data, name):
    return P.read_upload(data, name)


def fmt_dates(df):
    out = df.copy()
    for c in out.columns:
        if c in P.DATES or c.endswith("date"):
            out[c] = pd.to_datetime(out[c], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def flash(msg):
    st.session_state.flash = msg
    st.rerun()


def show_flash():
    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))


def weeks_now(df):
    w = (pd.Timestamp(dt.date.today()) - pd.to_datetime(df.lmp_date, errors="coerce")).dt.days / 7
    return w.round(0)


# ================================================================== login
def login_page():
    st.title("Anemia screening portal")
    st.caption("For Puskesmas staff and for the engineers who train the screening model. Everything stays on "
               "this computer. Names and ID numbers are never stored.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("I work at a Puskesmas")
        st.markdown("Upload your antenatal register or add women one by one. The portal tells you which "
                    "women to test for anemia first, and you report the results back.")
        with st.form("login_puskesmas"):
            prov = st.selectbox("Province", P.PROVINCES, index=P.PROVINCES.index("BANTEN"))
            city = st.text_input("City or regency", placeholder="e.g. Kota Tangerang")
            name = st.text_input("Puskesmas", placeholder="e.g. Baja")
            if st.form_submit_button("Enter", type="primary"):
                if not city.strip() or not name.strip():
                    st.error("Fill in the city and the Puskesmas name.")
                else:
                    st.session_state.user = dict(role="puskesmas", province=prov, city=city.strip().upper(),
                                                 puskesmas=name.strip().upper(),
                                                 client=P.client_id(prov, city, name))
                    st.rerun()
    with b:
        st.subheader("I am an engineer")
        st.markdown("See every Puskesmas, check how the model is doing against the confirmed results, and "
                    "retrain it.")
        with st.form("login_engineer"):
            pw = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                if pw == ENGINEER_PASSWORD:
                    st.session_state.user = dict(role="engineer")
                    st.rerun()
                else:
                    st.error("Wrong password.")
        st.caption("Demo password: engineer (set another one with the FL_ENGINEER_PASSWORD environment variable).")


user = st.session_state.get("user")
if not user:
    login_page()
    st.stop()

with st.sidebar:
    if user["role"] == "puskesmas":
        st.markdown(f"**Puskesmas {user['puskesmas'].title()}**  \n{user['city'].title()}, {user['province'].title()}")
    else:
        st.markdown("**Engineer**")
    if st.button("Log out"):
        st.session_state.clear()
        st.rerun()

model = P.current_model(con)
if model is None:
    st.error("data/screening_model.json is missing. Create it with: "
             "python export_screening_model.py out app/data/screening_model.json")
    st.stop()


# ================================================================== Puskesmas view
def puskesmas_view(u):
    client = u["client"]
    st.title(f"Puskesmas {u['puskesmas'].title()}")
    st.caption(f"{u['city'].title()}, {u['province'].title()}. Screening model version {model.get('version', 0)}.")
    show_flash()
    df, imp = P.read_all(con, client)
    df = P.with_labels(df) if len(df) else df
    waiting = df[df.anemic_actual.isna()] if len(df) else df
    m = st.columns(4)
    m[0].metric("Women registered", f"{len(df):,}")
    m[1].metric("Predicted anemic (high priority)", f"{int((waiting.priority == 'High').sum()) if len(df) else 0:,}",
                help="Women without an Hb result whose predicted Hb is below the cutoff for their trimester")
    m[2].metric("Waiting for an Hb test", f"{len(waiting):,}")
    m[3].metric("Results sent to engineers", f"{int((df.label_source == 'entered by Puskesmas').sum()) if len(df) else 0:,}")

    t1, t2, t3, t4, t5 = st.tabs(["1. Upload register", "2. Add a woman", "3. Priority list",
                                  "4. Enter Hb results", "5. My data and report"])

    # ---------------------------------------------------------- upload
    with t1:
        st.markdown("Upload your antenatal register as it is (the e-Kohort Excel file) or a CSV in the template "
                    "format. Names and NIK are removed straight away, duplicate rows are taken out, and every "
                    "woman is screened. Saving sends the records to the engineers.")
        c1, c2 = st.columns([3, 2])
        up = c1.file_uploader("Register file (.xlsx or .csv)", type=["xlsx", "xls", "csv"])
        with c2:
            st.markdown("No file at hand? Try a synthetic example (random values, no real patients).")
            if st.button("Synthetic register, e-Kohort layout"):
                st.session_state.demo_src = str(P.DEMO_REGISTER)
            if st.button("Synthetic CSV with Hb results"):
                st.session_state.demo_src = str(P.DEMO_REGISTER.parent / "contoh_template_SINTETIS.csv")
            st.download_button("Empty CSV template", P.template_csv(), "template_puskesmas.csv", "text/csv")
        with st.expander("What goes in each template column"):
            st.dataframe(P.template_guide(), hide_index=True)
        src = None
        if up is not None:
            src = (up.getvalue(), up.name)
        elif st.session_state.get("demo_src") and Path(st.session_state.demo_src).exists():
            f = Path(st.session_state.demo_src)
            src = (f.read_bytes(), f.name)
        if src is not None:
            data, name = src
            try:
                sheets = read_cached(data, name)
            except Exception as e:  # noqa: BLE001
                st.error(f"Could not read {name}: {e}")
                sheets = {}
            if not sheets:
                st.warning("No sheet in this file looks like a register (no column such as Usia Ibu, HPHT, BB, TB "
                           "or HB). Check the file or use the CSV template.")
            else:
                st.markdown(f"File: **{name}**")
                names = list(sheets)
                default = [s for s in names if not P.looks_like_copy(s)] or names
                pick = st.multiselect("Sheets to import", names, default=default)
                rule = st.radio("What counts as a duplicate",
                                ["Exact copies only: every cell the same apart from the row number",
                                 "Also the same woman entered twice: same village, age, pregnancy number and HPHT"])
                rule_key = "exact" if rule.startswith("Exact") else "same_woman"
                if pick:
                    parts, infos = [], []
                    for sh in pick:
                        std, info = P.standardize(sheets[sh], name, sh)
                        parts.append(std)
                        infos.append(info)
                    allr = pd.concat(parts, ignore_index=True)
                    ex, wo, orig = P.find_duplicates(allr, rule_key)
                    keep = allr[~ex & ~wo].copy()
                    keep["record_key"] = P.scoped_keys(keep, client)
                    keep["client"] = client
                    for col, val in [("province", u["province"]), ("district", u["city"]),
                                     ("puskesmas", u["puskesmas"])]:
                        keep[col] = keep[col].fillna(val) if col in keep else val
                    keep["region"] = keep["region"].fillna(keep.province.map(P.region_of))
                    if keep["urban"].isna().all():
                        keep["urban"] = 1.0 if u["city"].startswith("KOTA") else 0.0
                    sc = P.score_df(keep, model)
                    for c in ["pred_hb", "risk", "priority", "flagged"]:
                        keep[c] = sc[c]
                    keep["model_version"] = model.get("version", 0)
                    keep = P.with_labels(keep)
                    in_db = P.existing_keys(con, keep.record_key)
                    already = keep.record_key.isin(in_db)
                    new = keep[~already]
                    dropped = sorted({c for i in infos for c in i["dropped_columns"]})
                    mm = st.columns(5)
                    mm[0].metric("Rows read", f"{len(allr):,}")
                    mm[1].metric("Duplicates removed", f"{int(ex.sum() + wo.sum()):,}")
                    mm[2].metric("Already saved before", f"{int(already.sum()):,}")
                    mm[3].metric("New women", f"{len(new):,}")
                    nw = new[new.anemic_actual.isna()]
                    mm[4].metric("Predicted anemic among them", f"{int((nw.priority == 'High').sum()):,}")
                    if dropped:
                        st.info(f"Removed before anything is shown: {', '.join(dropped)}.")
                    if len(new):
                        st.caption(f"Of the {len(new)} new women, {len(new) - len(nw)} already have an Hb result in "
                                   f"the register. The other {len(nw)}: high priority "
                                   f"{int((nw.priority == 'High').sum())}, medium {int((nw.priority == 'Medium').sum())}, "
                                   f"low {int((nw.priority == 'Low').sum())}.")
                    if ex.any() or wo.any():
                        with st.expander(f"Duplicate rows that will be taken out ({int(ex.sum() + wo.sum())})"):
                            dup = allr[ex | wo].copy()
                            dup["reason"] = ["exact copy" if e else "same woman" for e in ex[ex | wo]]
                            dup["copy of row"] = allr.row_no.reindex(orig[ex | wo]).values
                            st.dataframe(fmt_dates(dup[["sheet", "row_no", "reason", "copy of row", "village", "age",
                                                        "gravida", "lmp_date", "hb_category"]]), hide_index=True)
                    if st.button(f"Save {len(new):,} women and send to the engineers", type="primary",
                                 disabled=len(new) == 0):
                        saved = P.insert(con, new)
                        for sh, info in zip(pick, infos):
                            part = allr.sheet == sh
                            P.log_import(con, info, ex[part].sum(), wo[part].sum(),
                                         (already & (keep.sheet == sh)).sum(), int((new.sheet == sh).sum()), client)
                        st.session_state.pop("demo_src", None)
                        flash(f"Saved {saved:,} women and sent them to the engineers. "
                              f"{int((nw.priority == 'High').sum())} are predicted anemic: see tab 3, Priority list.")

    # ---------------------------------------------------------- one woman
    with t2:
        st.markdown("Enter a woman at her first visit. She is screened straight away. Leave a field empty when it "
                    "was not measured.")
        last = st.session_state.get("last_place", {})
        with st.form("one_woman"):
            a = st.columns(4)
            code = a[0].text_input("Register number or patient code", help="Not a name and not a NIK.")
            village = a[1].text_input("Village (desa/kelurahan)", value=last.get("village", ""))
            visit = a[2].date_input("Visit date", value=dt.date.today())
            lmp = a[3].date_input("HPHT (first day of last period)", value=None)
            a = st.columns(4)
            age = a[0].number_input("Age (years)", 10, 60, value=None, step=1)
            grav = a[1].number_input("Pregnancy number (kehamilan ke-)", 1, 20, value=None, step=1)
            weight = a[2].number_input("Weight, BB (kg)", 20.0, 200.0, value=None, step=0.1)
            height = a[3].number_input("Height, TB (cm)", 100.0, 200.0, value=None, step=0.1)
            a = st.columns(4)
            sbp = a[0].number_input("Systolic BP (mmHg)", 50, 250, value=None, step=1)
            dbp = a[1].number_input("Diastolic BP (mmHg)", 30, 150, value=None, step=1)
            pulse = a[2].number_input("Pulse (per minute)", 30, 200, value=None, step=1)
            muac = a[3].number_input("Upper-arm circumference, LILA (cm)", 10.0, 50.0, value=None, step=0.1)
            with st.expander("More (history, symptoms, earlier Hb)"):
                a = st.columns(4)
                iron = a[0].selectbox("Iron tablets (TTD) this pregnancy", ["Unknown", "Yes", "No"])
                iron_n = a[1].number_input("Number of iron tablets received", 0, 400, value=None, step=1)
                nvis = a[2].number_input("Antenatal visits so far, this one included", 0, 30, value=None, step=1)
                edu = a[3].selectbox("Education", ["Unknown"] + list(P.EDUCATION.values()))
                a = st.columns(4)
                nsym = a[0].number_input("Symptoms in the last 4 weeks (count)", 0, 20, value=None, step=1,
                                         help="For example headache, cough, fever, stomach ache, diarrhea, nausea.")
                selfh = a[1].selectbox("Self-rated health", ["Unknown"] + list(P.SELF_HEALTH.values()))
                bed = a[2].number_input("Days in bed in the last 4 weeks", 0, 31, value=None, step=1)
                prior = a[3].number_input("Earlier Hb result, if any (g/dL)", 3.0, 20.0, value=None, step=0.1)
            submitted = st.form_submit_button("Save and screen", type="primary")
        if submitted:
            errors = []
            if not code.strip():
                errors.append("Enter the register number or a patient code.")
            elif re.fullmatch(r"\d{16}", code.strip()):
                errors.append("This looks like a NIK. Use the register number instead.")
            elif re.fullmatch(r"[A-Za-z]+( [A-Za-z]+)+", code.strip()):
                errors.append("This looks like a name. Use the register number instead.")
            if lmp is not None and lmp > visit:
                errors.append("HPHT is after the visit date.")
            for e in errors:
                st.error(e)
            if not errors:
                rec = dict(client=client, patient_code=code.strip(), puskesmas=u["puskesmas"],
                           village=village.strip().upper() or None, district=u["city"], province=u["province"],
                           region=P.region_of(u["province"]), urban=1.0 if u["city"].startswith("KOTA") else 0.0,
                           age=age, gravida=grav, lmp_date=lmp, visit_date=visit, weight=weight, height=height,
                           muac=muac, sbp=sbp, dbp=dbp, pulse=pulse, iron={"Yes": 1.0, "No": 0.0}.get(iron),
                           iron_n=iron_n, n_visits=nvis, education={v: k for k, v in P.EDUCATION.items()}.get(edu),
                           n_symptoms=nsym, self_health={v: k for k, v in P.SELF_HEALTH.items()}.get(selfh),
                           days_bed=bed, prior_hb=prior, hb_value=None, hb_test_date=None)
                one = pd.DataFrame([rec])
                for c in P.DATES:
                    one[c] = pd.to_datetime(one[c], errors="coerce")
                one["bmi"] = one.weight / (one.height / 100) ** 2 if weight and height else np.nan
                one = P.add_gestation(one)
                res = P.score(one.iloc[0].to_dict(), model)
                r = one.iloc[0].to_dict()
                r.update(pred_hb=res["pred_hb"], risk=res["risk"], flagged=float(res["flagged"]),
                         priority=res["priority"], model_version=model.get("version", 0), hb_category="not_tested",
                         record_key=P.manual_key(rec), entry_type="manual", source="entered by hand", sheet=None)
                if P.existing_keys(con, [r["record_key"]]):
                    st.warning("This woman is already saved with the same values.")
                else:
                    P.insert(con, pd.DataFrame([r]))
                st.session_state.last_place = dict(village=village)
                st.session_state.last_entry = dict(r=r, res=res)
        le = st.session_state.get("last_entry")
        if le:
            r, res = le["r"], le["res"]
            st.markdown(f"##### Result for {r['patient_code']}")
            msg = {"High": st.error, "Medium": st.warning, "Low": st.success}[res["priority"]]
            msg(P.PRIORITY_TEXT[res["priority"]])
            k = st.columns(3)
            k[0].metric("Predicted Hb", f"{res['pred_hb']:.1f} g/dL")
            tri = r.get("trimester")
            k[1].metric("Anemia cutoff for her trimester", f"{res['cutoff']:.1f} g/dL")
            k[2].metric("Weeks pregnant", "unknown" if pd.isna(r.get("ga_weeks")) else f"{r['ga_weeks']:.0f}")
            notes = []
            if pd.isna(tri):
                notes.append("Without HPHT the trimester is unknown, so the 11.0 g/dL cutoff was used.")
            if res["n_missing_inputs"] > 8:
                notes.append(f"{res['n_missing_inputs']} of 24 inputs were empty, so this estimate is rough.")
            notes.append("This is a prediction from a research model. It decides who to test first and does not "
                         "replace the Hb test. When her result comes back, enter it in tab 4.")
            st.caption(" ".join(notes))

    # ---------------------------------------------------------- priority list
    with t3:
        if waiting.empty:
            st.info("No women waiting for an Hb test. Upload a register or add a woman first.")
        else:
            st.markdown("Women who have no Hb result yet, most urgent first. Use the register number to find each "
                        "woman in your own register.")
            k = st.columns(3)
            for i, p in enumerate(["High", "Medium", "Low"]):
                k[i].metric(P.PRIORITY_TEXT[p].split(":")[0] + " priority", f"{int((waiting.priority == p).sum()):,}",
                            help=P.PRIORITY_TEXT[p])
            show = st.multiselect("Show", ["High", "Medium", "Low"], default=["High", "Medium"])
            w = waiting[waiting.priority.isin(show)].copy()
            w["order"] = w.priority.map(PRIO_ORDER)
            w = w.sort_values(["order", "risk"], ascending=[True, False])
            wk = weeks_now(w)
            table = pd.DataFrame({"Woman": P.woman_label(w).values, "Village": w.village.values,
                                  "Age": w.age.values, "Weeks pregnant now": wk.values,
                                  "Predicted Hb (g/dL)": w.pred_hb.round(1).values, "Priority": w.priority.values})
            table["Note"] = np.where(wk > 42, "may have delivered", "")
            st.dataframe(table, hide_index=True)
            st.download_button("Download this list (CSV)", table.to_csv(index=False).encode(), "priority_list.csv",
                               "text/csv")

    # ---------------------------------------------------------- results
    with t4:
        st.markdown("When a woman's Hb test comes back, enter the result here. It is sent to the engineers, who "
                    "use it to check and retrain the model.")
        if df.empty:
            st.info("No women registered yet.")
        else:
            redo = st.checkbox("Also show women who already have a result (to correct one)")
            pool = (df if redo else waiting).copy()
            pool["order"] = pool.priority.map(PRIO_ORDER)
            pool = pool.sort_values(["order", "risk"], ascending=[True, False])
            if pool.empty:
                st.success("Every woman has a result.")
            else:
                labels = (P.woman_label(pool) + " · " + pool.village.fillna("").astype(str) + " · "
                          + pool.priority.fillna("") + " priority").tolist()
                pick = st.selectbox("Woman", range(len(pool)), format_func=lambda i: labels[i])
                kind = st.radio("Result", ["Hb value from the meter (g/dL)",
                                           "Only anemic or not (test without a number)"], horizontal=True)
                a = st.columns(3)
                if kind.startswith("Hb"):
                    hbv = a[0].number_input("Hb (g/dL)", 3.0, 20.0, value=None, step=0.1)
                    tdate = a[1].date_input("Test date", value=dt.date.today())
                    an = None
                else:
                    an = a[0].radio("The test says she is", ["Anemic", "Not anemic"]) == "Anemic"
                    hbv, tdate = None, None
                if st.button("Save result and send to engineers", type="primary"):
                    if kind.startswith("Hb") and hbv is None:
                        st.error("Enter the Hb value.")
                    else:
                        rid = int(pool.iloc[pick].id)
                        P.save_result(con, rid, hb_value=hbv, test_date=tdate, anemic=an)
                        r = pd.read_sql("SELECT anemic_actual, priority FROM records WHERE id = ?", con, params=(rid,)).iloc[0]
                        verdict = "anemic" if r.anemic_actual == 1 else "not anemic"
                        flash(f"Saved: {P.woman_label(pool.iloc[[pick]]).iloc[0]} is {verdict} "
                              f"(she was {r.priority} priority). Sent to the engineers.")
            done = df[df.label_source == "entered by Puskesmas"]
            hp = df[df.priority == "High"]
            if len(hp):
                hp_done = hp[hp.anemic_actual.notna()]
                st.caption(f"High-priority women with a result: {len(hp_done)} of {len(hp)}, and "
                           f"{int(hp_done.anemic_actual.sum())} of them turned out anemic.")
            if len(done):
                st.markdown("##### Results you sent")
                st.dataframe(pd.DataFrame({"Woman": P.woman_label(done).values,
                                           "Hb (g/dL)": done.hb_value.values,
                                           "Anemic": np.where(done.anemic_actual == 1, "yes", "no"),
                                           "Priority given": done.priority.values,
                                           "Sent": done.result_entered_at.str.replace("T", " ").values}),
                             hide_index=True)

    # ---------------------------------------------------------- my data
    with t5:
        if df.empty:
            st.info("No data yet.")
        else:
            cols = ["id", "entry_type", "sheet", "row_no", "patient_code", "village", "age", "gravida", "lmp_date",
                    "visit_date", "weight", "height", "hb_category", "hb_value", "priority"]
            st.dataframe(fmt_dates(df[cols]), hide_index=True)
            rep = P.build_report(df, imp)
            st.download_button("Download the data report (HTML)", P.report_html(rep).encode(), "puskesmas_report.html",
                               "text/html")
            st.caption("The report holds counts only. The engineers see the same report.")
            with st.expander("Remove records"):
                rid = st.number_input("Record id", min_value=1, step=1, value=None)
                if st.button("Delete this record") and rid:
                    con.execute("DELETE FROM records WHERE id = ? AND client = ?", (int(rid), client))
                    con.commit()
                    flash(f"Deleted record {int(rid)}.")
                sure = st.checkbox("I want to delete all of this Puskesmas's records")
                if st.button("Delete all my records", disabled=not sure):
                    con.execute("DELETE FROM records WHERE client = ?", (client,))
                    con.execute("DELETE FROM imports WHERE client = ?", (client,))
                    con.commit()
                    flash("All records of this Puskesmas were deleted.")


# ================================================================== engineer view
def engineer_view():
    st.title("Engineer dashboard")
    st.caption("Each Puskesmas is one client. This page shows counts, scores and model weights, not individual "
               "women. In a real deployment each Puskesmas would train on its own computer and only the model "
               "weights would travel.")
    show_flash()
    df, imp = P.read_all(con)
    df = P.with_labels(df) if len(df) else df
    m = st.columns(5)
    m[0].metric("Puskesmas", f"{df.client.nunique() if len(df) else 0}")
    m[1].metric("Women registered", f"{len(df):,}")
    m[2].metric("Predicted anemic, waiting", f"{int(((df.priority == 'High') & df.anemic_actual.isna()).sum()) if len(df) else 0:,}")
    m[3].metric("Confirmed results", f"{int(df.anemic_actual.notna().sum()) if len(df) else 0:,}")
    m[4].metric("Model in use", f"version {model.get('version', 0)}")
    t1, t2, t3, t4, t5 = st.tabs(["Puskesmas overview", "How the model is doing", "Retrain with confirmed results",
                                  "Data reports", "Model versions"])

    with t1:
        if df.empty:
            st.info("No Puskesmas has sent data yet.")
        else:
            rows = []
            for c, g in df.groupby(df.client.fillna("(no Puskesmas)")):
                gi = imp[imp.client == c] if len(imp) else imp
                rows.append({"Puskesmas": c, "Women": len(g), "Uploads": len(gi),
                             "Last upload": gi["at"].max().replace("T", " ") if len(gi) else "",
                             "High priority": int((g.priority == "High").sum()),
                             "Waiting for a test": int(g.anemic_actual.isna().sum()),
                             "Results sent by staff": int((g.label_source == "entered by Puskesmas").sum()),
                             "Known outcome": int(g.anemic_actual.notna().sum()),
                             "Confirmed anemic": int((g.anemic_actual == 1).sum()),
                             "Has an Hb value": len(P.training_rows(g))})
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("Known outcomes come from Hb values (WHO trimester cutoffs), from results the staff entered, "
                       "or from the Hb category already in the register.")

    with t2:
        overall, per = P.check_model(df, model) if len(df) else (None, None)
        if overall is None:
            st.info("No woman has a known result yet.")
        else:
            k = st.columns(4)
            k[0].metric("Women with a known result", f"{int(overall['women with a result'])}")
            k[1].metric("AUROC", "n/a" if pd.isna(overall["AUROC"]) else f"{overall['AUROC']:.2f}",
                        help="How well the risk ranks anemic above non-anemic women (0.5 = chance)")
            k[2].metric("Anemic women flagged High", "n/a" if pd.isna(overall["High: share of anemic caught"])
                        else f"{overall['High: share of anemic caught']:.0%}")
            k[3].metric("Anemic women flagged High or Medium", "n/a" if pd.isna(overall["High+Medium: share of anemic caught"])
                        else f"{overall['High+Medium: share of anemic caught']:.0%}")
            st.dataframe(per.round(3))
            st.caption(f"Model version {model.get('version', 0)}. In the paper's cross-validation the base model "
                       "had AUROC 0.72 in IFLS and 0.61 in eastern Indonesia. Small numbers of results give wide "
                       "uncertainty.")

    with t3:
        tr = P.training_rows(df) if len(df) else df
        st.markdown("Federated averaging across Puskesmas, starting from the model in use. Each Puskesmas trains "
                    "on its own women with a measured Hb; only the weights are averaged. A pull toward the current "
                    "model keeps it from forgetting what it learned from IFLS.")
        if tr.empty:
            st.info("No woman has an Hb value with a test date yet. Results entered as anemic yes/no can be used "
                    "to check the model but not to train it.")
        else:
            st.dataframe(tr.groupby(tr.client.fillna("(no Puskesmas)")).size().rename("women with an Hb value")
                         .reset_index().rename(columns={"client": "Puskesmas"}), hide_index=True)
            a = st.columns(3)
            rounds = a[0].slider("Rounds", 5, 100, 30, 5)
            steps = a[1].slider("Local steps per round", 1, 20, 5)
            prior = a[2].select_slider("Pull toward the current model", [0.1, 0.3, 1.0, 3.0, 10.0], value=1.0,
                                       help="Higher keeps the new model closer to the current one")
            if st.button("Train an updated model", type="primary"):
                kw = dict(rounds=rounds, local_steps=steps, prior=prior)
                st.session_state.pending = dict(model=P.federated_update(df, model, **kw),
                                                compare=P.compare_update(df, model, **kw), kw=kw)
            pend = st.session_state.get("pending")
            if pend:
                if pend["compare"] is None:
                    st.warning(f"Only {len(tr)} women with an Hb value, so the update cannot be tested fairly "
                               "(at least 20 are needed). You can still publish it, but nobody knows if it is better.")
                else:
                    st.markdown("Cross-validated comparison on the women with an Hb value (each woman is predicted "
                                "by an update trained without her):")
                    st.dataframe(pend["compare"].round(3))
                    st.caption("Publish only if the updated model is not worse. Lower Hb error and higher AUROC "
                               "are better; a mean difference near 0 means the predictions are not biased.")
                if st.button("Publish the updated model to all Puskesmas"):
                    v = P.save_model_version(con, pend["model"], f"FedAvg {pend['kw']}, "
                                             f"{pend['model']['n_train_update']} women, "
                                             f"{pend['model']['n_clients_update']} Puskesmas")
                    n = P.rescore(con, P.current_model(con))
                    st.session_state.pop("pending")
                    flash(f"Published version {v}. All {n} women were screened again with it.")

    with t4:
        if df.empty:
            st.info("No data yet.")
        else:
            which = st.selectbox("Puskesmas", ["All"] + sorted(df.client.fillna("(no Puskesmas)").unique()))
            d = df if which == "All" else df[df.client.fillna("(no Puskesmas)") == which]
            i2 = imp if which == "All" or imp.empty else imp[imp.client == which]
            rep = P.build_report(d, i2)
            L = rep["label"]
            k = st.columns(3)
            k[0].metric("Records", rep["n"])
            k[1].metric("Ready for training", L["training_ready"])
            k[2].metric("Inputs in 80%+ of records", f"{rep['inputs_complete']} of {len(P.MODEL_INPUTS)}")
            st.markdown("\n".join(f"{i}. {f}" for i, f in enumerate(rep["fixes"], 1)) or "Nothing to fix.")
            a, b = st.columns(2)
            a.download_button("Report (HTML)", P.report_html(rep).encode(), "puskesmas_report.html", "text/html")
            b.download_button("client_summary.json", json.dumps(rep["summary"], indent=1).encode(),
                              "client_summary.json", "application/json")

    with t5:
        st.dataframe(P.model_history(con), hide_index=True)
        st.caption("Version 0 is the model from the paper. Each published update screens every woman again.")
        with st.expander("Demo tools"):
            sure = st.checkbox("Delete every record, upload log and model update (start the demo again)")
            if st.button("Reset the portal", disabled=not sure):
                for t in ["records", "imports", "models"]:
                    con.execute(f"DELETE FROM {t}")
                con.commit()
                flash("The portal is empty again and uses version 0.")


if user["role"] == "puskesmas":
    puskesmas_view(user)
else:
    engineer_view()

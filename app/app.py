"""Anemia screening in pregnancy: the app.

    streamlit run app/app.py

Opens on the screening portal (portal.py), where Puskesmas staff and engineers log in. The paper's results
are on the second page, "Research results" (results.py).
"""
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Anemia screening", layout="wide")

if hasattr(st, "navigation"):
    st.navigation([st.Page(str(HERE / "portal.py"), title="Screening portal", default=True),
                   st.Page(str(HERE / "results.py"), title="Research results")]).run()
else:  # Streamlit older than 1.36 has no page menu: show the portal only
    st.warning("This Streamlit version is old, so only the screening portal is shown. "
               "Update it with: pip install -U streamlit")
    code = (HERE / "portal.py").read_text(encoding="utf-8")
    exec(compile(code, str(HERE / "portal.py"), "exec"), {"__file__": str(HERE / "portal.py"), "__name__": "__main__"})

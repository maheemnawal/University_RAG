"""Streamlit frontend.  Run:  streamlit run streamlit_app.py   (API must be running)."""
import os

import requests
import streamlit as st

st.set_page_config(page_title="NTU Knowledge Assistant", layout="wide")
st.title("NTU Knowledge Assistant")

API = st.sidebar.text_input("API URL", os.getenv("API_URL", "http://localhost:8000"))


def call(method, path, **kw):
    try:
        r = requests.request(method, API.rstrip("/") + path, timeout=120, **kw)
    except requests.RequestException as e:
        return None, f"Cannot reach API: {e}"
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        return None, f"{r.status_code}: {detail}"
    return r.json(), None


health, _ = call("GET", "/health")
if health:
    st.sidebar.caption(f"{health['chunks_indexed']} chunks | {health['llm']}")
src_data, src_err = call("GET", "/sources")
sources = (src_data or {}).get("sources", [])
role = (src_data or {}).get("role")
if role:
    st.sidebar.success(f"Role: {role}")
elif src_err:
    st.sidebar.error(src_err)

tab_ask, tab_src, tab_up, tab_met = st.tabs(["Ask", "Sources", "Upload", "Metrics"])

with tab_ask:
    c1, c2, c3 = st.columns(3)
    mode = c1.selectbox("Retrieval mode", ["hybrid", "dense", "keyword"])
    top_k = c2.slider("Top-k", 1, 10, 4)
    include_old = c3.checkbox("Include outdated versions", False)
    f1, f2 = st.columns(2)
    category = f1.selectbox("Category filter", ["All"] + sorted({s["category"] for s in sources}))
    source = f2.selectbox("Document filter", ["All"] + sorted(s["filename"] for s in sources))
    question = st.text_area("Your question", max_chars=500, height=90)

    if st.button("Ask", type="primary"):
        if len(question.strip()) < 3:
            st.warning("Please enter a question (at least 3 characters).")
        else:
            body = {"question": question, "top_k": top_k, "mode": mode, "include_outdated": include_old,
                    "category": None if category == "All" else category,
                    "source": None if source == "All" else source}
            with st.spinner("Searching documents..."):
                res, err = call("POST", "/ask", json=body)
            if err:
                st.error(err)
            else:
                (st.info if res["abstained"] else st.success)(res["answer"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Latency", f"{res['latency_ms']} ms")
                m2.metric("Mode", res["mode"])
                m3.metric("Abstained", "yes" if res["abstained"] else "no")
                if res["abstained"]:
                    st.caption(f"Reason: {res['abstain_reason']}")
                if res["quarantined_chunk_ids"]:
                    st.warning(f"Excluded suspicious chunks: {res['quarantined_chunk_ids']}")
                for c in res["citations"]:
                    with st.expander(f"[{c['label']}] {c['source']} | {c['chunk_id']} | v{c['version']} ({c['effective_date']})"):
                        st.write(c["snippet"])
                        st.caption(f"score {c['score']} | page {c['page']} | {c['category']}")

with tab_src:
    st.dataframe(sources, use_container_width=True)

with tab_up:
    if role in ("faculty", "admin"):
        up = st.file_uploader("Document", type=["pdf", "docx", "txt", "md", "csv"])
        u1, u2, u3, u4 = st.columns(4)
        cat = u1.text_input("Category")
        ver = u2.text_input("Version", "1.0")
        eff = u3.text_input("Effective date (YYYY-MM-DD)")
        lvls = ["public", "faculty"] + (["admin"] if role == "admin" else [])
        acc = u4.selectbox("Access level", lvls)
        if st.button("Upload and index") and up:
            res, err = call("POST", "/upload", files={"file": (up.name, up.getvalue())},
                            data={"category": cat, "version": ver, "effective_date": eff, "access_level": acc})
            st.error(err) if err else st.success(f"Indexed {res['filename']} ({res['chunks_added']} chunks)")
    else:
        st.info("Uploads are available to faculty and admin roles only.")

with tab_met:
    res, err = call("GET", "/metrics")
    if err:
        st.info(err)
    else:
        st.json(res)
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="SmartCache", layout="centered")
page = st.sidebar.radio("View", ["Chat", "Analytics"])
bypass = st.sidebar.checkbox("Skip cache (always ask LLM)")
if st.sidebar.button("Clear cache"):
    try:
        st.sidebar.success(f"Removed {requests.delete(f'{API}/cache', timeout=10).json()['removed']} entries")
    except requests.RequestException:
        st.sidebar.error("Backend not reachable")


def get(path):
    try:
        return requests.get(f"{API}{path}", timeout=10).json()
    except requests.RequestException:
        st.error("Backend not reachable. Start it with: uvicorn app.main:app --reload")
        st.stop()


if page == "Chat":
    st.title("SmartCache Chat")
    st.caption("Each message is treated as a standalone question.")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("meta"):
                st.caption(m["meta"])

    if prompt := st.chat_input("Ask anything"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    resp = requests.post(f"{API}/query", json={"query": prompt, "bypass_cache": bypass}, timeout=90)
                except requests.RequestException:
                    resp = None
            if resp is None or resp.status_code != 200:
                st.error("Request failed. Check that the backend is running and your LLM key is valid.")
            else:
                r = resp.json()
                st.markdown(r["answer"])
                if r["source"] == "cache":
                    meta = f"Cache hit, similarity {r['similarity']:.2f}, {r['latency_ms']} ms"
                else:
                    meta = f"LLM call, {r['latency_ms']} ms"
                st.caption(meta)
                st.session_state.messages.append({"role": "assistant", "content": r["answer"], "meta": meta})
else:
    st.title("Cache analytics")
    s = get("/stats")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hit rate", f"{s['hit_rate'] * 100:.0f}%")
    c2.metric("LLM calls avoided", s["llm_calls_avoided"])
    c3.metric("Est. cost saved", f"${s['estimated_cost_saved_usd']}")
    c4.metric("Cached entries", s["cached_entries"])

    lat = pd.DataFrame({
        "path": ["Cache hit", "LLM call"],
        "ms": [s["avg_hit_latency_ms"] or 0, s["avg_llm_latency_ms"] or 0],
    })
    st.plotly_chart(px.bar(lat, x="path", y="ms", title="Average latency (ms)"), use_container_width=True)

    df = pd.DataFrame(get("/logs?limit=500"))
    if not df.empty:
        df = df[df["outcome"].isin(["hit", "miss"])].reset_index(drop=True)
        if not df.empty:
            df["hit_rate"] = (df["outcome"] == "hit").expanding().mean()
            st.plotly_chart(px.line(df, y="hit_rate", title="Cumulative hit rate"), use_container_width=True)
    st.caption("Cost saved = hits x COST_PER_CALL_USD (set in .env). It is an estimate.")

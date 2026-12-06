import hashlib, io, json, os, time
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
import core

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", page_icon="🎙️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
.block-container {padding-top: 1.2rem; max-width: 1350px;}
.hero {background: linear-gradient(120deg,#1f2a44 0%,#3b2f7d 55%,#6a3fa0 100%); color:#fff; padding: 28px 32px; border-radius: 18px; margin-bottom: 18px;}
.hero h1 {margin:0; font-size: 2.0rem;} .hero p {margin:6px 0 0 0; opacity:.88; font-size:1.0rem;}
.kpi {background: rgba(128,128,160,.10); border: 1px solid rgba(128,128,160,.25); border-radius: 14px; padding: 14px 16px;}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.1;} .kpi .l {font-size: .78rem; opacity: .7; text-transform: uppercase; letter-spacing: .04em;}
.urdu {font-family: 'Noto Nastaliq Urdu', serif; direction: rtl; text-align: right; line-height: 2.2; font-size: 1.15rem;}
.chip {display:inline-block; padding: 2px 10px; border-radius: 999px; color: #fff; font-size: .8rem; font-weight: 600;}
.moment {border-left: 5px solid; padding: 8px 12px; margin: 8px 0; border-radius: 8px; background: rgba(128,128,160,.08);}
</style>""", unsafe_allow_html=True)

CLASSES = list(core.EMO_COLORS); CMAP = {**core.EMO_COLORS, "uncertain": "#CBD2D9"}
PERF = {"12-class macro-F1": "0.18", "12-class UAR": "0.19", "7-class macro-F1": "0.25", "12-class accuracy": "≈53%", "always-neutral macro-F1 (reference)": "0.07", "episode-level genre accuracy": "≈75–83%"}

if os.path.exists("perf.json"):          # written by the notebook for the exact exported model
    PERF = json.load(open("perf.json"))

@st.cache_resource(show_spinner="Loading the language model (one-time)...")
def get_bundle():
    return core.load_bundle("emotion_model.pt", "genre_model.pt", dtype=os.environ.get("APP_DTYPE", "float32"))

def kpi(col, label, value):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div></div>', unsafe_allow_html=True)

def chip(e): return f'<span class="chip" style="background:{CMAP.get(e, "#999")}">{e}</span>'

TEMPLATE = pd.DataFrame({"start_s": [0, 24, 48, 72], "transcript": ["آج موسم بہت اچھا ہے اور میں بہت خوش ہوں", "یہ بات مجھے بالکل پسند نہیں آئی", "ہمیں امید ہے کہ آنے والا کل بہتر ہوگا", "ہم نے آج کے پروگرام میں کئی موضوعات پر بات کی"]})

# ------------------------------ sidebar ------------------------------
with st.sidebar:
    st.header("🎙️ Input")
    up = st.file_uploader("Episode CSV (needs `start_s` and `transcript`)", type=["csv"])
    st.download_button("Download CSV template", TEMPLATE.to_csv(index=False).encode("utf-8-sig"), "template.csv", "text/csv", use_container_width=True)
    st.header("⚙️ Display")
    floor = st.slider("Minimum confidence", 0.0, 0.9, 0.0, 0.05, help="Clips below this confidence are shown as 'uncertain' instead of a weak guess.")
    minutes = st.select_slider("Trend bin size (minutes)", options=[1, 2, 5, 10], value=5)
    hide_neutral = st.toggle("Hide neutral in charts", value=True)
    st.divider()
    with st.expander("ℹ️ Model card"):
        st.write("Text-only emotion model (12 classes) on LaBSE sentence embeddings, trained on human-annotated Urdu podcast clips. "
                 "Emotion is partly carried by the voice, which this model cannot hear, so treat predictions as **soft signals**, best read in aggregate (trends), not as ground truth for a single clip.")
        st.table(pd.Series(PERF, name="held-out test episodes").to_frame())
    st.caption("Your CSV is processed in memory and never stored.")

st.markdown('<div class="hero"><h1>Urdu Podcast Emotion Analyzer</h1><p>Upload a transcribed podcast episode and see how emotion evolves over time, which moments stand out, and how emotions follow each other.</p></div>', unsafe_allow_html=True)

if up is None:
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 1 · Upload\nA CSV with one row per clip: `start_s` (seconds from the start) and `transcript` (Urdu text).")
    c2.markdown("#### 2 · Analyze\nEach clip is embedded with a multilingual encoder and classified into 12 emotions.")
    c3.markdown("#### 3 · Explore\nTrends over time, emotional moments, transitions, transcript explorer and CSV export.")
    st.info("Use the sidebar to upload an episode CSV, or download the template to see the expected format.")
    st.stop()

try:
    raw = pd.read_csv(up)
except Exception as e:
    st.error(f"Could not read the CSV file: {e}"); st.stop()
missing = core.validate_columns(raw)
if missing:
    st.error(f"Missing required column(s): **{', '.join(missing)}**. Your file has: {', '.join(map(str, raw.columns[:20]))}"); st.stop()
data, n_bad = core.clean_input(raw)
if n_bad: st.warning(f"{n_bad} row(s) with a non-numeric `start_s` were skipped.")
if len(data) == 0: st.error("No valid rows to analyze."); st.stop()
if len(data) > 3000: st.warning("Very long episode: processing may take several minutes on a CPU.")

key = hashlib.md5(("||".join(data["transcript"]) + str(len(data))).encode("utf-8")).hexdigest()
if st.session_state.get("key") != key:
    B = get_bundle(); bar = st.progress(0.0, text="Embedding transcripts..."); t0 = time.time()
    E = core.embed(data["transcript"].tolist(), B, progress=lambda p: bar.progress(p, text=f"Analyzing clips... {int(p*100)}%"))
    P = core.predict(E, B); genre = core.predict_genre(E, B); bar.empty()
    st.session_state.update(key=key, P=P, genre=genre, secs=time.time() - t0)
P, genre = st.session_state["P"], st.session_state["genre"]
classes = list(get_bundle()["ck"]["classes"])
data["predicted_emotion"] = [classes[i] for i in P.argmax(1)]; data["confidence"] = P.max(1).round(3)
data["second_choice"] = [classes[i] for i in np.argsort(-P, 1)[:, 1]]
data = core.apply_confidence_floor(data, classes, floor); data["minute"] = (data["start_s"] / 60).round(2)
S = core.summarize(data, classes); shown = [c for c in classes if not (hide_neutral and c == "neutral")] + (["uncertain"] if floor > 0 else [])
st.caption(f"Processed {len(data)} clips in {st.session_state['secs']:.1f}s")

tabs = st.tabs(["📊 Overview", "⏱️ Timeline", "🔎 Transcript explorer", "🔁 Transitions", "🏷️ Genre & export"])

with tabs[0]:
    k = st.columns(5)
    kpi(k[0], "Clips / minutes", f"{S['clips']} / {S['minutes']}"); kpi(k[1], "Emotional clips", f"{S['emotional_pct']}%")
    kpi(k[2], "Dominant emotion", S["dominant"].title()); kpi(k[3], "Positive vs negative", f"{S['positive']} / {S['negative']}"); kpi(k[4], "Emotion switches", f"{S['switch_rate_pct']}%")
    a, b = st.columns([1, 1.5])
    cnt = data["emotion"].value_counts().reindex(shown).dropna().reset_index(); cnt.columns = ["emotion", "clips"]
    fig = px.pie(cnt, names="emotion", values="clips", hole=0.55, color="emotion", color_discrete_map=CMAP); fig.update_layout(margin=dict(t=30, b=0), title="Emotion mix")
    a.plotly_chart(fig, use_container_width=True)
    sh = core.bin_shares(data, classes + (["uncertain"] if floor > 0 else []), minutes)[shown]
    fig2 = go.Figure([go.Bar(x=sh.index, y=sh[c], name=c, marker_color=CMAP[c]) for c in shown]); fig2.update_layout(barmode="stack", title=f"Share of clips per {minutes}-minute bin", xaxis_title="minutes", yaxis_title="share", margin=dict(t=40))
    b.plotly_chart(fig2, use_container_width=True)
    st.subheader("Most confident emotional moments")
    for _, r in core.top_moments(data, 6).iterrows():
        st.markdown(f'<div class="moment" style="border-color:{CMAP[r.emotion]}">{chip(r.emotion)} &nbsp; <b>{r.start_s/60:.1f} min</b> · confidence {r.confidence:.2f}<div class="urdu">{r.transcript}</div></div>', unsafe_allow_html=True)
    if S["longest_streak"] >= 3: st.info(f"Longest run of emotional clips: **{S['longest_streak']} in a row**, starting around minute {S['streak_start_min']}.")

with tabs[1]:
    d = data[data["emotion"].isin(shown)].copy(); d["snippet"] = d["transcript"].str.slice(0, 80)
    fig3 = px.scatter(d, x="minute", y="emotion", color="emotion", size="confidence", size_max=14, hover_data={"snippet": True, "confidence": ":.2f", "minute": ":.1f", "emotion": False}, color_discrete_map=CMAP, category_orders={"emotion": shown})
    fig3.update_layout(height=430, xaxis_title="minutes from start", yaxis_title="", showlegend=False, margin=dict(t=20)); st.plotly_chart(fig3, use_container_width=True)
    win = st.slider("Smoothing window (clips)", 1, 25, 8)
    ts = pd.get_dummies(data["emotion"]).reindex(columns=shown, fill_value=0).astype(float).rolling(win, min_periods=1, center=True).mean(); ts["minute"] = data["minute"]
    fig4 = go.Figure([go.Scatter(x=ts["minute"], y=ts[c], name=c, mode="lines", stackgroup="one", line=dict(width=0.5, color=CMAP[c])) for c in shown])
    fig4.update_layout(title="Smoothed emotion intensity over the episode", height=360, xaxis_title="minutes", yaxis_title="share of nearby clips"); st.plotly_chart(fig4, use_container_width=True)

with tabs[2]:
    f1, f2, f3 = st.columns([2, 1, 2])
    pick = f1.multiselect("Emotions", classes + (["uncertain"] if floor > 0 else []), default=[c for c in classes if c != "neutral"])
    mc = f2.slider("Min confidence", 0.0, 1.0, 0.0, 0.05, key="mc"); q = f3.text_input("Search transcript")
    v = data[data["emotion"].isin(pick) & (data["confidence"] >= mc)]
    if q: v = v[v["transcript"].str.contains(q, regex=False)]
    st.write(f"{len(v)} clips")
    for _, r in v.head(60).iterrows():
        st.markdown(f'{chip(r.emotion)} <b>{r.start_s/60:.1f} min</b> · conf {r.confidence:.2f} · 2nd: {r.second_choice}<div class="urdu">{r.transcript}</div><hr style="opacity:.15">', unsafe_allow_html=True)
    if len(v) > 60: st.caption("Showing the first 60 matches; refine the filters or download the CSV for everything.")

with tabs[3]:
    tm, raw_counts = core.transition_matrix(data["emotion"].tolist(), classes)
    fig5 = px.imshow(tm, text_auto=".2f", color_continuous_scale="Purples", zmin=0, zmax=1, labels=dict(x="next clip", y="current clip", color="P(next | current)"))
    fig5.update_layout(height=620, title="Emotion transition probabilities (row = current emotion)"); st.plotly_chart(fig5, use_container_width=True)
    off = tm.copy(); np.fill_diagonal(off.values, 0); rawm = pd.DataFrame(raw_counts, index=classes, columns=classes); np.fill_diagonal(rawm.values, 0)
    top = rawm.stack().sort_values(ascending=False).head(5)
    st.markdown("**Most frequent emotion changes:** " + " · ".join(f"{a} → {b} ({int(n)})" for (a, b), n in top.items() if n > 0))
    st.caption("Rows with very few clips are noisy. The model leans towards neutral, so most transitions involve it.")

with tabs[4]:
    if genre is not None:
        g = genre.head(5).reset_index(); g.columns = ["genre", "score"]
        st.subheader(f"Predicted genre: {g.genre[0]}")
        st.plotly_chart(px.bar(g.iloc[::-1], x="score", y="genre", orientation="h", range_x=[0, 1]), use_container_width=True)
        st.caption("Episode-level genre from averaged clip probabilities (9 genres). Reliable mainly for Politics, Business, Showbiz, Religious and Health.")
    else:
        st.info("Genre model not installed (`genre_model.pt` not found).")
    out = data[["start_s", "transcript", "emotion", "confidence", "second_choice"]]
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download predictions (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "emotion_predictions.csv", "text/csv", use_container_width=True)
    c2.download_button("⬇️ Download summary (JSON)", json.dumps({k: (v.item() if hasattr(v, "item") else v) for k, v in S.items()}, ensure_ascii=False, indent=1).encode(), "episode_summary.json", "application/json", use_container_width=True)
    st.dataframe(out, use_container_width=True, height=360)

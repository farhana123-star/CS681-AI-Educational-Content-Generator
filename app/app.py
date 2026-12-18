import os, re, json, glob
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# AI Educational Content Generator - CS 681 project demo
# Prompt A (Direct) vs Prompt B (Structured pedagogical), Gemini + SDXL
# ---------------------------------------------------------------------------
PROJECT_DIR = os.environ.get("PROJECT_DIR", "/content/drive/MyDrive/CS681_Project")
P = json.load(open(os.path.join(PROJECT_DIR, "prompts", "prompts.json")))
LESSONS = os.path.join(PROJECT_DIR, "outputs", "text", "lessons.csv")
CONCEPTS = os.path.join(PROJECT_DIR, "outputs", "text", "concepts.csv")
IMAGES_DIR = os.path.join(PROJECT_DIR, "outputs", "images")
RESULTS = os.path.join(PROJECT_DIR, "results")
COND_NAME = {"A": "Prompt A · Direct", "B": "Prompt B · Structured pedagogical"}

st.set_page_config(page_title="AI Micro-Lesson Generator", page_icon="📘", layout="wide")
st.title("AI Educational Content Generator")
st.caption("Illustrated micro-lessons for introductory computer science · "
           f"text: {P['settings']['text_model']} · image: SDXL Base 1.0 · "
           "comparing a direct prompt (A) with a structured pedagogical prompt (B)")


# ---------- helpers ----------
def strip_for_count(t):
    t = t.replace("$", "")
    t = re.sub(r"^\s{0,3}#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*([-*+]|\d+\.)\s+", "", t, flags=re.M)
    return t.replace("**", "").replace("`", "")

def word_count(t):
    return len([w for w in strip_for_count(t).split() if re.search(r"[A-Za-z0-9]", w)])

def fk_grade(t):
    try:
        import textstat
        prose = re.sub(r"```.*?```", " ", t, flags=re.S)
        lines = [l.strip() for l in strip_for_count(prose).split("\n") if l.strip()]
        lines = [l[:-1] + "." if l.endswith(":") else (l if l[-1] in ".!?" else l + ".") for l in lines]
        return round(textstat.flesch_kincaid_grade(" ".join(lines)), 1)
    except Exception:
        return None

def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

@st.cache_resource
def get_client():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    from google import genai
    return genai.Client(api_key=key)

@st.cache_resource
def get_sdxl():
    import torch
    from diffusers import AutoPipelineForText2Image
    pipe = AutoPipelineForText2Image.from_pretrained(
        P["settings"]["image_model"], dtype=torch.float16, variant="fp16", use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe

def generate_lesson(client, topic, level, cond):
    from google.genai import types
    template = P["prompt_A"] if cond == "A" else P["prompt_B"]
    prompt = template.format(topic=topic, level_phrase=P["level_phrase"][level], audience=P["audience"][level])
    resp = client.models.generate_content(model=P["settings"]["text_model"], contents=prompt,
                                          config=types.GenerateContentConfig(seed=P["settings"]["text_seed"]))
    return resp.text or ""

def extract(client, lesson):
    from google.genai import types
    resp = client.models.generate_content(
        model=P["settings"]["extract_model"], contents=P["prompt_extract"].format(lesson_text=lesson),
        config=types.GenerateContentConfig(seed=P["settings"]["text_seed"], response_mime_type="application/json"))
    return json.loads(resp.text)

def make_image(scene, seed=1000):
    import torch
    pipe = get_sdxl()
    S = P["settings"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    return pipe(prompt=P["image_positive"].format(visual_scene=scene.rstrip(". ")),
                negative_prompt=P["image_negative"], num_inference_steps=S["image_steps"],
                guidance_scale=S["image_guidance_scale"], width=S["image_size"][0],
                height=S["image_size"][1], generator=g).images[0]


tab_gen, tab_browse, tab_results, tab_about = st.tabs(
    ["✏️ Generate a lesson", "🗂️ Experiment browser", "📊 Results", "ℹ️ How it works"])

# ---------- Tab 1: live generation ----------
with tab_gen:
    c1, c2, c3 = st.columns([3, 2, 3])
    topic = c1.text_input("Computer science topic", value="Recursion", max_chars=80)
    level = c2.selectbox("Learner level", ["Beginner", "Intermediate"])
    mode = c3.radio("Prompting strategy", ["Compare A and B", "A only", "B only"], horizontal=True)
    gpu = has_gpu()
    want_img = st.checkbox("Generate illustration (needs the GPU runtime)", value=gpu, disabled=not gpu)
    if not gpu:
        st.caption("No GPU in this session: lessons and key concepts are generated, but no new image. "
                   "Saved experiment images are in the Experiment browser tab.")
    st.caption("Each lesson uses 1 request of the free Gemini daily quota (gemini-3.5-flash-lite: 500 per day).")

    if st.button("Generate micro-lesson", type="primary"):
        client = get_client()
        if client is None:
            st.error("No GEMINI_API_KEY was given to the app. Start it from the notebook launcher cell.")
        elif not topic.strip():
            st.warning("Please enter a topic.")
        else:
            conds = ["A", "B"] if mode == "Compare A and B" else [mode[0]]
            cols = st.columns(len(conds))
            for col, cond in zip(cols, conds):
                with col:
                    st.subheader(COND_NAME[cond])
                    try:
                        with st.spinner("Writing the lesson..."):
                            lesson = generate_lesson(client, topic.strip(), level, cond)
                        st.markdown(lesson)
                        m1, m2 = st.columns(2)
                        m1.metric("Words", word_count(lesson))
                        m2.metric("Flesch–Kincaid grade", fk_grade(lesson) or "-")
                        with st.spinner("Extracting key concepts..."):
                            ex = extract(client, lesson)
                        st.markdown("**Key concepts:** " + ", ".join(ex["key_concepts"]))
                        st.caption("Visual scene: " + ex["visual_scene"])
                        if want_img:
                            with st.spinner("Drawing the illustration (about 30 s)..."):
                                st.image(make_image(ex["visual_scene"]), width="stretch")
                    except Exception as e:
                        msg = str(e)
                        if "PerDay" in msg:
                            st.error("Today's free Gemini quota is used up. Use the Experiment browser tab.")
                        elif "503" in msg:
                            st.error("Gemini is overloaded right now (503). Try again in a minute.")
                        else:
                            st.error("Generation failed: " + msg[:200])

# ---------- Tab 2: the 60 experiment lessons ----------
with tab_browse:
    if not os.path.exists(LESSONS):
        st.info("No experiment lessons saved yet.")
    else:
        df = pd.read_csv(LESSONS)
        cdf = pd.read_csv(CONCEPTS) if os.path.exists(CONCEPTS) else pd.DataFrame(columns=["gen_id"])
        mpath = os.path.join(RESULTS, "master_results.csv")
        master = pd.read_csv(mpath) if os.path.exists(mpath) else None
        b1, b2 = st.columns([3, 2])
        topics = df.sort_values("topic_id")["topic"].unique().tolist()
        sel_topic = b1.selectbox("Topic", topics)
        sel_level = b2.selectbox("Level", ["Beginner", "Intermediate"], key="browse_level")
        cols = st.columns(2)
        for col, cond in zip(cols, ["A", "B"]):
            with col:
                st.subheader(COND_NAME[cond])
                row = df[(df["topic"] == sel_topic) & (df["level"] == sel_level) & (df["condition"] == cond)]
                if row.empty:
                    st.info("Not generated yet.")
                    continue
                r = row.iloc[0]
                img = os.path.join(IMAGES_DIR, f"{r['gen_id']}.png")
                if os.path.exists(img):
                    st.image(img, width="stretch")
                st.markdown(r["lesson_text"])
                c = cdf[cdf["gen_id"] == r["gen_id"]]
                if not c.empty:
                    st.markdown("**Key concepts:** " + ", ".join(json.loads(c.iloc[0]["key_concepts"])))
                if master is not None:
                    m = master[master["gen_id"] == r["gen_id"]]
                    if not m.empty:
                        m = m.iloc[0]
                        s = st.columns(4)
                        s[0].metric("Words", int(m["word_count"]) if pd.notna(m["word_count"]) else "-")
                        s[1].metric("FK grade", m["fk_grade"] if pd.notna(m["fk_grade"]) else "-")
                        s[2].metric("Clarity", m["clarity"] if pd.notna(m["clarity"]) else "-")
                        s[3].metric("CLIP (concepts)", m["clip_concepts"] if pd.notna(m["clip_concepts"]) else "-")
                st.caption(f"ID: {r['gen_id']} · model: {r['model_version']}")

# ---------- Tab 3: evaluation results ----------
with tab_results:
    tpath = os.path.join(RESULTS, "wilcoxon_tests.csv")
    if not os.path.exists(tpath):
        st.info("Results appear here after the analysis cell (A1) has been run on the real ratings.")
    else:
        tests = pd.read_csv(tpath)
        lvl = st.radio("Level", ["All", "Beginner", "Intermediate"], horizontal=True)
        show = tests[tests["level"] == lvl][["metric", "n_pairs", "mean_A", "mean_B", "diff_B_minus_A", "p", "p_holm"]]
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Paired Wilcoxon signed-rank test (B vs A on the same topic and level); "
                   "p_holm is corrected for the number of tests. Report p_holm.")
        ppath = os.path.join(RESULTS, "proportions.csv")
        if os.path.exists(ppath):
            st.markdown("**Proportions (%)**")
            st.dataframe(pd.read_csv(ppath), hide_index=True, width="stretch")
        figs = sorted(glob.glob(os.path.join(RESULTS, "figures", "*.png")))
        for i in range(0, len(figs), 2):
            fc = st.columns(2)
            for col, f in zip(fc, figs[i:i + 2]):
                col.image(f, width="stretch")

# ---------- Tab 4: method ----------
with tab_about:
    st.markdown("""
**Pipeline:** topic + level → Gemini lesson (Prompt A or B) → key-concept + visual-scene extraction
(Gemini Flash Lite) → SDXL illustration (text-free visual metaphor) → illustrated micro-lesson.

**Fair comparison:** same model, seed, word limit, topic, level and image settings for A and B;
only the teaching structure in the prompt differs. Prompts were frozen after a pilot (SHA-256 fingerprint).

**Evaluation:** factual accuracy (claims checked against MIT OCW 6.0001), Flesch–Kincaid grade,
1–5 human rubric (clarity, relevance, pedagogical alignment), CLIP Score, 1–5 image rubric.

**Limits:** CLIP Score measures text–image similarity, not correctness, and ignores relations and counts;
diffusion models cannot draw labelled diagrams; ratings by the two authors (consensus, blinded); free-tier quotas.
""")
    with st.expander("Prompt A (Direct) - exact text"):
        st.code(P["prompt_A"], language=None)
    with st.expander("Prompt B (Structured pedagogical) - exact text"):
        st.code(P["prompt_B"], language=None)
    st.caption(f"Prompt fingerprint: {P['sha256']}")

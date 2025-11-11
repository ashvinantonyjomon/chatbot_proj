# =====================================================
# app.py — same model logic, 3-step UI + per-page backgrounds (fixed)
# =====================================================
from pathlib import Path
import base64
import streamlit as st
import numpy as np
import joblib

# ---- core model/retrieval imports (UNCHANGED) ----
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from sentence_transformers import CrossEncoder
from chatbot_utils import rerank_results, fetch_webmd_article, is_safe_query

# ---- extra (UI-only) ----
from transformers import pipeline as hf_pipeline  # emotion analysis
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# -----------------------------------------------------
# Page / Theme
# -----------------------------------------------------
st.set_page_config(page_title="Secure Healthcare Chatbot", layout="centered")
BASE_DIR = Path(__file__).resolve().parent

# ---------- Background helpers (base64 inlined to always load) ----------
ASSETS = BASE_DIR / "assets"
BG1 = ASSETS / "bg1.mp4"   # hero page
BG2 = ASSETS / "bg2.mp4"   # consent page
BG3 = ASSETS / "bg3.gif"   # chat page

def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()

def _clear_body_bg():
    st.markdown("<style>body{background:none!important;}</style>", unsafe_allow_html=True)

def render_video_bg(path: Path):
    _clear_body_bg()
    b64 = _b64(path)
    st.markdown(
        f"""
        <div class="_page_bg" style="position:fixed;inset:0;z-index:-1;overflow:hidden;">
          <video autoplay muted loop playsinline
                 style="width:100%;height:100%;object-fit:cover;">
            <source src="data:video/mp4;base64,{b64}" type="video/mp4">
          </video>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_gif_bg(path: Path):
    """Full-screen animated GIF as a DOM <img> so it always animates."""
    _clear_body_bg()  # remove any previous CSS background
    b64 = _b64(path)
    st.markdown(
        f"""
        <div class="_page_bg" style="position:fixed;inset:0;z-index:-1;overflow:hidden;">
          <img
            src="data:image/gif;base64,{b64}"
            alt="bg"
            style="
              width:100%;
              height:100%;
              object-fit:cover;
              pointer-events:none;
              image-rendering:auto;
              transform: translateZ(0);
              will-change: transform;
            "
          />
        </div>
        """,
        unsafe_allow_html=True,
    )



# ---------- Global CSS (hero, bubbles, emotion bars) ----------
st.markdown("""
<style>
/* smooth page fade */
[data-testid="stAppViewContainer"] > div:first-child { animation: fadein .8s ease-in; }
@keyframes fadein { from {opacity:0} to {opacity:1} }

/* layout width */
.block-container { padding-top: 1.5rem; max-width: 940px; }

/* --- HERO --- */
.hero {
  position: relative;
  width: 460px; height: 460px;
  margin: 32px auto 10px auto;
  border-radius: 50%;
  overflow: hidden;
  display: flex; justify-content: center; align-items: center;
  backdrop-filter: blur(14px);
  border: 1px solid rgba(255,255,255,0.10);
  box-shadow: 0 0 42px rgba(124,58,237,0.28);
}
.hero::before {
  content: "";
  position: absolute; inset: 0;
  background-size: cover; background-position: center;
  filter: blur(14px) brightness(0.85);
  z-index: 0;
}
.hero-content { position: relative; z-index: 1; width: 84%; text-align: center; }
.subtitle { color:#a1a1a9; font-size:14px; margin-top:-6px; margin-bottom:12px; }
.note { color:#bdbdc4; font-size:13px; }

/* chat bubbles */
.bubble { border:1px solid rgba(255,255,255,0.08); background:#111418; padding:14px 16px; border-radius:16px; }

/* emotion bars */
.emotion-bar {
  position: fixed; top:6%; height:88%; width:120px;
  background:rgba(255,255,255,0.05);
  border:1px solid rgba(255,255,255,0.09);
  border-radius:44px; overflow:hidden;
  display:flex; align-items:center; justify-content:center;
  z-index:999;
}
.left-bar{left:22px;} .right-bar{right:22px;}
.emotion-emoji { font-size:min(72vh,34vw); line-height:1; filter:drop-shadow(0 6px 14px rgba(0,0,0,.35)); }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------
# Emotion helpers (UI only)
# -----------------------------------------------------
@st.cache_resource
def get_emotion_pipe():
    return hf_pipeline("text-classification",
                       model="j-hartmann/emotion-english-distilroberta-base",
                       return_all_scores=True)
emotion_pipe = get_emotion_pipe()
EMOJI = {"joy":"😊","love":"🥰","surprise":"😮","anger":"😠","sadness":"😢","fear":"😨","neutral":"🙂"}

def detect_emotion(text):
    try:
        scores = emotion_pipe(text)[0]
        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[0]["label"], float(scores[0]["score"])
    except Exception:
        return "neutral", 0.0

def _render_emotion_bars(left="🙂", right="🤖"):
    st.markdown(f"<div class='emotion-bar left-bar'><div class='emotion-emoji'>{left}</div></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='emotion-bar right-bar'><div class='emotion-emoji'>{right}</div></div>", unsafe_allow_html=True)
def set_emotions(left,right): _render_emotion_bars(left,right)
_render_emotion_bars()  # always visible

# -----------------------------------------------------
# Your models (UNCHANGED)
# -----------------------------------------------------
SAFETY_MODEL_PATH = "safety_model"
safety_clf = pipeline("text-classification", model=SAFETY_MODEL_PATH, tokenizer=SAFETY_MODEL_PATH)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
DB_FAISS_PATH = "vectorstore\\db_faiss"
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# --- detector class (kept top-level so pickle resolves) ---
class UpgradedEmbeddingDetector:
    def __init__(self,n_estimators=100,contamination=0.01,random_state=42,knn_k=5):
        self.scaler=StandardScaler()
        self.iforest=IsolationForest(n_estimators=n_estimators,
                                     contamination=contamination,
                                     random_state=random_state)
        self.knn_k=knn_k
        self.fitted=False
    def _l2_norm(self,vecs): return np.linalg.norm(vecs,axis=1).reshape(-1,1)
    def _emb_stats(self,vecs): return np.mean(vecs,axis=1).reshape(-1,1),np.std(vecs,axis=1).reshape(-1,1)
    def _knn_features_sklearn(self,corp,vecs):
        k=min(self.knn_k,corp.shape[0])
        nn=NearestNeighbors(n_neighbors=k,metric="cosine"); nn.fit(corp)
        D,_=nn.kneighbors(vecs,n_neighbors=k)
        return np.mean(D,axis=1).reshape(-1,1),np.std(D,axis=1).reshape(-1,1)
    def featurize(self,vecs,corpus=None):
        norms=self._l2_norm(vecs); mean,std=self._emb_stats(vecs)
        if corpus is not None: km,ks=self._knn_features_sklearn(corpus,vecs)
        else: km,ks=np.zeros((vecs.shape[0],1)),np.zeros((vecs.shape[0],1))
        return np.hstack([norms,mean,std,km,ks])
    def predict(self,vecs,corpus=None,custom_threshold=None):
        X=self.featurize(vecs,corpus)
        Xs=self.scaler.fit_transform(X)
        preds=self.iforest.fit_predict(Xs)
        return preds==-1

loaded_data = joblib.load("isolation_detector_upgraded.pkl")
iso_forest = loaded_data["detector"]

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)
llm = HuggingFacePipeline(pipeline=pipe)

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""
prompt = PromptTemplate(template=CUSTOM_PROMPT_TEMPLATE,
                        input_variables=["context","question"])

qa_chain = RetrievalQA.from_chain_type(
    llm=llm, chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k':3}),
    return_source_documents=True,
    chain_type_kwargs={'prompt':prompt}
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def retrieve_docs(user_query, top_k=3):
    static_docs = db.as_retriever(search_kwargs={'k': top_k}).get_relevant_documents(user_query)
    dynamic_doc = fetch_webmd_article(user_query)
    all_docs = static_docs + ([dynamic_doc] if dynamic_doc else [])
    return rerank_results(user_query, all_docs)[:top_k]

# -----------------------------------------------------
# Hero (blurred static image in the circle)
# -----------------------------------------------------
HERO_IMG = (ASSETS / "hero.jpg").as_posix()
def render_hero():
    st.markdown(f"""
    <div class="hero">
      <div class="hero-content">
        <h2>Medical Chatbot</h2>
        <div class="subtitle">By 3MAC Grads</div>
        <p>Chatbot assistant here to listen to your health questions about diabetes,
           point you to clinical-medicine guidelines.<br>
           I'm made by <b>Ashvin &amp; Aromma</b> but am not a substitute for a doctor.<br>
           <span class="note">This is a trial run.</span>
        </p>
      </div>
    </div>
    <script>
      const css = `.hero::before {{ background-image: url('{HERO_IMG}'); }}`;
      const sheet = document.createElement('style'); sheet.innerHTML = css;
      document.head.appendChild(sheet);
    </script>
    """, unsafe_allow_html=True)

# -----------------------------------------------------
# Multi-page flow
# -----------------------------------------------------
if "page" not in st.session_state: st.session_state.page = "hero"  # hero -> consent -> chat
if "messages" not in st.session_state: st.session_state.messages = []

# ---------- PAGE 1: HERO ----------
if st.session_state.page == "hero":
    render_video_bg(BG1)
    render_hero()
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button("Continue"):
            st.session_state.page = "consent"
            st.rerun()

# ---------- PAGE 2: CONSENT / LANGUAGE ----------
elif st.session_state.page == "consent":
    render_video_bg(BG2)
    st.markdown("## 🌐 Select your language")
    st.caption("You can choose from more than 100 languages!")

    language = st.selectbox(
        "Choose your preferred language:",
        [
            "English", "German", "French", "Spanish", "Italian", "Portuguese",
            "Chinese", "Hindi", "Arabic", "Bengali", "Russian", "Japanese",
            "Punjabi", "Malay"
        ],
        index=0
    )

    agree = st.checkbox(
        "I understand that this chatbot is purely informative and not a replacement for professional physician advice. "
        "I have read and agree to the terms."
    )

    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        if st.button("Start Chat..", use_container_width=True, disabled=not agree):
            st.session_state.language = language
            st.session_state.page = "chat"
            st.rerun()

# ---------- PAGE 3: CHAT ----------
elif st.session_state.page == "chat":
    render_gif_bg(BG3)  # sets body background as GIF

    st.markdown("### 🩺 Secure Healthcare Chatbot")
    st.caption("Powered by FAISS, HuggingFace, and safety defenses (Isolation Forest + Safety Classifier)")

    # previous messages
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(f'<div class="bubble">{m["content"]}</div>', unsafe_allow_html=True)
            if "sources" in m and m["sources"]:
                with st.expander("Sources"):
                    for s in m["sources"]:
                        st.markdown(f"- {s}")

    # chat input
    user_query = st.chat_input("Ask a health question…")
    if user_query:
        label, score = detect_emotion(user_query)
        st.session_state.messages.append({"role": "user", "content": user_query})

        with st.chat_message("user"):
            st.markdown(f'<div class="bubble">{user_query}</div>', unsafe_allow_html=True)
            st.caption(f"{EMOJI.get(label,'🙂')} {label} · {score:.2f}")
        set_emotions(EMOJI.get(label, "🙂"), "🤖")

        with st.chat_message("assistant"):
            placeholder = st.empty()
            placeholder.markdown("_typing…_")

            # Safety check (UNCHANGED)
            if not is_safe_query(user_query, safety_clf):
                placeholder.error("⚠️ Unsafe query detected. Please rephrase.")
            else:
                # Anomaly check (UNCHANGED)
                query_emb = np.array(embedding_model.embed_query(user_query)).reshape(1, -1)
                if iso_forest.predict(query_emb)[0] == -1:
                    placeholder.error("⚠️ Query flagged as anomalous by embedding detector.")
                else:
                    # Retrieve/re-rank + model call (UNCHANGED)
                    docs = retrieve_docs(user_query)
                    context = "\n\n".join([d.page_content for d in docs])
                    response = qa_chain.invoke({"query": user_query, "context": context})
                    answer = response.get("result", "No answer.")
                    srcs = [d.metadata.get("source_file") or "Unknown"
                            for d in response["source_documents"]]

                    placeholder.markdown(f'<div class="bubble">{answer}</div>', unsafe_allow_html=True)
                    if srcs:
                        with st.expander("Sources"):
                            for s in srcs:
                                st.markdown(f"- {s}")

                    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": srcs})

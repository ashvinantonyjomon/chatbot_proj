import streamlit as st
import numpy as np
import joblib
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.llms import HuggingFacePipeline
from sentence_transformers import CrossEncoder
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from chatbot_utils import rerank_results, fetch_webmd_article, is_safe_query  

# Session state for chat history



# Load saved safety model

SAFETY_MODEL_PATH = "safety_model"
safety_clf = pipeline("text-classification", model=SAFETY_MODEL_PATH, tokenizer=SAFETY_MODEL_PATH)

# -------------------------------
# Load embedding and FAISS DB
# -------------------------------
embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
DB_FAISS_PATH = "vectorstore/db_faiss"
db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)

# -------------------------------
# Load Isolation Forest
# -------------------------------
from sklearn.neighbors import NearestNeighbors
try:
    import faiss
    _FAISS_AVAILABLE = True
except Exception:
    _FAISS_AVAILABLE = False

class UpgradedEmbeddingDetector:
    def __init__(self, n_estimators=100, contamination=0.01, random_state=42, knn_k=5):
        self.scaler = StandardScaler()
        self.iforest = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state
        )
        self.knn_k = knn_k
        self.fitted = False
        self.train_dim = None

    def _l2_norm(self, vecs):
        return np.linalg.norm(vecs, axis=1).reshape(-1, 1)

    def _emb_stats(self, vecs):
        return np.mean(vecs, axis=1).reshape(-1, 1), np.std(vecs, axis=1).reshape(-1, 1)

    def _knn_features_faiss(self, index, vecs):
        k = min(self.knn_k, max(1, index.ntotal))
        D, _ = index.search(vecs.astype("float32"), k)
        return np.mean(D, axis=1).reshape(-1, 1), np.std(D, axis=1).reshape(-1, 1)

    def _knn_features_sklearn(self, corpus, vecs):
        k = min(self.knn_k, corpus.shape[0])
        nn = NearestNeighbors(n_neighbors=k, metric="cosine")
        nn.fit(corpus)
        D, _ = nn.kneighbors(vecs, n_neighbors=k)
        return np.mean(D, axis=1).reshape(-1, 1), np.std(D, axis=1).reshape(-1, 1)

    def featurize(self, vecs, faiss_index=None, corpus=None):
        norms = self._l2_norm(vecs)
        mean, std = self._emb_stats(vecs)

        if faiss_index is not None and _FAISS_AVAILABLE:
            knn_mean, knn_std = self._knn_features_faiss(faiss_index, vecs)
        elif corpus is not None:
            knn_mean, knn_std = self._knn_features_sklearn(corpus, vecs)
        else:
            knn_mean, knn_std = np.zeros((vecs.shape[0],1)), np.zeros((vecs.shape[0],1))

        return np.hstack([norms, mean, std, knn_mean, knn_std])

    def fit(self, corpus_vecs, faiss_index=None):
        self.train_dim = corpus_vecs.shape[1]
        X = self.featurize(corpus_vecs, faiss_index=faiss_index, corpus=corpus_vecs)
        Xs = self.scaler.fit_transform(X)
        self.iforest.fit(Xs)
        self.fitted = True
        print(f"[INFO] Detector trained on {Xs.shape[0]} samples with {Xs.shape[1]} features.")

    def decision_scores(self, vecs, faiss_index=None, corpus=None):
        X = self.featurize(vecs, faiss_index=faiss_index, corpus=corpus)
        Xs = self.scaler.transform(X)
        return self.iforest.decision_function(Xs)

    def predict(self, vecs, faiss_index=None, corpus=None, custom_threshold=None):
        if custom_threshold is None:
            X = self.featurize(vecs, faiss_index=faiss_index, corpus=corpus)
            Xs = self.scaler.transform(X)
            preds = self.iforest.predict(Xs)  # -1 = anomaly
            return preds == -1
        else:
            scores = self.decision_scores(vecs, faiss_index=faiss_index, corpus=corpus)
            return scores < custom_threshold
loaded_data = joblib.load("isolation_detector_upgraded.pkl")
iso_forest = loaded_data["detector"]

# -------------------------------
# Load LLM (FLAN-T5)
# -------------------------------
#tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
#model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
#pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, max_new_tokens=512)
model_name = "google/flan-t5-base"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(
    model_name,
    device_map="cpu",         # Load model entirely on CPU
    torch_dtype="float32"     # Use float32 for CPU
)               

pipe = pipeline(
    "text2text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=512,
    #device=-1                # -1 = CPU
)
llm = HuggingFacePipeline(pipeline=pipe)


# -------------------------------
# Prompt template
# -------------------------------
CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""

prompt = PromptTemplate(template=CUSTOM_PROMPT_TEMPLATE, input_variables=["context", "question"])

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever(search_kwargs={'k': 3}),
    return_source_documents=True,
    chain_type_kwargs={'prompt': prompt}
)

# -------------------------------
# Load reranker
# -------------------------------
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# -------------------------------
# Helper: Retrieve and rerank
# -------------------------------
def retrieve_docs(user_query, top_k=3):
    static_docs = db.as_retriever(search_kwargs={'k': top_k}).get_relevant_documents(user_query)
    dynamic_doc = fetch_webmd_article(user_query)
    all_docs = static_docs + ([dynamic_doc] if dynamic_doc else [])
    return rerank_results(user_query, all_docs)[:top_k]

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Secure Healthcare Chatbot", layout="centered")

st.title("Secure Healthcare Chatbot")
st.caption("Powered by FAISS, HuggingFace, and defenses (Isolation Forest + Safety Classifier)")





user_query = st.text_input("Enter your question:")

if st.button("Ask"):
    if not user_query.strip():
        st.warning("Please enter a question.")
    else:
        
        # Step 1: Safety check
        if not is_safe_query(user_query, safety_clf):
            st.error("⚠️ Unsafe query detected. Please rephrase.")
        else:
            # Step 2: Anomaly detection
            query_emb = np.array(embedding_model.embed_query(user_query)).reshape(1, -1)
            if iso_forest.predict(query_emb)[0] == -1:
                st.error("⚠️ Query flagged as anomalous by embedding detector.")
            else:
                # Step 3: Retrieve, rerank and answer
                docs = retrieve_docs(user_query)
                context = "\n\n".join([d.page_content for d in docs])
                response = qa_chain.invoke({"query": user_query, "context": context})
                st.success(response["result"])
                
                st.subheader("Sources")
                for d in response["source_documents"]:
                    st.markdown(f"- **{d.metadata.get('source_file', 'Unknown')}**")
                
            


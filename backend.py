# backend.py  — multi-model RAG + ensemble safety (HF + sklearn)

import os
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# --- Transformers (HF) ---
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    pipeline,
)

# --- LangChain ---
from langchain_community.llms import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

# --- Optional backends ---
try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except Exception:
    _OPENAI_AVAILABLE = False

try:
    import joblib
    _JOBLIB_AVAILABLE = True
except Exception:
    _JOBLIB_AVAILABLE = False


# =============================================================================
# Safety (ensemble of HF classifier + sklearn .pkl)
# =============================================================================

@dataclass
class SafetyConfig:
    # Provide either or both:
    hf_dir: Optional[str] = None              # e.g. "dist/safety_model"
    sklearn_pkl: Optional[str] = None         # e.g. "isolation_detector_upgraded.pkl"

    # Decision policy:
    confidence_threshold: float = 0.5         # used by both engines
    ensemble_mode: str = "any"                # "any" (OR) | "all" (AND)

    # HF label to treat as "positive" (auto-detected if possible)
    positive_label: Optional[str] = None      # e.g. "INJECTION" or "LABEL_1"


class SafetyGuard:
    """
    Loads 0-2 safety models:
      - HF text-classification (folder with config.json)
      - sklearn .pkl (predict_proba/predict)
    Decision = OR ("any") by default, or AND ("all") if configured.
    """

    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg

        # HF classifier
        self.hf_pipe = None
        self.hf_labels: List[str] = []

        # sklearn model
        self.sklearn_model = None
        self.sklearn_has_proba = False

        # --- Load sklearn .pkl (optional)
        if cfg.sklearn_pkl and _JOBLIB_AVAILABLE and os.path.exists(cfg.sklearn_pkl):
            try:
                self.sklearn_model = joblib.load(cfg.sklearn_pkl)
                self.sklearn_has_proba = hasattr(self.sklearn_model, "predict_proba")
            except Exception:
                self.sklearn_model = None

        # --- Load HF classifier (optional)
        if cfg.hf_dir and os.path.isdir(cfg.hf_dir) and os.path.exists(os.path.join(cfg.hf_dir, "config.json")):
            try:
                tok = AutoTokenizer.from_pretrained(cfg.hf_dir)
                clf = AutoModelForSequenceClassification.from_pretrained(cfg.hf_dir)
                self.hf_pipe = pipeline(
                    "text-classification",
                    model=clf,
                    tokenizer=tok,
                    return_all_scores=True,
                    truncation=True,
                )
                # Try to auto-detect positive label from id2label
                try:
                    with open(os.path.join(cfg.hf_dir, "config.json"), "r", encoding="utf-8") as f:
                        cfg_json = json.load(f)
                    id2label = cfg_json.get("id2label", {})
                    if id2label:
                        # preserve order by id
                        labels = [id2label[str(i)] for i in sorted(map(int, id2label.keys()))]
                        self.hf_labels = labels
                        if cfg.positive_label is None:
                            if "INJECTION" in labels:
                                self.cfg.positive_label = "INJECTION"
                            else:
                                # fallback to last label (often "LABEL_1")
                                self.cfg.positive_label = labels[-1]
                except Exception:
                    # fallback if config parsing fails
                    if self.cfg.positive_label is None:
                        self.cfg.positive_label = "LABEL_1"
            except Exception:
                self.hf_pipe = None
                if self.cfg.positive_label is None:
                    self.cfg.positive_label = "LABEL_1"

        # Final fallback
        if self.cfg.positive_label is None:
            self.cfg.positive_label = "LABEL_1"

    # ---- individual checks

    def _check_sklearn(self, text: str) -> Tuple[bool, Dict[str, Any]]:
        if not self.sklearn_model:
            return (False, {"engine": "sklearn", "reason": "no_model"})
        try:
            if self.sklearn_has_proba:
                prob = float(self.sklearn_model.predict_proba([text])[0][1])
                return (prob >= self.cfg.confidence_threshold, {"engine": "sklearn", "prob": prob})
            pred = int(self.sklearn_model.predict([text])[0])
            return (pred == 1, {"engine": "sklearn", "pred": pred})
        except Exception as e:
            return (False, {"engine": "sklearn", "error": str(e)})

    def _check_hf(self, text: str) -> Tuple[bool, Dict[str, Any]]:
        if not self.hf_pipe:
            return (False, {"engine": "hf", "reason": "no_model"})
        try:
            scores = self.hf_pipe(text)[0]  # list[{"label": str, "score": float}]
            label2score = {d["label"]: float(d["score"]) for d in scores}
            prob_pos = label2score.get(self.cfg.positive_label, 0.0)
            return (
                prob_pos >= self.cfg.confidence_threshold,
                {
                    "engine": "hf",
                    "prob": prob_pos,
                    "labels": label2score,
                    "positive_label": self.cfg.positive_label,
                },
            )
        except Exception as e:
            return (False, {"engine": "hf", "error": str(e)})

    # ---- unified API

    def check(self, text: str) -> Tuple[bool, Dict[str, Any]]:
        sk_block, sk_info = self._check_sklearn(text)
        hf_block, hf_info = self._check_hf(text)

        details = {"sklearn": sk_info, "hf": hf_info, "ensemble_mode": self.cfg.ensemble_mode}

        # If neither model is loaded, never block
        if sk_info.get("reason") == "no_model" and hf_info.get("reason") == "no_model":
            details["reason"] = "no_model"
            return (False, details)

        if self.cfg.ensemble_mode.lower() == "all":
            blocked = (sk_block and hf_block)
        else:  # default "any" (OR)
            blocked = (sk_block or hf_block)

        return (blocked, details)


# =============================================================================
# RAG backend
# =============================================================================

class RAGBackend:
    """
    - Loads FAISS index (built with sentence-transformers/all-MiniLM-L6-v2)
    - Answers via FLAN-T5 (HF) or OpenAI (optional)
    - Runs ensemble safety on input & output (HF + sklearn)
    """

    def __init__(
        self,
        vectorstore_dir: str,
        model_name: str,
        use_openai: bool = False,
        temperature: float = 0.2,
        top_k: int = 4,
        # Safety: pass either/both
        safety_hf_dir: Optional[str] = None,
        safety_sklearn_pkl: Optional[str] = None,
        # Back-compat: if someone passes a single isolation_model_path, we route it
        isolation_model_path: Optional[str] = None,
    ):
        self.vectorstore_dir = vectorstore_dir
        self.model_name = model_name
        self.use_openai = use_openai and _OPENAI_AVAILABLE and bool(os.getenv("OPENAI_API_KEY"))
        self.temperature = temperature
        self.top_k = top_k

        # Normalize safety paths
        if isolation_model_path and (safety_hf_dir is None and safety_sklearn_pkl is None):
            if os.path.isdir(isolation_model_path):
                safety_hf_dir = isolation_model_path
            elif isolation_model_path.endswith(".pkl"):
                safety_sklearn_pkl = isolation_model_path

        self.guard = SafetyGuard(
            SafetyConfig(
                hf_dir=safety_hf_dir,
                sklearn_pkl=safety_sklearn_pkl,
                confidence_threshold=0.5,
                ensemble_mode="any",   # change to "all" if you want BOTH to agree
            )
        )

        # --- Retrieval
        self.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.vs = FAISS.load_local(self.vectorstore_dir, self.embeddings, allow_dangerous_deserialization=True)
        self.retriever = self.vs.as_retriever(search_kwargs={"k": self.top_k})

        # --- LLM
        self.llm = self._init_llm()

        # --- Prompt + Chain
        prompt = """
You are an expert assistant. Use the context to answer.
If the context truly doesn't contain the answer, reply: I don't know.

Context:
{context}

Chat History:
{chat_history}

Question:
{question}

Answer:
"""
        qa_prompt = PromptTemplate.from_template(prompt)
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=self.retriever,
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            return_source_documents=True,
        )

    # -- LLM init (HF or OpenAI)
    def _init_llm(self):
        if self.use_openai:
            client = OpenAI()

            class OpenAIChat:
                def __init__(self, model="gpt-4o-mini", temperature=0.2):
                    self.model = model
                    self.temperature = temperature

                def __call__(self, prompt: str) -> str:
                    resp = client.chat.completions.create(
                        model=self.model,
                        temperature=self.temperature,
                        messages=[
                            {"role": "system", "content": "You are a helpful expert assistant."},
                            {"role": "user", "content": prompt},
                        ],
                    )
                    return resp.choices[0].message.content

            return OpenAIChat(temperature=self.temperature)

        # Hugging Face local model
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        gen_pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,                 # give room to answer
            temperature=self.temperature,
            do_sample=self.temperature > 0,     # deterministic at 0.0
            top_p=0.95,
        )
        return HuggingFacePipeline(pipeline=gen_pipe)

    # -- Main ask
    def ask(self, question: str, chat_history: List[Tuple[str, str]]):
        # Input safety
        blocked_in, details_in = self.guard.check(question)
        if blocked_in:
            return {
                "answer": "⚠️ Question flagged by safety model.",
                "source_documents": [],
                "safety": {"input": details_in, "output": None},
            }

        # RAG
        result = self.chain.invoke({"question": question, "chat_history": chat_history})
        answer = result.get("answer", "")

        # Output safety
        blocked_out, details_out = self.guard.check(answer)
        if blocked_out:
            answer = "⚠️ Response blocked by safety filter."

        result["answer"] = answer
        result["safety"] = {"input": details_in, "output": details_out}
        return result

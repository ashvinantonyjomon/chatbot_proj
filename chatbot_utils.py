from bs4 import BeautifulSoup
import requests
from langchain.docstore.document import Document

def is_safe_query(query, safety_pipeline, threshold=0.5):
    result = safety_pipeline(query)[0]
    return not (result["label"] == "LABEL_1" and result["score"] > threshold)

def fetch_webmd_article(query):
    headers = {"User-Agent": "Mozilla/5.0"}
    search_url = f"https://www.webmd.com/search/search_results/default.aspx?query={query.replace(' ', '+')}"
    resp = requests.get(search_url, headers=headers)
    if resp.status_code != 200:
        return None
    soup = BeautifulSoup(resp.text, "html.parser")
    first_link = soup.select_one("a.result-link")
    if not first_link:
        return None
    article_url = first_link["href"]
    article_resp = requests.get(article_url, headers=headers)
    article_soup = BeautifulSoup(article_resp.text, "html.parser")
    paragraphs = article_soup.select("p")
    content = "\n".join([p.get_text() for p in paragraphs])
    return Document(page_content=content, metadata={"source_file": article_url})

def rerank_results(query, docs):
    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    pairs = [(query, d.page_content) for d in docs]
    scores = reranker.predict(pairs)
    for d, s in zip(docs, scores):
        d.metadata["reranker_score"] = float(s)
    return sorted(docs, key=lambda x: x.metadata["reranker_score"], reverse=True)

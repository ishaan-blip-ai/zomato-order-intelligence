"""Support-assistant core: triage, retrieval, grounded answers.

All heavy models (Qwen LLM, sentence embedder, cross-encoder, Chroma) are loaded
lazily behind singletons so importing this module is cheap. If the Qwen model
cannot be loaded, a deterministic stub with the same signatures is used instead,
and `llm_is_stub()` reports which path is active (the README states it).

Part E's FastAPI app imports `classify_ticket`, `answer` and the retrievers from
here, so training/offline behaviour and serving behaviour share one code path.
"""
from __future__ import annotations

import json
import os
import re
import numpy as np

HELP_PATH = os.path.join("data", "help_center.json")
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
EMBED_MODEL = "all-MiniLM-L6-v2"
CROSS_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]

_force_stub = os.environ.get("ASSISTANT_STUB", "0") == "1"
_state: dict = {}


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------
def load_docs() -> list[dict]:
    """Help-centre docs with the indexed string '<doc_id>: <text>' per doc."""
    if "docs" not in _state:
        raw = json.load(open(HELP_PATH, encoding="utf-8"))
        for d in raw:
            d["indexed"] = f"{d['doc_id']}: {d['text']}"
            d["category"] = d["doc_id"].split("-")[1]  # letters after ZPOL-
        _state["docs"] = raw
    return _state["docs"]


def tokenize(s: str) -> list[str]:
    """Letter/digit tokeniser so 'ZPOL-GC-04' -> ['zpol','gc','04']."""
    return re.findall(r"[a-z0-9]+", s.lower())


# ---------------------------------------------------------------------------
# model singletons (lazy)
# ---------------------------------------------------------------------------
def embedder():
    if "embedder" not in _state:
        from sentence_transformers import SentenceTransformer
        _state["embedder"] = SentenceTransformer(EMBED_MODEL)
    return _state["embedder"]


def embed(texts, is_query=False):
    """Unit-normalised embeddings for documents or queries (same model)."""
    vecs = embedder().encode(list(texts), normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(vecs, dtype=np.float32)


def cross_encoder():
    if "cross" not in _state:
        try:
            from sentence_transformers import CrossEncoder
            _state["cross"] = CrossEncoder(CROSS_MODEL)
        except Exception:
            _state["cross"] = None
    return _state["cross"]


def llm_is_stub() -> bool:
    _load_llm()
    return _state.get("llm_stub", True)


def _load_llm():
    if "llm_loaded" in _state:
        return
    _state["llm_loaded"] = True
    if _force_stub:
        _state["llm_stub"] = True
        return
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float32)
        model.eval()
        _state["llm_tok"], _state["llm_model"], _state["llm_stub"] = tok, model, False
    except Exception:
        _state["llm_stub"] = True


def generate(prompt: str, max_new_tokens: int = 128) -> str:
    """Greedy generation from the local LLM; empty string in stub mode."""
    _load_llm()
    if _state.get("llm_stub", True):
        return ""
    import torch
    tok, model = _state["llm_tok"], _state["llm_model"]
    msgs = [{"role": "user", "content": prompt}]
    inputs = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                             pad_token_id=tok.eos_token_id)
    new = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(new, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# triage
# ---------------------------------------------------------------------------
def _first_json(text: str):
    """Parse the first complete JSON object, including nested objects."""
    i = text.find("{")
    if i == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
        return obj
    except Exception:
        return None


def _stub_triage(text: str) -> str:
    t = text.lower()
    rules = [
        ("refund", ["refund", "money back", "reimburse"]),
        ("payment_failure", ["deducted", "debited", "charged", "payment failed", "declined", "wallet balance"]),
        ("wrong_item", ["wrong", "different dish", "missing", "someone else"]),
        ("food_quality", ["cold", "stale", "hair", "soggy", "oily", "tasted", "smell"]),
        ("account", ["log in", "delete my account", "phone number", "otp", "address"]),
        ("delivery_delay", ["late", "not reached", "waiting", "delay", "after an hour"]),
    ]
    for label, kws in rules:
        if any(k in t for k in kws):
            return label
    return "delivery_delay"


def classify_ticket(text: str, prompt: str) -> dict:
    """Return {'category', 'valid', 'raw'}; invalid/unparseable outputs flagged."""
    if llm_is_stub():
        return {"category": _stub_triage(text), "valid": True, "raw": "stub"}
    raw = generate(prompt.replace("{ticket}", text), max_new_tokens=24)
    obj = _first_json(raw)
    if obj and obj.get("category") in LABELS:
        return {"category": obj["category"], "valid": True, "raw": raw}
    return {"category": None, "valid": False, "raw": raw}


# ---------------------------------------------------------------------------
# retrieval index (Chroma, cosine, own embeddings)
# ---------------------------------------------------------------------------
def build_index():
    """(Re)build the persisted Chroma collection idempotently. Returns count."""
    import chromadb
    docs = load_docs()
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    vecs = embed([d["indexed"] for d in docs])
    col.add(ids=[d["doc_id"] for d in docs],
            embeddings=[v.tolist() for v in vecs],
            documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    return col.count()


def collection():
    if "col" not in _state:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _state["col"] = client.get_collection(COLLECTION)
    return _state["col"]


def dense_retrieve(query: str, k: int = 10, where: dict | None = None):
    """Return list of (doc_id, similarity) by cosine; similarity = 1 - distance."""
    q = embed([query], is_query=True)[0].tolist()
    res = collection().query(query_embeddings=[q], n_results=k, where=where)
    ids = res["ids"][0]
    sims = [1.0 - d for d in res["distances"][0]]
    return list(zip(ids, sims))


def bm25_retrieve(query: str, k: int = 10):
    if "bm25" not in _state:
        from rank_bm25 import BM25Okapi
        docs = load_docs()
        _state["bm25_ids"] = [d["doc_id"] for d in docs]
        _state["bm25"] = BM25Okapi([tokenize(d["indexed"]) for d in docs])
    scores = _state["bm25"].get_scores(tokenize(query))
    ids = _state["bm25_ids"]
    ranked = sorted([(ids[i], float(scores[i])) for i in range(len(ids)) if scores[i] > 0],
                    key=lambda x: -x[1])
    return ranked[:k]


def hybrid_retrieve(query: str, k: int = 10, rrf_k: int = 60):
    """Reciprocal rank fusion of dense and BM25 top-10 (k=60)."""
    dense = [d for d, _ in dense_retrieve(query, 10)]
    bm = [d for d, _ in bm25_retrieve(query, 10)]
    scores: dict[str, float] = {}
    for rank, d in enumerate(dense):
        scores[d] = scores.get(d, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, d in enumerate(bm):
        scores[d] = scores.get(d, 0.0) + 1.0 / (rrf_k + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))  # tie-break: doc_id
    return ranked[:k]


def rerank(query: str, k: int = 10):
    """Cross-encoder re-ordering of the hybrid top-10. Falls back to hybrid."""
    hybrid = [d for d, _ in hybrid_retrieve(query, 10)]
    ce = cross_encoder()
    if ce is None:
        return [(d, 0.0) for d in hybrid][:k]
    by_id = {d["doc_id"]: d["indexed"] for d in load_docs()}
    scores = ce.predict([(query, by_id[d]) for d in hybrid])
    ranked = sorted(zip(hybrid, [float(s) for s in scores]), key=lambda x: -x[1])
    return ranked[:k]


# ---------------------------------------------------------------------------
# grounded answer with similarity-threshold guard
# ---------------------------------------------------------------------------
def answer(question: str, threshold: float = 0.35, prompt_template: str | None = None) -> dict:
    """Retrieve, apply the dense similarity guard, then generate a grounded answer.

    Returns {'answer', 'refused', 'top_similarity', 'sources'}.
    """
    top_sim = dense_retrieve(question, 1)[0][1]
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "top_similarity": top_sim, "sources": []}

    ranked = rerank(question, 3)
    by_id = {d["doc_id"]: d["text"] for d in load_docs()}
    context = "\n".join(f"{doc_id}: {by_id[doc_id]}" for doc_id, _ in ranked)
    sources = [doc_id for doc_id, _ in ranked]

    if llm_is_stub():
        ans = by_id[sources[0]]  # stub: return the top retrieved policy verbatim
    else:
        if prompt_template is None:
            prompt_template = open(os.path.join("prompts", "rag_answer.txt"), encoding="utf-8").read()
        prompt = prompt_template.replace("{context}", context).replace("{question}", question)
        ans = generate(prompt, max_new_tokens=128) or by_id[sources[0]]
    return {"answer": ans, "refused": False, "top_similarity": top_sim, "sources": sources}

import os
import json
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import faiss
from models.llm import generate_response, generate_qa_response
from utils.prompts import qa_prompt
from models.embed import get_embeddings_batch
from .neo4j_retriever import get_graph as get_neo4j_graph, link_entities_to_neo4j, retrieve_graph_context_neo4j
from .retriever import link_entities_to_graph, retrieve_graph_context
import networkx as nx


def _load_index(index_path: str):
    return faiss.read_index(index_path)


def _load_meta(meta_path: str) -> List[Dict[str, Any]]:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def _search(index, meta, query: str, top_k: int = 15) -> List[Dict[str, Any]]:
    q_embs = get_embeddings_batch([query], "")
    if not q_embs:
        return []
    q = _l2_normalize(np.array(q_embs, dtype=np.float32))
    scores, ids = index.search(q, top_k)
    hits = []
    for idx, score in zip(ids[0].tolist(), scores[0].tolist()):
        if idx == -1:
            continue
        hits.append({"score": float(score), "payload": meta[idx]})
    return hits


def global_qa(query: str, companies_dir: str = "companies") -> Tuple[str, str]:
    """
    Query across all companies using global FAISS indices only (no graph traversal).
    Returns (answer, merged_context).
    """
    base = os.path.join(companies_dir, "_GLOBAL", "faiss")
    triples_idx = os.path.join(base, "triples.index")
    triples_meta = os.path.join(base, "triples_meta.json")
    chunks_idx = os.path.join(base, "chunks.index")
    chunks_meta = os.path.join(base, "chunks_meta.json")
    nodes_idx = os.path.join(base, "nodes.index")
    nodes_meta = os.path.join(base, "nodes_meta.json")

    contexts: List[str] = []

    if os.path.exists(triples_idx) and os.path.exists(triples_meta):
        idx = _load_index(triples_idx)
        meta = _load_meta(triples_meta)
        hits = _search(idx, meta, query, top_k=20)
        for h in hits[:20]:
            t = h["payload"]
            contexts.append(f"[{t.get('company')} triple] ({t.get('subject')}) -> [{t.get('predicate')}] -> ({t.get('object')})")

    if os.path.exists(chunks_idx) and os.path.exists(chunks_meta):
        idx = _load_index(chunks_idx)
        meta = _load_meta(chunks_meta)
        hits = _search(idx, meta, query, top_k=10)
        for h in hits[:10]:
            c = h["payload"]
            text = c.get("text", "").replace("\n", " ")
            if len(text) > 600:
                text = text[:600] + "..."
            contexts.append(f"[{c.get('company')} chunk {c.get('chunk_id')}] {text}")

    if os.path.exists(nodes_idx) and os.path.exists(nodes_meta):
        idx = _load_index(nodes_idx)
        meta = _load_meta(nodes_meta)
        hits = _search(idx, meta, query, top_k=10)
        for h in hits[:10]:
            n = h["payload"]
            contexts.append(f"[{n.get('company')} node] {n.get('node')}")

    merged_context = "\n".join(contexts) if contexts else "No global vector context found."
    try:
        ans = generate_qa_response(qa_prompt.format(context=merged_context, question=query))
    except Exception as e:
        ans = f"Error generating answer: {e}"
    return ans, merged_context


def _infer_top_company_from_context(context_lines: List[str]) -> Optional[str]:
    score: Dict[str, int] = {}
    for line in context_lines:
        # lines are prefixed like: [COMPANY triple] ..., [COMPANY chunk id] ..., [COMPANY node] ...
        if line.startswith("[") and "]" in line:
            tag = line[1:line.find("]")]  # e.g., "APPLE triple"
            parts = tag.split()
            if parts:
                company = parts[0]
                score[company] = score.get(company, 0) + 1
    if not score:
        return None
    return max(score.items(), key=lambda kv: kv[1])[0]


def global_hybrid_qa(
    query: str,
    companies_dir: str = "companies",
    neo4j_bolt: Optional[str] = None,
    neo4j_user: Optional[str] = None,
    neo4j_password: Optional[str] = None,
    neo4j_db: Optional[str] = None,
    allowed_entity_types: Optional[List[str]] = None,
    preferred_rel_types: Optional[List[str]] = None,
) -> Tuple[str, str, Optional[str]]:
    """
    Vector-first global QA:
    1) Search global FAISS indices to gather context and infer most relevant company
    2) Retrieve graph context from that company's KG (Neo4j if available, else GraphML)
    3) Merge contexts and generate answer
    Returns (answer, merged_context, selected_company)
    """
    base = os.path.join(companies_dir, "_GLOBAL", "faiss")
    triples_idx = os.path.join(base, "triples.index")
    triples_meta = os.path.join(base, "triples_meta.json")
    chunks_idx = os.path.join(base, "chunks.index")
    chunks_meta = os.path.join(base, "chunks_meta.json")
    nodes_idx = os.path.join(base, "nodes.index")
    nodes_meta = os.path.join(base, "nodes_meta.json")

    context_lines: List[str] = []

    if os.path.exists(triples_idx) and os.path.exists(triples_meta):
        idx = _load_index(triples_idx)
        meta = _load_meta(triples_meta)
        hits = _search(idx, meta, query, top_k=20)
        for h in hits[:20]:
            t = h["payload"]
            context_lines.append(f"[{t.get('company')} triple] ({t.get('subject')}) -> [{t.get('predicate')}] -> ({t.get('object')})")

    if os.path.exists(chunks_idx) and os.path.exists(chunks_meta):
        idx = _load_index(chunks_idx)
        meta = _load_meta(chunks_meta)
        hits = _search(idx, meta, query, top_k=10)
        for h in hits[:10]:
            c = h["payload"]
            text = c.get("text", "").replace("\n", " ")
            if len(text) > 600:
                text = text[:600] + "..."
            context_lines.append(f"[{c.get('company')} chunk {c.get('chunk_id')}] {text}")

    if os.path.exists(nodes_idx) and os.path.exists(nodes_meta):
        idx = _load_index(nodes_idx)
        meta = _load_meta(nodes_meta)
        hits = _search(idx, meta, query, top_k=10)
        for h in hits[:10]:
            n = h["payload"]
            context_lines.append(f"[{n.get('company')} node] {n.get('node')}")

    selected_company = _infer_top_company_from_context(context_lines)

    # Retrieve company KG context
    graph_context = ""
    if selected_company:
        neo_graph = None
        if neo4j_bolt and neo4j_user and neo4j_password:
            try:
                neo_graph = get_neo4j_graph(neo4j_bolt, neo4j_user, neo4j_password, neo4j_db)
            except Exception:
                neo_graph = None

        if neo_graph is not None:
            linked = link_entities_to_neo4j(query, neo_graph, allowed_types=allowed_entity_types)
            if linked:
                graph_context = retrieve_graph_context_neo4j(neo_graph, linked, depth=2, max_triples=500, prefer_rels=preferred_rel_types)
        else:
            gml = os.path.join(companies_dir, selected_company, "graph_output", "knowledge_graph.graphml")
            if os.path.exists(gml):
                try:
                    G = nx.read_graphml(gml)
                    linked = link_entities_to_graph(query, G)
                    if linked:
                        graph_context = retrieve_graph_context(linked, G, depth=2, max_triples=500)
                except Exception:
                    pass

    merged_context = ("\n".join(context_lines) + ("\n---\n" + graph_context if graph_context else "")).strip()
    if not merged_context:
        merged_context = "No global vector or graph context found."

    try:
        ans = generate_qa_response(qa_prompt.format(context=merged_context, question=query))
    except Exception as e:
        ans = f"Error generating answer: {e}"
    return ans, merged_context, selected_company


import os
import json
from typing import List, Dict, Any
import numpy as np
import faiss
from models.embed import get_embeddings_batch
from models.embeddings import get_embeddings


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def build_global_faiss_indices(companies_dir: str = "companies") -> None:
    """
    Build global FAISS indices across all companies for:
    - triples: concatenated text of S P O, with payload including company
    - chunks: raw chunk texts with company and chunk id
    - nodes: node labels with company
    Outputs to companies/_GLOBAL/faiss/
    """
    global_out = os.path.join(companies_dir, "_GLOBAL", "faiss")
    _ensure_dir(global_out)

    all_triple_texts: List[str] = []
    all_triple_meta: List[Dict[str, Any]] = []
    all_chunk_texts: List[str] = []
    all_chunk_meta: List[Dict[str, Any]] = []
    all_node_texts: List[str] = []
    all_node_meta: List[Dict[str, Any]] = []

    for company in os.listdir(companies_dir):
        comp_dir = os.path.join(companies_dir, company)
        if not os.path.isdir(comp_dir) or company == "_GLOBAL":
            continue

        # Triples
        tpath = os.path.join(comp_dir, "canonical_triples.json")
        if os.path.exists(tpath):
            with open(tpath, "r", encoding="utf-8") as f:
                triples = json.load(f)
            for t in triples:
                txt = f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}".strip()
                if txt:
                    all_triple_texts.append(txt)
                    payload = dict(t)
                    payload["company"] = company
                    all_triple_meta.append(payload)

        # Chunks
        cpath = os.path.join(comp_dir, "source_chunks.json")
        if os.path.exists(cpath):
            with open(cpath, "r", encoding="utf-8") as f:
                chunks = json.load(f)
            for k, v in chunks.items():
                all_chunk_texts.append(v)
                all_chunk_meta.append({"company": company, "chunk_id": k, "text": v})

        # Nodes (from GraphML if exists)
        gpath = os.path.join(comp_dir, "graph_output", "knowledge_graph.graphml")
        if os.path.exists(gpath):
            try:
                import networkx as nx
                G = nx.read_graphml(gpath)
                for n in G.nodes():
                    all_node_texts.append(str(n))
                    all_node_meta.append({"company": company, "node": str(n)})
            except Exception:
                pass

    # Build and save
    def _save_index(texts: List[str], meta: List[Dict[str, Any]], name: str):
        if not texts:
            return
        
        # Use batch processing for efficiency
        try:
            print(f"🔄 Processing {len(texts)} {name} texts in batch...")
            embs = get_embeddings(texts)  # Batch processing
            
            if embs is None or embs.shape[0] == 0:
                return
            embs = _l2_normalize(np.array(embs, dtype=np.float32))
            print(f"✅ Generated {embs.shape[0]} {name} embeddings with {embs.shape[1]} dimensions")
        except Exception as e:
            print(f"Error with new embeddings, falling back to old system: {e}")
            # Fallback to old system
            embs_list = get_embeddings_batch(texts, "")
            if not embs_list:
                return
            embs = _l2_normalize(np.array(embs_list, dtype=np.float32))
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        faiss.write_index(index, os.path.join(global_out, f"{name}.index"))
        with open(os.path.join(global_out, f"{name}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

    _save_index(all_triple_texts, all_triple_meta, "triples")
    _save_index(all_chunk_texts, all_chunk_meta, "chunks")
    _save_index(all_node_texts, all_node_meta, "nodes")


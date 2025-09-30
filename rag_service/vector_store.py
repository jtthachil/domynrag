import os
import json
from typing import List, Dict, Tuple, Any
import numpy as np
import faiss
from models.embed import get_embeddings_batch


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    return vectors / norms


def _save_index(index: faiss.Index, index_path: str) -> None:
    faiss.write_index(index, index_path)


def _load_index(index_path: str) -> faiss.Index:
    return faiss.read_index(index_path)


def _save_metadata(metadata: List[Dict[str, Any]], meta_path: str) -> None:
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


def _load_metadata(meta_path: str) -> List[Dict[str, Any]]:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_faiss_ip_index(embeddings: np.ndarray) -> faiss.Index:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def _texts_to_embeddings(texts: List[str]) -> np.ndarray:
    try:
        # Use batch processing for efficiency
        from models.embeddings import get_embeddings
        print(f"🔄 Processing {len(texts)} texts in batch...")
        
        # Process all texts in one batch call
        embeddings = get_embeddings(texts)  # This handles batching internally
        
        if embeddings is None or embeddings.shape[0] == 0:
            # Get the correct dimension from the embedding generator
            from models.embeddings import get_embedding_generator
            try:
                generator = get_embedding_generator()
                dim = generator.get_embedding_dimension()
            except:
                dim = 384  # fallback
            return np.zeros((0, dim), dtype=np.float32)
        
        # Convert to float32 and normalize
        embeddings = np.array(embeddings, dtype=np.float32)
        embeddings = _l2_normalize(embeddings)
        print(f"✅ Generated {embeddings.shape[0]} embeddings with {embeddings.shape[1]} dimensions")
        return embeddings
    except Exception as e:
        print(f"Error in _texts_to_embeddings: {e}")
        # Fallback to old system for backward compatibility
        from models.embed import get_embeddings_batch
        embeddings_list = get_embeddings_batch(texts, "")
        if not embeddings_list:
            return np.zeros((0, 384), dtype=np.float32)  # old default dim fallback
        embeddings = np.array(embeddings_list, dtype=np.float32)
        embeddings = _l2_normalize(embeddings)
        return embeddings


def build_company_faiss_indices(company_name: str, companies_dir: str = "companies") -> Dict[str, Dict[str, str]]:
    """
    Build FAISS indices for a company for the following collections:
    - triples: canonical_triples.json as concatenated text "subject predicate object"
    - chunks: source_chunks.json values
    - nodes: graph node labels from GraphML

    Returns a dict with index and metadata file paths.
    """
    base_dir = os.path.join(companies_dir, company_name)
    output_dir = os.path.join(base_dir, "faiss")
    _ensure_dir(output_dir)

    artifacts: Dict[str, Dict[str, str]] = {}

    # Triples
    triples_path = os.path.join(base_dir, "canonical_triples.json")
    if os.path.exists(triples_path):
        with open(triples_path, "r", encoding="utf-8") as f:
            triples = json.load(f)
        triple_texts = [
            f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}".strip()
            for t in triples
        ]
        triple_meta = triples  # keep full triple dict for provenance
        if triple_texts:
            embs = _texts_to_embeddings(triple_texts)
            if embs.shape[0] > 0:
                index = _build_faiss_ip_index(embs)
                index_path = os.path.join(output_dir, "triples.index")
                meta_path = os.path.join(output_dir, "triples_meta.json")
                _save_index(index, index_path)
                _save_metadata(triple_meta, meta_path)
                artifacts["triples"] = {"index": index_path, "meta": meta_path}

    # Chunks
    chunks_path = os.path.join(base_dir, "source_chunks.json")
    if os.path.exists(chunks_path):
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        # chunks is dict of {idx: text}
        # Handle both integer and string keys
        try:
            # Try to sort as integers (old format)
            sorted_items = sorted(((int(k), v) for k, v in chunks.items()), key=lambda x: x[0])
            chunk_texts = [v for _, v in sorted_items]
            chunk_meta = [
                {"chunk_id": str(k), "text": v} for k, v in sorted_items
            ]
        except ValueError:
            # Handle string keys (new format with PDF names)
            sorted_items = sorted(chunks.items(), key=lambda x: x[0])
            chunk_texts = [v for _, v in sorted_items]
            chunk_meta = [
                {"chunk_id": k, "text": v} for k, v in sorted_items
            ]
        if chunk_texts:
            embs = _texts_to_embeddings(chunk_texts)
            if embs.shape[0] > 0:
                index = _build_faiss_ip_index(embs)
                index_path = os.path.join(output_dir, "chunks.index")
                meta_path = os.path.join(output_dir, "chunks_meta.json")
                _save_index(index, index_path)
                _save_metadata(chunk_meta, meta_path)
                artifacts["chunks"] = {"index": index_path, "meta": meta_path}

    # Nodes (optional)
    graphml_path = os.path.join(base_dir, "graph_output", "knowledge_graph.graphml")
    try:
        import networkx as nx
        if os.path.exists(graphml_path):
            G = nx.read_graphml(graphml_path)
            node_labels = [str(n) for n in G.nodes()]
            node_meta = [{"node": n} for n in node_labels]
            if node_labels:
                embs = _texts_to_embeddings(node_labels)
                if embs.shape[0] > 0:
                    index = _build_faiss_ip_index(embs)
                    index_path = os.path.join(output_dir, "nodes.index")
                    meta_path = os.path.join(output_dir, "nodes_meta.json")
                    _save_index(index, index_path)
                    _save_metadata(node_meta, meta_path)
                    artifacts["nodes"] = {"index": index_path, "meta": meta_path}
    except Exception:
        pass

    return artifacts


def _search_index_single(index_path: str, meta_path: str, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return []
    
    try:
        index = _load_index(index_path)
        metadata = _load_metadata(meta_path)
        q_emb = _texts_to_embeddings([query])
        if q_emb.shape[0] == 0:
            return []
        
        # Check for dimension mismatch
        if q_emb.shape[1] != index.d:
            print(f"⚠️  Dimension mismatch detected!")
            print(f"   Query embedding: {q_emb.shape[1]} dimensions")
            print(f"   FAISS index: {index.d} dimensions")
            print(f"   This likely means FAISS indices were built with a different embedding model.")
            print(f"   Please rebuild the FAISS indices using: python -m scripts.vector_only_index")
            return []
        
        scores, ids = index.search(q_emb, top_k)
        hits: List[Dict[str, Any]] = []
        for idx, score in zip(ids[0].tolist(), scores[0].tolist()):
            if idx == -1:
                continue
            payload = metadata[idx]
            hits.append({"score": float(score), "payload": payload})
        return hits
        
    except Exception as e:
        print(f"Error in _search_index_single: {e}")
        if "assert d == self.d" in str(e) or "AssertionError" in str(e):
            print(f"🔧 SOLUTION: Dimension mismatch detected in FAISS index: {index_path}")
            print(f"   The embedding model has changed. Please rebuild FAISS indices:")
            print(f"   python -m scripts.vector_only_index")
        return []


def hybrid_vector_search(company_name: str, query: str, top_k: int = 10, companies_dir: str = "companies") -> Dict[str, List[Dict[str, Any]]]:
    base_dir = os.path.join(companies_dir, company_name, "faiss")
    results: Dict[str, List[Dict[str, Any]]] = {}
    # Search triples
    trip_idx = os.path.join(base_dir, "triples.index")
    trip_meta = os.path.join(base_dir, "triples_meta.json")
    results["triples"] = _search_index_single(trip_idx, trip_meta, query, top_k) if os.path.exists(trip_idx) else []

    # Search chunks
    chk_idx = os.path.join(base_dir, "chunks.index")
    chk_meta = os.path.join(base_dir, "chunks_meta.json")
    results["chunks"] = _search_index_single(chk_idx, chk_meta, query, top_k) if os.path.exists(chk_idx) else []

    # Search nodes
    nod_idx = os.path.join(base_dir, "nodes.index")
    nod_meta = os.path.join(base_dir, "nodes_meta.json")
    results["nodes"] = _search_index_single(nod_idx, nod_meta, query, top_k) if os.path.exists(nod_idx) else []

    return results


def format_vector_context(vector_results: Dict[str, List[Dict[str, Any]]], max_items: int = 20) -> str:
    lines: List[str] = []
    # Triples
    for hit in vector_results.get("triples", [])[:max_items]:
        t = hit["payload"]
        lines.append(f"({t.get('subject')}) -> [{t.get('predicate')}] -> ({t.get('object')})")
    # Chunks
    for hit in vector_results.get("chunks", [])[:max_items]:
        c = hit["payload"]
        text = c.get("text", "").strip().replace("\n", " ")
        if len(text) > 600:
            text = text[:600] + "..."
        lines.append(f"[Chunk {c.get('chunk_id')}]: {text}")
    # Nodes
    for hit in vector_results.get("nodes", [])[:max_items]:
        n = hit["payload"]
        lines.append(f"[Node]: {n.get('node')}")

    return "\n".join(lines)


from typing import Tuple, Optional, List
import os
import networkx as nx
from models.llm import generate_response, generate_qa_response
from utils.prompts import qa_prompt
from .retriever import link_entities_to_graph, retrieve_graph_context
from .vector_store import hybrid_vector_search, format_vector_context
from .neo4j_retriever import get_graph as get_neo4j_graph, link_entities_to_neo4j, retrieve_graph_context_neo4j


def agentic_graph_rag(
    question: str,
    company_name: str,
    companies_dir: str = "companies",
    neo4j_bolt: Optional[str] = None,
    neo4j_user: Optional[str] = None,
    neo4j_password: Optional[str] = None,
    neo4j_db: Optional[str] = None,
    allowed_entity_types: Optional[List[str]] = None,
    preferred_rel_types: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    Agentic hybrid RAG combining vector search and graph traversal with a simple controller:
    1) Try entity linking → graph neighborhood context.
    2) Run FAISS vector search over triples/chunks/nodes.
    3) Merge contexts and ask LLM.
    Fallbacks if any stage yields no context.
    """
    contexts = []

    # Option A: Neo4j live graph
    neo_graph = None
    if neo4j_bolt and neo4j_user and neo4j_password:
        try:
            neo_graph = get_neo4j_graph(neo4j_bolt, neo4j_user, neo4j_password, neo4j_db)
        except Exception:
            neo_graph = None

    # Option B: Local GraphML
    graph_path = os.path.join(companies_dir, company_name, "graph_output", "knowledge_graph.graphml")
    G = None
    if not neo_graph and os.path.exists(graph_path):
        try:
            G = nx.read_graphml(graph_path)
        except Exception:
            G = None

    # 1) Graph entity linking + 3-hop neighborhood
    if neo_graph is not None:
        linked_nodes = link_entities_to_neo4j(question, neo_graph, allowed_types=allowed_entity_types)
        if linked_nodes:
            graph_ctx = retrieve_graph_context_neo4j(neo_graph, linked_nodes, depth=3, max_triples=500, prefer_rels=preferred_rel_types)
            if graph_ctx:
                contexts.append(graph_ctx)
    elif G is not None and G.number_of_nodes() > 0:
        linked_nodes = link_entities_to_graph(question, G)
        if linked_nodes:
            graph_ctx = retrieve_graph_context(linked_nodes, G, depth=2, max_triples=500)
            if graph_ctx:
                contexts.append(graph_ctx)

    # 2) Vector search (FAISS) over triples, chunks, nodes
    vec_results = hybrid_vector_search(company_name, question, top_k=15, companies_dir=companies_dir)
    vec_ctx = format_vector_context(vec_results, max_items=30)
    if vec_ctx:
        contexts.append(vec_ctx)

    # 3) Merge contexts
    if not contexts:
        merged_context = "No graph or vector context found."
    else:
        merged_context = "\n---\n".join(contexts)

    # Ask LLM (Use LLM for high-quality QA)
    try:
        prompt = qa_prompt.format(context=merged_context, question=question)
        answer = generate_qa_response(prompt)  # Use LLM for QA
        return answer, merged_context
    except Exception as e:
        return f"Error generating answer: {e}", merged_context


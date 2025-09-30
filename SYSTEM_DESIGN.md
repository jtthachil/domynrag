# System Design: FinancialDocKG

This document describes the end-to-end architecture for building, querying, exporting, and evaluating a knowledge graph from SEC 10-K PDFs.

## High-level architecture
- Ingestion and chunking: pdfplumber plus table-aware chunking (utils/pdf_splitter.py)
- Extraction: LLM (Gemini) SPO triple extraction (service/triples_generation.py)
- Normalization and deduplication
- Canonicalization: relation and entity canonicalization via embeddings (service/triple_canonicalize.py)
- Graph build: NetworkX, GraphML and PyVis (service/visulization.py)
- Vector index: FAISS over triples, chunks, nodes (rag_service/vector_store.py)
- Agentic RAG: hybrid vector + graph (rag_service/agent.py)
- UI: Streamlit (app.py)
- Export: Neo4j (service/graphdb_export.py)
- Evaluation: triple-level LLM-as-judge and helpers (eval/)

## Data flow
1. PDF to text (pages and tables with markers)
2. Text to chunks (table-aware recursive split)
3. Chunk to triples via LLM with retries and provenance (chunk id)
4. Triples normalized, lemmatized, and deduplicated
5. Predicates to LLM definitions then embeddings then canonical predicate map
6. Entities filtered for digits then embeddings then canonical entity map
7. Final triples to NetworkX graph then GraphML and HTML
8. Build FAISS indices for triples, chunks, nodes
9. UI: visualize, explore, query (hybrid agentic RAG), export to Neo4j

## Components and responsibilities
- utils/pdf_splitter.py: extraction and chunking
- service/triples_generation.py: LLM extraction, normalization and deduplication
- service/triple_canonicalize.py: schema and entity canonicalization using embeddings and cosine similarity
- service/visulization.py: build NetworkX graph, write GraphML, save PyVis HTML
- rag_service/retriever.py: entity linking and two-hop graph context
- rag_service/vector_store.py: build and search FAISS indices (triples, chunks, nodes) and format vector context
- rag_service/agent.py: controller that merges graph neighborhood context and FAISS search results and asks LLM
- service/graphdb_export.py: export NetworkX graph to Neo4j (Entity nodes, relationship type from predicate)
- eval/: triple evaluation and aggregation helpers
- app.py: Streamlit UI for processing, visualization, QA, and export

## Data model
- Triple: {subject, predicate, object, source_chunk}
- Graph: nodes are entities (strings); edges carry predicate label via edge or relation attribute
- Persisted per company under companies/<COMPANY>/

## Indices and persistence
- Files: normalized_triples.json, canonical_triples.json, schema_info.json, source_chunks.json
- Graph: graph_output/knowledge_graph.graphml and knowledge_graph_interactive.html
- Vector: faiss/*.index and faiss/*_meta.json (triples, chunks, nodes)
- Optional DB: Neo4j via Bolt

## Parallelism and robustness
- Thread pool for extraction and schema definitions
- Disk caching of intermediates for resuming and faster iteration
- Retry with exponential backoff for LLM calls

## Agentic RAG strategy
- Graph retrieval: entity linking (LLM plus fuzzy) and two-hop neighborhood expansion
- Vector retrieval: FAISS recall over triples, chunks, and nodes with provenance
- Controller merges contexts and prompts LLM with explicit grounding instructions

## Graph database choice
- Neo4j Community Edition (free) chosen for export due to mature tooling, browser, and ecosystem

## Scalability considerations
- Batch and parallel processing for LLM calls
- FAISS for fast semantic recall
- Optional graph database for large graphs; future extension can query DB directly in retriever

## Security and configuration
- Keys and secrets via environment variables or Streamlit secrets: GOOGLE_API_KEY, GEMINI_MODEL_NAME, DATA_DIR, optional NEO4J_* creds

## Future enhancements
- Answer-level LLM-judge for QA faithfulness and grounding
- Distributed processing (Ray) and streaming for larger corpora
- Ontology alignment for relation types

## Detailed additions

### Goals and non-goals
- Goals: robust, replayable KG pipeline; intuitive UI; hybrid RAG; free graph DB export; evaluation hooks.
- Non-goals: full ontology management; production auth/deployment hardening.

### Component interfaces (selected)
- utils/pdf_splitter.py
  - extract_text_from_pdf(pdf_path) -> str
  - chunk_text_with_tables(text, chunk_size=1536) -> List[str]
- service/triples_generation.py
  - parallel_process_chunks(chunks, prompt, company_name, batch_size, max_workers) -> (triples, failures)
  - normalize_and_deduplicate_triples(triples) -> List[dict]
- service/triple_canonicalize.py
  - parallel_schema_processing(triples, batch_size, max_workers) -> (definitions, failed)
  - canonicalize_schema(triples, definitions, similarity_threshold) -> (triples, rel_map)
  - canonicalize_entities(triples, similarity_threshold) -> (triples, ent_map)
- rag_service/vector_store.py
  - build_company_faiss_indices(company) -> paths
  - hybrid_vector_search(company, query, top_k) -> results
  - format_vector_context(results, max_items) -> str
- rag_service/agent.py
  - agentic_graph_rag(question, company) -> (answer, merged_context)
- service/graphdb_export.py
  - export_networkx_to_neo4j(G, bolt_uri, user, password, database=None)

### Data models (examples)
- Triple
  - {subject: str, predicate: str, object: str, source_chunk: int}
- Schema info
  - {relation_definitions: {rel: def}, relation_mapping: {orig: canon}, entity_mapping: {orig: canon}}

### FAISS design
- Model: SentenceTransformers BGE-small (fallback MiniLM)
- Normalize embeddings (L2) and use IndexFlatIP for cosine via dot product
- Indexes per company: triples, chunks, nodes, each with JSON metadata for provenance

### Neo4j mapping
- Node label: Entity(name UNIQUE)
- Relationship type: uppercase canonical predicate
- Constraint created once; edges merged on export; idempotent for nodes

### Agentic RAG policy
- Link entities in question to graph (LLM+fuzzy) → 2-hop context
- Vector recall from FAISS (triples/chunks/nodes)
- Merge contexts; prompt LLM with grounding; return answer + merged context
- Fallbacks when one source is missing or empty

### Performance
- Parallel chunk extraction and schema definition
- Batch sizes configurable; typical settings: 10 chunks, 200 relations
- Pairwise similarity quadratic but acceptable on 10‑K scale; thresholds prune merges

### Configuration
- GOOGLE_API_KEY required; GEMINI_MODEL_NAME optional
- DATA_DIR default to SEC-10-K-FILTERED; overridable
- Optional NEO4J_* creds for export

### Evaluation
- Triple-level LLM-as-judge with sampling controls; CSV/JSON outputs
- QA helper collects answers for question lists; extend with faithfulness scoring or A/B tests (graph-only vs vector-only vs hybrid)
# System Design: FinancialDocKG (Comprehensive)

This document is a full blueprint for the system that constructs a Knowledge Graph (KG) from SEC 10‑K PDFs, canonicalizes schema and entities, visualizes the graph, enables agentic hybrid RAG (vector + graph) for QA, exports to a free graph database (Neo4j), and supports evaluation.

Contents
- 1. Goals and Scope
- 2. Architecture Overview
- 3. Pipeline Phases (detailed: What/How/Why/Advantages/Examples)
- 4. Data models and Persistence
- 5. Vector Indexing with FAISS
- 6. Agentic Hybrid RAG (Vector + Graph)
- 7. Graph Database (Neo4j) Integration
- 8. Evaluation Strategy (Triples and QA)
- 9. Code Quality, Abstractions, and OOP Design
- 10. Performance, Scalability, and Memory Efficiency
- 11. Configuration and Secrets
- 12. Error Handling and Observability
- 13. Worked Example (Apple 10‑K)
- 14. Comparison to Related Work
- 15. Appendix (Schemas, Layouts, Key Parameters)

---

## 1. Goals and Scope

- Goals
  - Build a robust, reproducible end‑to‑end pipeline from raw 10‑K PDFs to a canonical Knowledge Graph.
  - Provide a Streamlit UI to process documents, visualize the graph, explore triples/schema, and run QA.
  - Implement an agentic hybrid RAG (vector + graph) to generate grounded answers.
  - Export the KG to a free graph database (Neo4j Community Edition).
  - Support evaluation: triple-level (LLM-as-judge) and QA hooks, with room for further metrics.

- Non‑Goals
  - Full ontology management or schema evolution solutions.
  - Multi‑tenant auth, production deployment hardening, or managed cloud infra.

---

## 2. Architecture Overview

Data flow (core modules):
1) PDF ingestion & table-aware text extraction (`utils/pdf_splitter.py`)
2) Table-aware chunking (`utils/pdf_splitter.py`)
3) Triple extraction via LLM (`service/triples_generation.py`)
4) Normalization & deduplication (`service/triples_generation.py`)
5) Schema (predicate) canonicalization (`service/triple_canonicalize.py`)
6) Entity canonicalization (`service/triple_canonicalize.py`)
7) Graph construction & visualization (`service/visulization.py`)
8) Vector indexing (FAISS) for triples/chunks/nodes (`rag_service/vector_store.py`)
9) Agentic hybrid RAG (`rag_service/agent.py`, `rag_service/retriever.py`)
10) Graph DB export (Neo4j) (`service/graphdb_export.py`)
11) Evaluation (`eval/*`)

Entrypoints:
- UI: `app.py`
- CLI: `main.py`

---

### 2.1 Architecture Diagram (Textual)

Layers:
- Ingestion: `pdfplumber` → text with table markers
- Processing: Chunking → LLM extraction → normalization → canonicalization (relations/entities)
- Graph: Build NetworkX → GraphML/HTML
- Indexing: FAISS over triples/chunks/nodes
- Retrieval: Hybrid Agent → Graph (GraphML or Neo4j) + FAISS → LLM
- UI: Streamlit entry, controls, visualization
- Export: Neo4j via `py2neo`

### 2.2 Sequence Diagram (Textual)

1. User → UI: Select PDF (upload or from DATA_DIR)
2. UI → Ingestion: Extract text/tables
3. UI → Chunker: Table-aware chunking
4. UI → Extractor (parallel): LLM triple extraction
5. UI → Normalizer: lowercase/lemmatize/deduplicate
6. UI → Schema Canonicalizer: relation definitions → embeddings → grouping
7. UI → Entity Canonicalizer: embedding similarity grouping
8. UI → Graph Builder: NetworkX → GraphML/HTML
9. UI → Indexer: Build FAISS (triples/chunks/nodes)
10. (Optional) UI → Exporter: Push to Neo4j
11. User → UI: Ask question
12. Agent → Graph: Entity link + 2‑hop neighborhood (GraphML or Neo4j)
13. Agent → FAISS: Hybrid vector search over triples/chunks/nodes
14. Agent → LLM: Provide merged context and question → Answer
15. UI: Display answer + context

### 2.3 Architecture Diagram (Mermaid)

```mermaid
flowchart TD
  subgraph Ingestion
    A[PDFs (10-K)] --> B[pdfplumber]
    B --> C[Text + Table Markers]
  end

  subgraph Processing
    C --> D[Table-aware Chunking]
    D --> E[LLM Triple Extraction]
    E --> F[Normalization & Dedup]
    F --> G[Schema Canonicalization]
    G --> H[Entity Canonicalization]
  end

  subgraph Graph
    H --> I[NetworkX Graph]
    I --> J[GraphML]
    I --> K[PyVis HTML]
    I --> L[Neo4j Export]
  end

  subgraph Indexing
    H --> M[FAISS: Triples]
    H --> N[FAISS: Chunks]
    I --> O[FAISS: Nodes]
  end

  subgraph Retrieval
    P[User Question] --> Q[Agent]
    Q -->|Graph| I
    Q -->|Neo4j| L
    Q -->|FAISS| M
    Q -->|FAISS| N
    Q -->|FAISS| O
    Q --> R[LLM Answer]
  end

  subgraph UI
    S[Streamlit] --> A
    S --> R
    S --> K
  end
```

### 2.4 QA Sequence Diagram (Mermaid)

```mermaid
sequenceDiagram
  participant U as User
  participant UI as Streamlit UI
  participant AG as Agent
  participant G as GraphML/NetworkX
  participant NEO as Neo4j
  participant VS as FAISS Indices
  participant LLM as Gemini

  U->>UI: Ask question
  UI->>AG: agentic_graph_rag(question)
  alt Neo4j configured
    AG->>NEO: link_entities_to_neo4j(question)
    NEO-->>AG: linked nodes
    AG->>NEO: retrieve 3-hop context (rank/filter)
    NEO-->>AG: context triples
  else GraphML fallback
    AG->>G: link_entities_to_graph(question)
    G-->>AG: linked nodes
    AG->>G: retrieve 3-hop context (rank/filter)
    G-->>AG: context triples
  end
  AG->>VS: hybrid_vector_search(question)
  VS-->>AG: vector hits (triples/chunks/nodes)
  AG->>LLM: merged grounded context + question
  LLM-->>AG: answer
  AG-->>UI: answer + context
  UI-->>U: display
```

## 3. Pipeline Phases

### Phase 1: Document Ingestion & Preparation

Step 1.1: PDF Loading and Initial Text Extraction
- What: Load and read PDF pages.
- How: `pdfplumber.open(pdf_path)`, `page.extract_text(x_tolerance=2, y_tolerance=2)`.
- Why: Accurate extraction from complex layouts and line spacing.
- Advantages: Better than naive extractors for multi-column and tabular text.
- Example: Open `AAPL_10k_2021.pdf`; extract ~100k+ characters of text.

Step 1.2: Table Identification and Extraction
- What: Extract tables as structured content.
- How: `page.extract_tables()` returns rows; serialize with tabs; wrap with markers.
- Why: Preserve high‑value tabular content and boundaries.
- Advantages: Prevents tables from being interleaved incorrectly with narrative text.
- Example: A financial table with yearly revenue is wrapped in:
  - `--- TABLE P-I ---` … rows … `--- END TABLE P-I ---`.

Step 1.3: Table-to-Text Conversion with Markers
- What: Represent tables as plaintext with clear start/end markers.
- How: Join cell values with `\t`, rows by `\n`, markers denote table regions.
- Why: LLMs consume text; markers inform chunker to avoid breaking tables.
- Advantages: Retains table semantics and provenance.

Step 1.4: Full Text Aggregation and Cleaning
- What: Concatenate per‑page text + table blocks; normalize whitespace.
- How: Collapse 3+ newlines to `\n\n`.
- Why: Cleaner input improves chunking behavior.

### Phase 2: Text Chunking for LLM

Step 2.1: Table-Aware Recursive Splitting
- What: Split text into manageable chunks without shredding tables.
- How:
  - `RecursiveCharacterTextSplitter` with prioritized separators:
    - `["\n\n\n", "\n\n", "\n", ". ", ", ", " ", ""]`
  - Identify tables >80% of `chunk_size`, temporarily replace with placeholders.
  - Split main text; re-insert table content or a “processed separately” message.
  - Optionally create separate, larger chunks for very large tables.
- Why: Preserve integrity of semantics; avoid boundary artifacts.
- Advantages: Better extraction quality; fewer failures.
- Parameters:
  - `chunk_size=1536`, `chunk_overlap=~20% of chunk_size`.

### Phase 3: Triple Extraction (LLM)

Step 3.1: Parallel Processing
- What: Speed up extraction.
- How: `ThreadPoolExecutor`, `batch_size=10`, `max_workers` configurable.
- Why: Reduce wall-clock time.

Step 3.2: Prompting and Schema
- What: Extract (subject, predicate, object) triples from each chunk.
- How:
  - Rich system prompt (`utils/prompts.py`) with “Preferred Predicates” and formatting rules.
  - `models.llm.generate_response(system_prompt, TripleList)` → Pydantic model.
- Why: Enforce structure; increase consistency.
- Advantages: Parseable, valid JSON; reduced post-processing errors.

Step 3.3: Robustness (Retries, Parsing)
- What: Recover from transient API errors or malformed responses.
- How: Retry up to 3 times, exponential backoff; record failures with `chunk`.
- Why: Reliability at scale.

Step 3.4: Aggregation
- What: Merge all triples and failures from batches.
- How: Append to `all_extracted_triples` with `chunk` provenance.

### Phase 4: Normalization and Deduplication

Step 4.1: Lemmatization Setup
- What: POS-aware lemmatization.
- How: `nltk.word_tokenize`, `nltk.pos_tag`, `WordNetLemmatizer`.
- Why: Reduce surface variation (e.g., acquired → acquire).

Step 4.2: Cleaning & Lemmatization
- What: Lowercase, strip whitespace, collapse spaces; lemmatize subject/predicate/object.
- Why: Improve dedup and canonicalization.

Step 4.3: Filter Empty Triples
- What: Drop triples with any empty component after normalization.

Step 4.4: Deduplication
- What: Use a set of `(normalized_subject, normalized_predicate, normalized_object)` to keep only unique triples.
- Why: Reduce redundancy; simplify downstream graph.

### Phase 5: Schema (Predicate) Canonicalization

Step 5.1: Identify Unique Predicates
- What: Extract set of predicates from normalized triples.

Step 5.2: Generate Relation Definitions (LLM)
- What: Produce concise definitions of relations.
- How: `parallel_schema_processing` prompts LLM per predicate for a definition.

Step 5.3: Embed Definitions
- What: Embedding vectors (BGE family) for semantic comparison.

Step 5.4: Similarity
- What: Compute cosine similarity between all pairs of definition embeddings.

Step 5.5: Group & Thresholding
- What: Group predicates with similarity > threshold (e.g., 0.90).
- Why: Consolidate synonyms and closely related relations.

Step 5.6: Canonical Naming
- What: Choose representative label as canonical (e.g., first encountered).

Step 5.7: Update Triples
- What: Replace original predicate with canonical label.
- Result: A consistent relation schema.

### Phase 6: Entity Canonicalization

Step 6.1: Identify Unique Entities
- What: Collect subjects and objects across triples.

Step 6.2: Filter Non-Candidate Entities
- What: Exclude entities containing digits (dates, amounts, IDs).
- Why: Avoid nonsensical merges.

Step 6.3–6.5: Embed, Similarity, Group
- What: Use embeddings + cosine similarity to group aliases into canonical forms.

Step 6.6–6.7: Canonical Map & Update Triples
- What: Build `entity_mapping` and replace subjects/objects accordingly.
- Result: Clean, unique nodes; fewer duplicates.

### Phase 7: Knowledge Graph Construction

Step 7.1: Initialize Graph
- What: NetworkX graph (`MultiGraph`).

Step 7.2: Add Nodes and Edges
- What: Nodes = canonical entities; edges label = canonical predicate (attribute `edge` or `relation`).
- Persist:
  - GraphML: `knowledge_graph.graphml`
  - Interactive PyVis HTML: `knowledge_graph_interactive.html`

### Phase 8: Visualization and Storage

Step 8.1: Interactive HTML
- What: PyVis with tuned physics and labels; user can zoom and inspect.

Step 8.2: GraphML
- What: Interoperable, machine‑readable format; can be reloaded or imported elsewhere.

Step 8.3: Supporting Data
- What: Persist `canonical_triples.json`, `schema_info.json`, `source_chunks.json` for traceability and reuse.

---

## 4. Data models and Persistence

Triples (canonicalized)
```json
{
  "subject": "apple inc",
  "predicate": "generated_revenue",
  "object": "$394,328,000,000",
  "source_chunk": 24
}
```

Schema info
```json
{
  "relation_definitions": {
    "generated_revenue": "Amount of income from sales recognized by a company over a period."
  },
  "relation_mapping": {
    "generated revenue": "generated_revenue"
  },
  "entity_mapping": {
    "apple": "apple inc",
    "u.s.": "united states"
  },
  "failed_relations": []
}
```

Per‑company layout (`companies/<COMPANY>/`)
- `normalized_triples.json`
- `canonical_triples.json`
- `schema_info.json`
- `source_chunks.json`
- `graph_output/knowledge_graph.graphml`
- `graph_output/knowledge_graph_interactive.html`
- `faiss/` (triples.index/meta, chunks.index/meta, nodes.index/meta)

---

## 5. Vector Indexing with FAISS

Purpose
- Provide semantic recall over triples (facts), chunks (raw text), and nodes (entities).

Embeddings
- SentenceTransformers `BAAI/bge-small-en-v1.5` (fallback to MiniLM).
- L2 normalize vectors; FAISS `IndexFlatIP` for cosine via dot product.

Collections
- Triples: text = “subject predicate object”; metadata = full triple dict.
- Chunks: text = chunk content; metadata = `{ "chunk_id": int, "text": str }`.
- Nodes: text = node label; metadata = `{ "node": str }`.

Build (per company)
- `build_company_faiss_indices(company_name)` writes:
  - `faiss/triples.index` + `triples_meta.json`
  - `faiss/chunks.index` + `chunks_meta.json`
  - `faiss/nodes.index` + `nodes_meta.json`

Query
- Embed query → top‑k per index → merge → `format_vector_context` produces compact, provenance‑rich context.

---

## 6. Agentic Hybrid RAG (Vector + Graph)

Objective
- Combine graph grounding (structural relationships) with vector recall (semantic evidence) for faithful QA.

Policy
1) Load graph (GraphML). If present, link entities in question via `link_entities_to_graph` (LLM + fuzzy + substring).
2) Retrieve 2‑hop neighborhood with `retrieve_graph_context` (cap: ~500–750 triples).
3) Run FAISS searches over triples, chunks, nodes (top‑k ≈ 10–15).
4) Merge contexts (graph triples + vector snippets), separated by clear markers.
5) Ask the LLM using QA prompt emphasizing grounding: “Use only this context; otherwise say you cannot answer.”
6) Return answer and merged context used.

Fallbacks
- No graph: rely on FAISS only.
- No vector hits: rely on graph only.
- Neither: return informative message and any linked entities.

Rationale
- Graph provides structural, directional facts; vectors capture semantically similar evidence and long-form context; together reduce hallucination and improve coverage.

---

## 7. Graph Database (Neo4j) Integration

Choice
- Neo4j Community Edition (free), strong tooling (Browser, Bloom).

Mapping
- Nodes: label `Entity` with unique property `name`.
- Constraint:
  - `CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE`
- Relationships: type = uppercase canonical predicate.

Export
- `export_networkx_to_neo4j(G, bolt_uri, user, password)`: merges nodes by name; creates typed relationships.

Future
- Read directly from Neo4j (query Cypher) to avoid large in‑memory graphs.

---

## 8. Evaluation Strategy

Triple‑level (implemented)
- Random or per‑chunk sampling; LLM‑as‑judge with structure `{ is_valid, classification (CORRECT|PARTIAL|INCORRECT), confidence, reasoning }`.
- Aggregates persisted to CSV/JSON.

QA‑level (hooks provided)
- `evaluate_qa_for_company(company, questions)` collects answers + context for any question set.
- Extend with:
  - Faithfulness/grounding scoring (LLM‑judge rubric).
  - Exact match / F1 where applicable.
  - A/B tests: graph‑only vs vector‑only vs hybrid—with metrics and latency/cost.

---

## 9. Code Quality, Abstractions, and OOP Design

- Structured modules by responsibility (ingestion, extraction, canonicalization, indexing, retrieval, export).
- Pydantic for typed structured outputs (triples, evaluations).
- Clear interfaces:
  - `parallel_process_chunks`, `normalize_and_deduplicate_triples`
  - `parallel_schema_processing`, `canonicalize_schema`, `canonicalize_entities`
  - `build_company_faiss_indices`, `hybrid_vector_search`
  - `agentic_graph_rag`, `export_networkx_to_neo4j`
- Separation of concerns: UI orchestrates, core logic in service/rag_service/utils.
- Extensibility: add Arango/Memgraph exporters; swap embedding models; adjust thresholds.

---

## 10. Performance, Scalability, and Memory Efficiency

- Parallel LLM calls: batch size and workers configurable.
- Caching: reuse `normalized_triples.json` to skip re-extraction; Streamlit cache for loading graphs.
- Complexity: canonicalization is O(R^2)/O(E^2) for pairwise similarity; thresholds prune merges; acceptable at 10‑K scale.
- Memory: single 10‑K fits comfortably; for corpora, prefer DB‑backed graphs and direct DB queries; support per-company FAISS to keep indices small.

---

## 11. Configuration and Secrets

- Required: `GOOGLE_API_KEY`
- Optional:
  - `GEMINI_MODEL_NAME` (default `gemini-1.5-flash`)
  - `DATA_DIR` (defaults to repo’s `SEC-10-K-FILTERED`)
  - `NEO4J_BOLT_URI`, `NEO4J_USER`, `NEO4J_PASSWORD` (for export)
- `config/settings.py` reads Streamlit secrets first, then environment variables.

---

## 12. Error Handling and Observability

- Retries: LLM calls with exponential backoff; capture and log failures.
- UI: detailed progress, warnings; show merged context for transparency.
- Graceful fallbacks: handle empty graphs, missing indices, or no hits.

---

## 13. Worked Example (Apple 10‑K)

- Ingestion: load `AAPL_10k_2021.pdf`; extract narrative text and tables with markers.
- Chunking: ~100 chunks with 20% overlap; very large tables chunked using larger size.
- Extraction: triples like
  - (apple inc, generated_revenue, $394,328,000,000)
  - (weakness in foreign currencies, negatively_impact, net sales during 2023)
- Normalization: lowercase/lemmatize; deduplicate across sections.
- Canonicalization:
  - Relations: “generated revenue” → “generated_revenue”
  - Entities: “apple” → “apple inc”; “u.s.” → “united states”
- Graph: write GraphML; PyVis HTML; degree slider in UI to focus on hubs.
- FAISS: build indices over triples/chunks/nodes with provenance metadata.
- Agentic QA:
  - Question: “What caused Apple’s net sales to decrease in 2023?”
  - Graph neighborhood around “net sales”, “2023”, “apple inc”.
  - Vector hits include chunk text about currency weakness and product mix.
  - LLM synthesizes answer grounded in the merged context.
- Export: Export to Neo4j; explore via Browser or Bloom.

---

## 14. Comparison to Related Work

- Extract‑Define‑Canonicalize (EDC) framework
  - We follow the EDC pattern: open extraction → definition (LLM) → canonicalization via embeddings. This mirrors the approach in “Extract, Define, Canonicalize” which demonstrates post‑hoc canonicalization is flexible, scalable, and tolerant to large schemas ([arXiv:2404.03868](https://arxiv.org/pdf/2404.03868)). We similarly avoid including large schemas in prompts; instead, we generate definitions and use embeddings for semantic grouping, aligning with EDC’s core idea.
  - Improvements over baseline EDC usage:
    - Hybrid RAG layer atop KG: combining FAISS vector recall (triples/chunks/nodes) with graph neighborhoods for QA grounding—improving answerability and faithfulness beyond canonicalization alone.
    - Table‑aware chunking and provenance tracking into FAISS improve retrieval quality for long filings and tabular evidence.
    - Integrated UI and export paths (GraphML + Neo4j), evaluation harness, and caching/parallelism for practical throughput on 10‑Ks.

- Graph‑augmented RAG literature (hybrid retrieval over graph and vector stores)
  - The approach is consistent with findings that combining graph structure with text embeddings increases grounding and reduces hallucinations on complex queries (e.g., graph‑augmented RAG methods in the 2024 literature such as hybrid graph+text retrieval pipelines; see [arXiv:2407.10909](https://arxiv.org/pdf/2407.10909)).
  - Our implementation merges 2‑hop graph neighborhoods (structural) with FAISS top‑k (semantic/textual) to create a single, grounded context fed to the LLM—directly reflecting the “agentic” orchestration recommended in these systems.

---

## 15. Appendix

A) Key Schemas
- Triple: `{subject: str, predicate: str, object: str, source_chunk: int}`
- Schema info: `{relation_definitions, relation_mapping, entity_mapping, failed_relations}`

B) File Layout (per company `companies/<COMPANY>/`)
- `normalized_triples.json`
- `canonical_triples.json`
- `schema_info.json`
- `source_chunks.json`
- `graph_output/knowledge_graph.graphml`
- `graph_output/knowledge_graph_interactive.html`
- `faiss/triples.index`, `triples_meta.json`, `chunks.index`, `chunks_meta.json`, `nodes.index`, `nodes_meta.json`

C) Important Parameters (defaults)
- Chunking:
  - `chunk_size`: 1536
  - `chunk_overlap`: ≈ 20%
- Extraction:
  - `batch_size`: 10
  - `max_workers`: 4
- Canonicalization:
  - Relation threshold: ~0.90
  - Entity threshold: ~0.90 (UI path uses 0.94 for entities)
- Graph Retrieval:
  - Depth: 2 hops
  - Max context triples: 500–750
- FAISS:
  - top‑k per index: 10–15
  - Normalize embeddings (L2), `IndexFlatIP`

D) Tooling
- Python 3.11; sentence‑transformers; faiss‑cpu; py2neo; networkx; pyvis; pdfplumber; nltk; streamlit.

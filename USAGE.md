# Usage Guide

## Setup
1. Python 3.11 recommended
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables or Streamlit secrets:
   - GOOGLE_API_KEY (required)
   - GEMINI_MODEL_NAME (optional; default: gemini-1.5-flash)
   - DATA_DIR (optional; defaults to the SEC-10-K-FILTERED path in the repo)
   - NEO4J_BOLT_URI, NEO4J_USER, NEO4J_PASSWORD (optional, for export)

## Run the Streamlit app
```bash
streamlit run app.py
```
- Sidebar → Process New Document: upload a PDF
- Sidebar → Process from Data Folder: pick a 10-K from DATA_DIR
- After processing completes, FAISS indices are built automatically.

## Tabs
- Graph Visualization: interactive PyVis with degree filter
- Triple Explorer: search and export triples
- Schema Info: relation definitions and mappings
- Query Graph (RAG): hybrid agentic QA (vector + graph)
- Export to Neo4j: optional export (Neo4j Community Edition supported)

## CLI (optional)
End-to-end processing for a single company:
```bash
python main.py --company_name APPLE --pdf_path /path/to/AAPL_10k.pdf
```
This produces under `companies/APPLE/`:
- normalized_triples.json, canonical_triples.json, schema_info.json, source_chunks.json
- graph_output/knowledge_graph.graphml, knowledge_graph_interactive.html
- faiss/*.index and metadata

## QA evaluation (optional)
- Triple-level evaluation:
```bash
python -m eval.triple_evaluator --company APPLE --total 50
```
- Collect QA answers for a list of questions (edit evaluate_all_companies.py helper):
```python
from eval.evaluate_all_companies import evaluate_qa_for_company
questions = [
  "Who acquired Beta Inc?",
  "Where is the company headquartered?",
]
_ = evaluate_qa_for_company("APPLE", questions)
```

## Neo4j export
- Install and start Neo4j Community (default bolt `bolt://localhost:7687`)
- In the app Export tab, fill Bolt URI, user, password → Export

## Troubleshooting
- Ensure GOOGLE_API_KEY is set for LLM calls
- If FAISS errors, confirm `faiss-cpu` installed
- If visualizations are heavy, increase the degree filter to reduce nodes
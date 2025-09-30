import os
import argparse
import json
import pandas as pd

from config.settings import DATA_DIR
from utils.pdf_splitter import extract_text_from_pdf, chunk_text_with_tables
from service.triples_generation import parallel_process_chunks, normalize_and_deduplicate_triples
from service.triple_canonicalize import parallel_schema_processing, canonicalize_schema, canonicalize_entities
from service.visulization import build_and_visualize_knowledge_graph
from utils.prompts import extraction_system_prompt
from rag_service.vector_store import build_company_faiss_indices
from rag_service.global_index import build_global_faiss_indices


def process_pdf_for_company(pdf_path: str, workers: int, batch_size: int) -> str:
    """
    Process a single PDF end-to-end with company-level deduplication and build per-company FAISS indices.
    Returns the company name used.
    """
    file_name = os.path.basename(pdf_path)
    company_name = os.path.splitext(file_name)[0].split('_')[0].upper()

    # Initialize company data manager for proper deduplication
    from service.company_deduplication import get_company_manager
    company_manager = get_company_manager(company_name)
    
    # Check if this PDF was already processed
    if company_manager.is_source_processed(pdf_path):
        print(f"⚠️  PDF {file_name} already processed for {company_name}. Skipping...")
        return company_name

    company_dir = os.path.join("companies", company_name)
    output_dir = os.path.join(company_dir, "graph_output")
    os.makedirs(company_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text_with_tables(text)

    all_triples, _ = parallel_process_chunks(
        chunks,
        extraction_system_prompt,
        company_name,
        batch_size=batch_size,
        max_workers=workers,
    )
    normalized_triples = normalize_and_deduplicate_triples(all_triples)
    with open(os.path.join(company_dir, 'normalized_triples.json'), 'w') as f:
        json.dump(normalized_triples, f, indent=2)

    relation_definitions, failed_relations = parallel_schema_processing(normalized_triples, max_workers=workers)
    canonical_triples, canonical_relation_map = canonicalize_schema(normalized_triples, relation_definitions)
    canonical_triples, canonical_entity_map = canonicalize_entities(canonical_triples)

    # Prepare data for company manager
    schema_info = {
        'relation_definitions': relation_definitions,
        'relation_mapping': canonical_relation_map,
        'entity_mapping': canonical_entity_map,
        'failed_relations': failed_relations
    }
    
    # Prepare source chunks
    chunks_dict = {i: ch for i, ch in enumerate(chunks)}
    
    # Use company manager to handle deduplication and merging
    print(f"🔄 Merging data for {company_name}...")
    data_added = company_manager.add_source_data(
        pdf_path=pdf_path,
        normalized_triples=normalized_triples,
        canonical_triples=canonical_triples,
        source_chunks=chunks_dict,
        schema_info=schema_info
    )
    
    if data_added:
        print(f"✅ Data merged for {company_name}")
        # Rebuild consolidated knowledge graph
        try:
            G, graphml_path = company_manager.rebuild_knowledge_graph()
            print(f"✅ Consolidated graph rebuilt: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        except Exception as e:
            print(f"⚠️  Error rebuilding graph: {e}")
            # Fallback to individual processing
            triples_df = pd.DataFrame(canonical_triples)
            if 'subject' in triples_df.columns and 'object' in triples_df.columns:
                triples_df = triples_df.rename(columns={'subject': 'node_1', 'object': 'node_2', 'predicate': 'edge'})
            elif 'head' in triples_df.columns and 'tail' in triples_df.columns:
                triples_df = triples_df.rename(columns={'head': 'node_1', 'tail': 'node_2', 'relation': 'edge'})
            
            build_and_visualize_knowledge_graph(triples_df, output_dir)
    else:
        print(f"ℹ️  PDF already processed for {company_name}")
        
    # Show company summary
    summary = company_manager.get_company_summary()
    print(f"📊 {company_name} Summary: {summary['total_sources']} sources, {summary['canonical_triples']} triples")

    # Build per-company FAISS indices
    build_company_faiss_indices(company_name)
    return company_name


def main():
    parser = argparse.ArgumentParser(description="Bulk process all PDFs in DATA_DIR to build KGs and FAISS indices")
    parser.add_argument("--data_dir", default=DATA_DIR, help="Folder containing PDFs (defaults to config DATA_DIR)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=10)
    args = parser.parse_args()

    pdf_dir = args.data_dir
    assert os.path.isdir(pdf_dir), f"DATA_DIR not found: {pdf_dir}"

    # Recursively find all PDFs in subdirectories
    pdfs = []
    for root, dirs, files in os.walk(pdf_dir):
        for file in files:
            if file.lower().endswith('.pdf'):
                pdfs.append(os.path.join(root, file))
    pdfs.sort()

    processed_companies = []
    for pdf in pdfs:
        try:
            company = process_pdf_for_company(pdf, workers=args.workers, batch_size=args.batch_size)
            processed_companies.append(company)
        except Exception as e:
            print(f"Failed to process {pdf}: {e}")

    print(f"Processed companies: {processed_companies}")

    # Build global FAISS indices across all companies
    try:
        build_global_faiss_indices()
        print("Global FAISS indices built.")
    except Exception as e:
        print(f"Failed to build global indices: {e}")


if __name__ == "__main__":
    main()


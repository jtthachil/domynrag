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


# Target companies (ticker prefixes)
TARGET_TICKERS = ["AAPL", "GOOG", "GOOGL", "INTC", "MSFT", "NVDA"]


def process_pdf_for_company(pdf_path: str, workers: int, batch_size: int) -> str:
    """
    Process a single PDF end-to-end and build per-company FAISS indices.
    Returns the company name used.
    """
    file_name = os.path.basename(pdf_path)
    company_name = os.path.splitext(file_name)[0].split('_')[0].upper()

    company_dir = os.path.join("companies", company_name)
    output_dir = os.path.join(company_dir, "graph_output")
    os.makedirs(company_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text_with_tables(text)

    print(f"Processing {len(chunks)} chunks for {company_name}...")
    all_triples, all_failures = parallel_process_chunks(
        chunks, extraction_system_prompt, company_name, 
        batch_size=batch_size, max_workers=workers
    )

    print(f"Extracted {len(all_triples)} triples. Normalizing and deduplicating...")
    normalized_triples = normalize_and_deduplicate_triples(all_triples)

    print(f"Schema canonicalization for {len(normalized_triples)} triples...")
    schema_info = parallel_schema_processing(normalized_triples)
    canonical_triples, canonical_relation_map = canonicalize_schema(normalized_triples, schema_info)

    print(f"Entity canonicalization for {len(canonical_triples)} triples...")
    canonical_triples, canonical_entity_map = canonicalize_entities(canonical_triples)

    # Save triples to DataFrame and CSV
    triples_df = pd.DataFrame([
        {'subject': t.subject, 'predicate': t.predicate, 'object': t.object}
        for t in canonical_triples
    ])
    triples_csv_path = os.path.join(company_dir, "triples.csv")
    triples_df.to_csv(triples_csv_path, index=False)
    print(f"Saved {len(triples_df)} triples to {triples_csv_path}")

    # Build and visualize knowledge graph
    print(f"Building knowledge graph for {company_name}...")
    G, graphml_path = build_and_visualize_knowledge_graph(triples_df, output_dir)

    # Build per-company FAISS indices
    print(f"Building FAISS indices for {company_name}...")
    build_company_faiss_indices(company_name)

    return company_name


def selective_bulk_process(pdf_dir: str, workers: int = 4, batch_size: int = 2):
    """
    Process only PDFs for target companies (AAPL, GOOG, GOOGL, INTC, MSFT, NVDA)
    and build both per-company and global FAISS indices.
    """
    print(f"🎯 Selective Bulk Processing for: {', '.join(TARGET_TICKERS)}")
    print(f"📁 Searching for PDFs in: {pdf_dir}")
    
    # Find all PDFs recursively
    all_pdfs = []
    for root, dirs, files in os.walk(pdf_dir):
        for file in files:
            if file.lower().endswith('.pdf'):
                all_pdfs.append(os.path.join(root, file))
    
    # Filter for target companies only
    target_pdfs = []
    for pdf_path in all_pdfs:
        file_name = os.path.basename(pdf_path)
        company_ticker = os.path.splitext(file_name)[0].split('_')[0].upper()
        if company_ticker in TARGET_TICKERS:
            target_pdfs.append(pdf_path)
    
    target_pdfs.sort()
    
    print(f"📊 Found {len(all_pdfs)} total PDFs")
    print(f"🎯 Found {len(target_pdfs)} target company PDFs:")
    for pdf in target_pdfs:
        file_name = os.path.basename(pdf)
        ticker = os.path.splitext(file_name)[0].split('_')[0].upper()
        print(f"   • {ticker}: {file_name}")
    
    if not target_pdfs:
        print("❌ No target company PDFs found!")
        return
    
    processed_companies = []
    
    # Process each target PDF
    for i, pdf_path in enumerate(target_pdfs, 1):
        file_name = os.path.basename(pdf_path)
        company_ticker = os.path.splitext(file_name)[0].split('_')[0].upper()
        
        print(f"\n🔄 Processing {i}/{len(target_pdfs)}: {file_name}")
        print(f"   Company: {company_ticker}")
        
        try:
            company_name = process_pdf_for_company(pdf_path, workers, batch_size)
            processed_companies.append(company_name)
            print(f"✅ Successfully processed {company_name}")
        except Exception as e:
            print(f"❌ Failed to process {file_name}: {e}")
            continue
    
    print(f"\n📈 Processed companies: {processed_companies}")
    
    # Build global FAISS indices across all processed companies
    if processed_companies:
        print(f"\n🌐 Building global FAISS indices for {len(processed_companies)} companies...")
        build_global_faiss_indices()
        print("✅ Global FAISS indices built.")
    else:
        print("❌ No companies processed successfully.")
    
    print(f"\n🎉 Selective bulk processing complete!")
    print(f"   Target companies: {', '.join(TARGET_TICKERS)}")
    print(f"   Successfully processed: {len(processed_companies)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Selective bulk process target company PDFs for KG and vector indexing")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR, 
                       help="Directory containing PDF files (default: from config)")
    parser.add_argument("--workers", type=int, default=4, 
                       help="Number of parallel workers for LLM calls (default: 4)")
    parser.add_argument("--batch_size", type=int, default=2, 
                       help="Batch size for parallel processing (default: 2)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.data_dir):
        print(f"❌ Data directory not found: {args.data_dir}")
        exit(1)
    
    selective_bulk_process(args.data_dir, args.workers, args.batch_size)

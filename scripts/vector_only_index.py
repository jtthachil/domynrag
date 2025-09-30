import os
import argparse
import pandas as pd
from config.settings import DATA_DIR
from rag_service.vector_store import build_company_faiss_indices
from rag_service.global_index import build_global_faiss_indices


# Target companies (ticker prefixes and full names)
TARGET_TICKERS = ["AAPL", "GOOG", "GOOGL", "INTC", "MSFT", "NVDA"]
TARGET_NAMES = ["APPLE", "GOOGLE", "INTEL", "MICROSOFT", "NVIDIA"]
ALL_TARGETS = TARGET_TICKERS + TARGET_NAMES


def build_vector_indices_for_targets():
    """
    Build FAISS vector indices only for target companies from existing processed data.
    This assumes companies have already been processed and have triples.csv files.
    """
    print(f"🎯 Building Vector Indices for: {', '.join(TARGET_TICKERS)}")
    
    companies_dir = "companies"
    if not os.path.exists(companies_dir):
        print(f"❌ Companies directory not found: {companies_dir}")
        print("   Run full processing first to generate company data.")
        return
    
    # Find existing company directories that match our targets
    existing_companies = []
    for company_name in os.listdir(companies_dir):
        company_path = os.path.join(companies_dir, company_name)
        if os.path.isdir(company_path):
            # Check if this company matches our target tickers or names
            if company_name.upper() in ALL_TARGETS:
                triples_file = os.path.join(company_path, "canonical_triples.json")
                if os.path.exists(triples_file):
                    existing_companies.append(company_name)
                    print(f"   ✅ Found: {company_name}")
                else:
                    print(f"   ⚠️  Missing canonical_triples.json for: {company_name}")
    
    if not existing_companies:
        print("❌ No target companies with existing data found!")
        print(f"   Looking for: {', '.join(ALL_TARGETS)}")
        print(f"   In directory: {os.path.abspath(companies_dir)}")
        return
    
    print(f"\n🔄 Building FAISS indices for {len(existing_companies)} companies...")
    
    # Build per-company FAISS indices
    successful_builds = []
    for company_name in existing_companies:
        try:
            print(f"   Building indices for {company_name}...")
            build_company_faiss_indices(company_name)
            successful_builds.append(company_name)
            print(f"   ✅ {company_name} indices built")
        except Exception as e:
            print(f"   ❌ Failed to build indices for {company_name}: {e}")
    
    # Build global FAISS indices
    if successful_builds:
        print(f"\n🌐 Building global FAISS indices...")
        try:
            build_global_faiss_indices()
            print("✅ Global FAISS indices built successfully")
        except Exception as e:
            print(f"❌ Failed to build global indices: {e}")
    
    print(f"\n🎉 Vector indexing complete!")
    print(f"   Target companies: {', '.join(ALL_TARGETS)}")
    print(f"   Successfully indexed: {len(successful_builds)}")
    if successful_builds:
        print(f"   Companies: {', '.join(successful_builds)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build vector indices for target companies from existing data")
    parser.add_argument("--list-companies", action="store_true", 
                       help="List all existing company directories")
    
    args = parser.parse_args()
    
    if args.list_companies:
        companies_dir = "companies"
        if os.path.exists(companies_dir):
            print("📁 Existing company directories:")
            for company_name in sorted(os.listdir(companies_dir)):
                company_path = os.path.join(companies_dir, company_name)
                if os.path.isdir(company_path):
                    triples_file = os.path.join(company_path, "canonical_triples.json")
                    has_data = "✅" if os.path.exists(triples_file) else "❌"
                    target_match = "🎯" if company_name.upper() in ALL_TARGETS else "  "
                    print(f"   {has_data} {target_match} {company_name}")
        else:
            print("❌ No companies directory found")
    else:
        build_vector_indices_for_targets()

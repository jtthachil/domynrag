#!/usr/bin/env python3
import os

# Target companies (ticker prefixes and full names)
TARGET_TICKERS = ["AAPL", "GOOG", "GOOGL", "INTC", "MSFT", "NVDA"]
TARGET_NAMES = ["APPLE", "GOOGLE", "INTEL", "MICROSOFT", "NVIDIA"]
ALL_TARGETS = TARGET_TICKERS + TARGET_NAMES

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
    
    print(f"\n🎯 Target companies that exist:")
    existing_targets = []
    for company_name in os.listdir(companies_dir):
        company_path = os.path.join(companies_dir, company_name)
        if os.path.isdir(company_path) and company_name.upper() in ALL_TARGETS:
            triples_file = os.path.join(company_path, "canonical_triples.json")
            if os.path.exists(triples_file):
                existing_targets.append(company_name)
                print(f"   ✅ {company_name}")
    
    print(f"\n📊 Summary:")
    print(f"   Total companies: {len([d for d in os.listdir(companies_dir) if os.path.isdir(os.path.join(companies_dir, d))])}")
    print(f"   Target companies found: {len(existing_targets)}")
    print(f"   Ready for vector indexing: {existing_targets}")
else:
    print("❌ No companies directory found")

#!/usr/bin/env python3
"""
Bulk export all existing company data to Neo4j.
This script reads all processed company data and exports their knowledge graphs to Neo4j.
"""

import os
import argparse
import networkx as nx
from typing import List, Optional
import pandas as pd

from config.settings import NEO4J_BOLT_URI, NEO4J_USER, NEO4J_PASSWORD
from service.graphdb_export import export_networkx_to_neo4j, clear_company_relationships
from utils.graph_builder import create_graph


def find_processed_companies(companies_dir: str = "companies") -> List[str]:
    """Find all companies with processed data (canonical_triples.json exists)."""
    if not os.path.exists(companies_dir):
        return []
    
    companies = []
    for company_name in os.listdir(companies_dir):
        company_path = os.path.join(companies_dir, company_name)
        if os.path.isdir(company_path):
            triples_file = os.path.join(company_path, "canonical_triples.json")
            if os.path.exists(triples_file):
                companies.append(company_name)
    
    return sorted(companies)


def load_company_graph(company_name: str, companies_dir: str = "companies") -> Optional[nx.Graph]:
    """Load a company's knowledge graph from GraphML or rebuild from triples."""
    company_dir = os.path.join(companies_dir, company_name)
    
    # Try loading existing GraphML first
    graphml_path = os.path.join(company_dir, "graph_output", "knowledge_graph.graphml")
    if os.path.exists(graphml_path):
        try:
            print(f"   Loading existing GraphML: {graphml_path}")
            return nx.read_graphml(graphml_path)
        except Exception as e:
            print(f"   Failed to load GraphML: {e}. Rebuilding from triples...")
    
    # Rebuild from canonical triples
    triples_file = os.path.join(company_dir, "canonical_triples.json")
    if not os.path.exists(triples_file):
        print(f"   No triples file found: {triples_file}")
        return None
    
    try:
        import json
        with open(triples_file, 'r') as f:
            canonical_triples = json.load(f)
        
        # Convert to DataFrame format expected by create_graph
        triples_df = pd.DataFrame(canonical_triples)
        if 'subject' in triples_df.columns and 'object' in triples_df.columns:
            triples_df = triples_df.rename(columns={'subject': 'node_1', 'object': 'node_2', 'predicate': 'edge'})
        elif 'head' in triples_df.columns and 'tail' in triples_df.columns:
            triples_df = triples_df.rename(columns={'head': 'node_1', 'tail': 'node_2', 'relation': 'edge'})
        
        print(f"   Rebuilding graph from {len(triples_df)} triples...")
        G = create_graph(triples_df)
        return G
        
    except Exception as e:
        print(f"   Failed to rebuild graph from triples: {e}")
        return None


def bulk_export_to_neo4j(
    companies_dir: str = "companies",
    bolt_uri: Optional[str] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    clear_existing: bool = False,
    target_companies: Optional[List[str]] = None
):
    """
    Export all processed company knowledge graphs to Neo4j.
    
    Args:
        companies_dir: Directory containing company data
        bolt_uri: Neo4j Bolt URI (defaults to config)
        user: Neo4j username (defaults to config)  
        password: Neo4j password (defaults to config)
        clear_existing: Whether to clear existing relationships first
        target_companies: Optional list of specific companies to export
    """
    
    # Use config defaults if not provided
    bolt_uri = bolt_uri or NEO4J_BOLT_URI
    user = user or NEO4J_USER
    password = password or NEO4J_PASSWORD
    
    if not all([bolt_uri, user, password]):
        print("❌ Neo4j connection details missing!")
        print("   Set NEO4J_BOLT_URI, NEO4J_USER, NEO4J_PASSWORD in environment or .streamlit/secrets.toml")
        print(f"   Current: URI={bolt_uri}, USER={user}, PASSWORD={'***' if password else 'None'}")
        return
    
    print(f"🚀 **Bulk Neo4j Export**")
    print(f"   Target: {bolt_uri}")
    print(f"   User: {user}")
    print(f"   Companies dir: {os.path.abspath(companies_dir)}")
    
    # Find companies to export
    all_companies = find_processed_companies(companies_dir)
    if target_companies:
        companies_to_export = [c for c in target_companies if c in all_companies]
        missing = [c for c in target_companies if c not in all_companies]
        if missing:
            print(f"⚠️  Companies not found: {missing}")
    else:
        companies_to_export = all_companies
    
    if not companies_to_export:
        print("❌ No companies found to export!")
        print(f"   Available companies: {all_companies}")
        return
    
    print(f"📊 Found {len(companies_to_export)} companies to export:")
    for company in companies_to_export:
        print(f"   • {company}")
    
    # Test Neo4j connection
    try:
        from py2neo import Graph
        graph = Graph(bolt_uri, auth=(user, password))
        graph.run("RETURN 1")  # Simple test query
        print("✅ Neo4j connection successful")
    except Exception as e:
        print(f"❌ Neo4j connection failed: {e}")
        print("   Make sure Neo4j is running and credentials are correct")
        return
    
    # Export each company
    successful_exports = []
    failed_exports = []
    
    for i, company_name in enumerate(companies_to_export, 1):
        print(f"\n🔄 [{i}/{len(companies_to_export)}] Exporting {company_name}...")
        
        try:
            # Clear existing relationships if requested
            if clear_existing:
                print(f"   Clearing existing relationships for {company_name}...")
                clear_company_relationships(bolt_uri, user, password, company_name)
            
            # Load company graph
            G = load_company_graph(company_name, companies_dir)
            if G is None:
                print(f"   ❌ Failed to load graph for {company_name}")
                failed_exports.append(company_name)
                continue
            
            print(f"   Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            
            # Export to Neo4j
            print(f"   Exporting to Neo4j...")
            export_networkx_to_neo4j(G, bolt_uri, user, password)
            
            print(f"   ✅ {company_name} exported successfully")
            successful_exports.append(company_name)
            
        except Exception as e:
            print(f"   ❌ Failed to export {company_name}: {e}")
            failed_exports.append(company_name)
    
    # Summary
    print(f"\n🎉 **Export Complete!**")
    print(f"   ✅ Successful: {len(successful_exports)}")
    if successful_exports:
        print(f"      {', '.join(successful_exports)}")
    
    if failed_exports:
        print(f"   ❌ Failed: {len(failed_exports)}")
        print(f"      {', '.join(failed_exports)}")
    
    if successful_exports:
        print(f"\n🌐 **Next Steps:**")
        print(f"   1. Open Neo4j Browser: http://localhost:7474")
        print(f"   2. Login with: {user} / {'***' if password else 'None'}")
        print(f"   3. Try queries:")
        print(f"      MATCH (n) RETURN count(n)  // Count all nodes")
        print(f"      MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 50  // Show sample graph")
        print(f"      MATCH (n:Entity) WHERE n.name CONTAINS 'Apple' RETURN n  // Find Apple entities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bulk export processed company data to Neo4j")
    
    parser.add_argument("--companies-dir", type=str, default="companies",
                       help="Directory containing company data (default: companies)")
    parser.add_argument("--bolt-uri", type=str, 
                       help="Neo4j Bolt URI (default: from config)")
    parser.add_argument("--user", type=str,
                       help="Neo4j username (default: from config)")
    parser.add_argument("--password", type=str,
                       help="Neo4j password (default: from config)")
    parser.add_argument("--clear-existing", action="store_true",
                       help="Clear existing relationships before export")
    parser.add_argument("--companies", type=str, nargs="+",
                       help="Specific companies to export (default: all)")
    parser.add_argument("--list-companies", action="store_true",
                       help="List available companies and exit")
    
    args = parser.parse_args()
    
    if args.list_companies:
        companies = find_processed_companies(args.companies_dir)
        if companies:
            print("📁 Available companies for export:")
            for company in companies:
                print(f"   • {company}")
        else:
            print("❌ No processed companies found")
            print(f"   Directory: {os.path.abspath(args.companies_dir)}")
    else:
        bulk_export_to_neo4j(
            companies_dir=args.companies_dir,
            bolt_uri=args.bolt_uri,
            user=args.user,
            password=args.password,
            clear_existing=args.clear_existing,
            target_companies=args.companies
        )

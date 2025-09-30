#!/usr/bin/env python3
"""
Company-Level Deduplication Module
Handles merging and deduplicating data when processing multiple PDFs from the same company
"""

import os
import json
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
import networkx as nx
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CompanyDataManager:
    """Manages company data across multiple PDF sources with proper deduplication"""
    
    def __init__(self, company_name: str, company_dir: str):
        self.company_name = company_name
        self.company_dir = company_dir
        self.sources_file = os.path.join(company_dir, 'data_sources.json')
        
        # Ensure company directory exists
        os.makedirs(company_dir, exist_ok=True)
        os.makedirs(os.path.join(company_dir, 'graph_output'), exist_ok=True)
        
        # Load existing sources metadata
        self.sources = self._load_sources_metadata()
    
    def _load_sources_metadata(self) -> Dict[str, Any]:
        """Load metadata about processed sources"""
        if os.path.exists(self.sources_file):
            try:
                with open(self.sources_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load sources metadata: {e}")
        
        return {
            "company_name": self.company_name,
            "processed_sources": {},
            "last_updated": None,
            "total_pdfs": 0
        }
    
    def _save_sources_metadata(self):
        """Save metadata about processed sources"""
        try:
            with open(self.sources_file, 'w') as f:
                json.dump(self.sources, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save sources metadata: {e}")
    
    def is_source_processed(self, pdf_path: str) -> bool:
        """Check if a PDF source has already been processed"""
        file_name = os.path.basename(pdf_path)
        return file_name in self.sources.get("processed_sources", {})
    
    def add_source_data(
        self, 
        pdf_path: str, 
        normalized_triples: List[Dict],
        canonical_triples: List[Dict],
        source_chunks: Dict[str, str],
        schema_info: Dict[str, Any]
    ) -> bool:
        """
        Add data from a new PDF source, merging with existing data
        Returns True if data was added, False if source was already processed
        """
        file_name = os.path.basename(pdf_path)
        
        # Check if already processed
        if self.is_source_processed(pdf_path):
            logger.info(f"Source {file_name} already processed for {self.company_name}")
            return False
        
        logger.info(f"Adding new source {file_name} to {self.company_name}")
        
        # Load existing data
        existing_normalized = self._load_existing_data('normalized_triples.json')
        existing_canonical = self._load_existing_data('canonical_triples.json')
        existing_chunks = self._load_existing_data('source_chunks.json')
        existing_schema = self._load_existing_data('schema_info.json')
        
        # Merge normalized triples
        merged_normalized = self._merge_triples(existing_normalized, normalized_triples)
        
        # Merge canonical triples
        merged_canonical = self._merge_triples(existing_canonical, canonical_triples)
        
        # Merge source chunks (with source tracking)
        merged_chunks = self._merge_chunks(existing_chunks, source_chunks, file_name)
        
        # Merge schema info
        merged_schema = self._merge_schema_info(existing_schema, schema_info)
        
        # Save merged data
        self._save_data('normalized_triples.json', merged_normalized)
        self._save_data('canonical_triples.json', merged_canonical)
        self._save_data('source_chunks.json', merged_chunks)
        self._save_data('schema_info.json', merged_schema)
        
        # Update sources metadata
        self.sources["processed_sources"][file_name] = {
            "pdf_path": pdf_path,
            "processed_date": pd.Timestamp.now().isoformat(),
            "triples_added": len(normalized_triples),
            "canonical_triples_added": len(canonical_triples),
            "chunks_added": len(source_chunks)
        }
        self.sources["total_pdfs"] += 1
        self.sources["last_updated"] = pd.Timestamp.now().isoformat()
        self._save_sources_metadata()
        
        logger.info(f"Successfully merged data from {file_name}")
        logger.info(f"Total triples: {len(merged_normalized)}, Canonical: {len(merged_canonical)}")
        
        return True
    
    def _load_existing_data(self, filename: str) -> List[Dict] or Dict:
        """Load existing data file"""
        file_path = os.path.join(self.company_dir, filename)
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load {filename}: {e}")
        
        return [] if 'triples' in filename else {}
    
    def _save_data(self, filename: str, data: Any):
        """Save data to file"""
        file_path = os.path.join(self.company_dir, filename)
        try:
            with open(file_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Could not save {filename}: {e}")
    
    def _merge_triples(self, existing: List[Dict], new: List[Dict]) -> List[Dict]:
        """Merge triple lists with deduplication"""
        # Create a set of existing triples for fast lookup
        existing_set = set()
        for triple in existing:
            triple_key = (
                triple.get('subject', '').strip().lower(),
                triple.get('predicate', '').strip().lower(), 
                triple.get('object', '').strip().lower()
            )
            existing_set.add(triple_key)
        
        # Add new triples that don't already exist
        merged = existing.copy()
        duplicates_found = 0
        
        for triple in new:
            triple_key = (
                triple.get('subject', '').strip().lower(),
                triple.get('predicate', '').strip().lower(),
                triple.get('object', '').strip().lower()
            )
            
            if triple_key not in existing_set:
                merged.append(triple)
                existing_set.add(triple_key)
            else:
                duplicates_found += 1
        
        if duplicates_found > 0:
            logger.info(f"Found and skipped {duplicates_found} duplicate triples")
        
        return merged
    
    def _merge_chunks(
        self, 
        existing: Dict[str, str], 
        new: Dict[str, str], 
        source_name: str
    ) -> Dict[str, str]:
        """Merge source chunks with source tracking"""
        merged = existing.copy()
        
        # Add new chunks with source prefix to avoid ID conflicts
        for chunk_id, chunk_text in new.items():
            # Create unique chunk ID with source prefix
            unique_chunk_id = f"{source_name}_{chunk_id}"
            merged[unique_chunk_id] = chunk_text
        
        return merged
    
    def _merge_schema_info(self, existing: Dict, new: Dict) -> Dict:
        """Merge schema information"""
        if not existing:
            return new
        
        merged = existing.copy()
        
        # Merge relation definitions
        if 'relation_definitions' in new:
            if 'relation_definitions' not in merged:
                merged['relation_definitions'] = {}
            merged['relation_definitions'].update(new['relation_definitions'])
        
        # Merge relation mappings
        if 'relation_mapping' in new:
            if 'relation_mapping' not in merged:
                merged['relation_mapping'] = {}
            merged['relation_mapping'].update(new['relation_mapping'])
        
        # Merge entity mappings
        if 'entity_mapping' in new:
            if 'entity_mapping' not in merged:
                merged['entity_mapping'] = {}
            merged['entity_mapping'].update(new['entity_mapping'])
        
        # Combine failed relations
        if 'failed_relations' in new:
            if 'failed_relations' not in merged:
                merged['failed_relations'] = []
            merged['failed_relations'].extend(new['failed_relations'])
            # Remove duplicates
            merged['failed_relations'] = list(set(merged['failed_relations']))
        
        return merged
    
    def rebuild_knowledge_graph(self) -> Tuple[nx.Graph, str]:
        """Rebuild the knowledge graph from merged canonical triples"""
        canonical_triples_path = os.path.join(self.company_dir, 'canonical_triples.json')
        
        if not os.path.exists(canonical_triples_path):
            raise FileNotFoundError(f"No canonical triples found for {self.company_name}")
        
        # Load canonical triples
        with open(canonical_triples_path, 'r') as f:
            canonical_triples = json.load(f)
        
        # Convert to DataFrame format expected by visualization
        triples_df = pd.DataFrame(canonical_triples)
        if 'subject' in triples_df.columns and 'object' in triples_df.columns:
            triples_df = triples_df.rename(columns={
                'subject': 'node_1', 
                'object': 'node_2', 
                'predicate': 'edge'
            })
        
        # Build and visualize knowledge graph
        from service.visulization import build_and_visualize_knowledge_graph
        output_dir = os.path.join(self.company_dir, "graph_output")
        
        G, graphml_path = build_and_visualize_knowledge_graph(triples_df, output_dir)
        
        logger.info(f"Rebuilt knowledge graph for {self.company_name}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        
        return G, graphml_path
    
    def get_company_summary(self) -> Dict[str, Any]:
        """Get summary of company data"""
        canonical_triples_path = os.path.join(self.company_dir, 'canonical_triples.json')
        
        summary = {
            "company_name": self.company_name,
            "total_sources": len(self.sources.get("processed_sources", {})),
            "sources": list(self.sources.get("processed_sources", {}).keys()),
            "last_updated": self.sources.get("last_updated"),
            "canonical_triples": 0,
            "graph_exists": False
        }
        
        # Count canonical triples
        if os.path.exists(canonical_triples_path):
            try:
                with open(canonical_triples_path, 'r') as f:
                    canonical_triples = json.load(f)
                    summary["canonical_triples"] = len(canonical_triples)
            except:
                pass
        
        # Check if graph exists
        graphml_path = os.path.join(self.company_dir, "graph_output", "knowledge_graph.graphml")
        summary["graph_exists"] = os.path.exists(graphml_path)
        
        return summary
    
    def clear_company_data(self):
        """Clear all data for this company (useful for fresh start)"""
        import shutil
        
        if os.path.exists(self.company_dir):
            shutil.rmtree(self.company_dir)
            logger.info(f"Cleared all data for company: {self.company_name}")
        
        # Reinitialize
        os.makedirs(self.company_dir, exist_ok=True)
        os.makedirs(os.path.join(self.company_dir, 'graph_output'), exist_ok=True)
        self.sources = {
            "company_name": self.company_name,
            "processed_sources": {},
            "last_updated": None,
            "total_pdfs": 0
        }


def get_company_manager(company_name: str) -> CompanyDataManager:
    """Get a company data manager instance"""
    company_dir = os.path.join("companies", company_name)
    return CompanyDataManager(company_name, company_dir)


def list_processed_companies() -> List[Dict[str, Any]]:
    """List all processed companies with their summaries"""
    companies_dir = "companies"
    companies = []
    
    if not os.path.exists(companies_dir):
        return companies
    
    for company_name in os.listdir(companies_dir):
        company_path = os.path.join(companies_dir, company_name)
        if os.path.isdir(company_path) and company_name != "_GLOBAL":
            try:
                manager = CompanyDataManager(company_name, company_path)
                summary = manager.get_company_summary()
                companies.append(summary)
            except Exception as e:
                logger.warning(f"Could not get summary for {company_name}: {e}")
    
    return companies


def clear_all_company_data():
    """Clear data for all companies (nuclear option)"""
    import shutil
    companies_dir = "companies"
    
    if os.path.exists(companies_dir):
        shutil.rmtree(companies_dir)
        logger.info("Cleared all company data")


# Example usage:
# manager = get_company_manager("APPLE")
# success = manager.add_source_data(pdf_path, normalized_triples, canonical_triples, source_chunks, schema_info)
# if success:
#     G, graphml_path = manager.rebuild_knowledge_graph()
# summary = manager.get_company_summary()

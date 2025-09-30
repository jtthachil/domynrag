import streamlit as st
import os
import tempfile
import json
import pandas as pd
import base64
from pathlib import Path
import networkx as nx
from pyvis.network import Network
from collections import Counter
from py2neo import Graph

from utils.pdf_splitter import extract_text_from_pdf, chunk_text_with_tables
from service.triples_generation import parallel_process_chunks, normalize_and_deduplicate_triples
from service.triple_canonicalize import canonicalize_schema, parallel_schema_processing, canonicalize_entities
from service.visulization import visualize_chunks, build_and_visualize_knowledge_graph
from utils.prompts import extraction_system_prompt
from utils.graph_builder import create_graph
from rag_service.retriever import query_graph_rag
from rag_service.vector_store import build_company_faiss_indices
from rag_service.agent import agentic_graph_rag
from config.settings import DATA_DIR, NEO4J_BOLT_URI, NEO4J_USER, NEO4J_PASSWORD
from service.graphdb_export import export_networkx_to_neo4j

st.set_page_config(
    page_title="Domyn - RAG,KG",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp {
        max-width: 100%;
        padding: 1rem;
    }
    .graph-container {
        border: 1px solid #ddd;
        border-radius: 5px;
        padding: 10px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 15px;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 5px;
    }
    .progress-container {
        margin: 20px 0;
        padding: 15px;
        border-radius: 5px;
        background-color: #f8f9fa;
    }
    </style>
""", unsafe_allow_html=True)

def generate_html_visualization(graph_to_render: nx.Graph, output_path: str):
    """Generate an HTML visualization of the provided graph using pyvis."""
    if graph_to_render.number_of_nodes() == 0:
        print("Warning: Graph to render is empty. Cannot generate visualization.")
        with open(output_path, 'w') as f:
            f.write("<html><body>Graph is empty or filtered out.</body></html>")
        return False
    
    try:
        # Create a pyvis network
        net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black", directed=graph_to_render.is_directed())
        
        # Add nodes from the subgraph
        for node in graph_to_render.nodes():
            # title = f"{node}\nDegree: {G.degree(node)}" # Example title
            net.add_node(node, label=str(node), title=str(node))
        
        # Add edges from the subgraph
        for source, target, data in graph_to_render.edges(data=True):
            relation = data.get('edge', data.get('relation', ''))
            net.add_edge(source, target, title=str(relation), label=str(relation))
        
        net.set_options("""
        {
            "nodes": {
                "font": {"size": 12, "face": "Tahoma"}
            },
            "edges": {
                "color": {"inherit": false},
                "smooth": {"type": "continuous", "forceDirection": "none"},
                "font": {"size": 10, "align": "middle"},
                "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}}
            },
            "physics": {
                "enabled": true,
                "solver": "forceAtlas2Based",
                "forceAtlas2Based": {
                    "gravitationalConstant": -50,
                    "centralGravity": 0.01,
                    "springLength": 100,
                    "springConstant": 0.08
                },
                "stabilization": {"iterations": 1000}
            },
            "interaction": {"navigationButtons": true, "keyboard": true}
        }
        """)
        
        # Save the graph
        net.save_graph(output_path)
        return True
    except Exception as e:
        st.error(f"Error generating HTML visualization: {str(e)}")
        return False

def process_pdf(uploaded_file):
    """Process an uploaded PDF file and create a knowledge graph with company-level deduplication."""
    company_name = os.path.splitext(uploaded_file.name)[0].split('_')[0].upper()
    
    # Initialize company data manager for proper deduplication
    from service.company_deduplication import get_company_manager
    company_manager = get_company_manager(company_name)
    
    # Create company directory structure
    company_dir = os.path.join("companies", company_name)
    output_dir = os.path.join(company_dir, "graph_output")
    os.makedirs(company_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Define path for normalized triples cache
    normalized_triples_path = os.path.join(company_dir, 'normalized_triples.json')

    normalized_triples = None
    progress = st.container()
    
    with progress:
        st.markdown('<div class="progress-container">', unsafe_allow_html=True)

        # Check if normalized triples already exist
        if os.path.exists(normalized_triples_path):
            st.info(f"Found existing normalized triples: {normalized_triples_path}. Loading...")
            try:
                with open(normalized_triples_path, 'r') as f:
                    normalized_triples = json.load(f)
                st.success(f"✅ Loaded {len(normalized_triples)} normalized triples from cache.")
                st.info("Skipping Steps 1-4 (Extraction, Chunking, Triple Generation, Normalization)")
            except Exception as e:
                st.error(f"Error loading normalized triples from cache: {str(e)}")
                st.warning("Proceeding with full processing pipeline.")
                normalized_triples = None 
 
        if normalized_triples is None:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                pdf_path = tmp_file.name

            # Step 1: Extract text
            with st.spinner('Extracting text from PDF...'):
                text = extract_text_from_pdf(pdf_path)
                st.success('✅ Text extraction complete')
            
            # Step 2: Chunk text
            with st.spinner('Chunking text...'):
                chunks = chunk_text_with_tables(text)
                st.success(f'✅ Text split into {len(chunks)} chunks')
                
               
                try:
                    chunks_path = os.path.join(company_dir, 'source_chunks.json')
                    # Store as dict {index: text} for easier lookup later
                    chunks_dict = {i: chunk_text for i, chunk_text in enumerate(chunks)} 
                    with open(chunks_path, 'w', encoding='utf-8') as f:
                        json.dump(chunks_dict, f, indent=2, ensure_ascii=False)
                    st.info(f"Saved source text chunks to {chunks_path}")
                except Exception as e:
                    st.error(f"Error saving source chunks: {str(e)}")
                
                with st.expander("View chunk details"):
                    visualize_chunks(chunks)
            
            # Step 3: Process chunks
            with st.spinner('Processing chunks...'):
                all_triples, all_failures = parallel_process_chunks(
                    chunks, 
                    extraction_system_prompt,
                    company_name,
                    batch_size=4, 
                    max_workers=4
                )
                st.success(f'✅ Extracted {len(all_triples)} triples')
                if all_failures:
                    st.warning(f'⚠️ {len(all_failures)} chunks failed processing')
            
            # Step 4: Normalize and deduplicate triples
            with st.spinner('Normalizing and deduplicating triples...'):
                normalized_triples = normalize_and_deduplicate_triples(all_triples)
                st.success(f'✅ Normalized to {len(normalized_triples)} unique triples')

                try:
                    with open(normalized_triples_path, 'w') as f:
                        json.dump(normalized_triples, f, indent=2)
                    st.info(f"Saved normalized triples to {normalized_triples_path}")
                except Exception as e:
                    st.error(f"Error saving normalized triples: {str(e)}")
            
            os.unlink(pdf_path)

        if normalized_triples is None:
             st.error("Critical error: Normalized triples could not be obtained. Aborting.")
             st.markdown('</div>', unsafe_allow_html=True)
             return None, None, None, None 


        # Step 5: Define schema
        with st.spinner('Defining schema...'):
            relation_definitions, failed_relations = parallel_schema_processing(
                normalized_triples,
                max_workers=4
            )
            st.success('✅ Schema definition complete')
            if failed_relations:
                st.warning(f'⚠️ Failed to define {len(failed_relations)} relations')
        
        # Step 6: Canonicalize schema
        with st.spinner('Canonicalizing schema...'):
            canonical_triples, canonical_relation_map = canonicalize_schema(
                normalized_triples,
                relation_definitions
            )
            st.success('✅ Schema canonicalization complete')
            
        # Step 7: Canonicalize entities
        with st.spinner('Canonicalizing entities...'):
            canonical_triples, canonical_entity_map = canonicalize_entities(
                canonical_triples,
                similarity_threshold=0.94
            )
            st.success('✅ Entity canonicalization complete')
            
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Use company manager to handle deduplication and merging
    chunks_path = os.path.join(company_dir, 'source_chunks.json')
    source_chunks = {}
    if os.path.exists(chunks_path):
        try:
            with open(chunks_path, 'r', encoding='utf-8') as f:
                source_chunks = json.load(f)
        except Exception as e:
            st.warning(f"Could not load source chunks: {e}")
    
    # Prepare schema information
    schema_info = {
        'relation_definitions': relation_definitions,
        'relation_mapping': canonical_relation_map,
        'entity_mapping': canonical_entity_map,
        'failed_relations': failed_relations
    }
    
    # Add data to company manager (handles deduplication)
    with st.spinner('Merging with existing company data...'):
        pdf_path = f"uploaded_{uploaded_file.name}"  # Create a pseudo-path for uploaded files
        data_added = company_manager.add_source_data(
            pdf_path=pdf_path,
            normalized_triples=normalized_triples,
            canonical_triples=canonical_triples,
            source_chunks=source_chunks,
            schema_info=schema_info
        )
        
        if data_added:
            st.success('✅ Data merged with existing company knowledge')
        else:
            st.info('ℹ️ This PDF was already processed for this company')
    
    # Rebuild knowledge graph from merged data
    with st.spinner('Building consolidated knowledge graph...'):
        try:
            G, graphml_path = company_manager.rebuild_knowledge_graph()
            st.success(f'✅ Consolidated knowledge graph created ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)')
            
            # Create HTML visualization if needed
            html_path = os.path.join(output_dir, "knowledge_graph_interactive.html")
            if not os.path.exists(html_path):
                st.info("Creating custom interactive visualization...")
                success = generate_html_visualization(G, html_path)
                if success:
                    st.success("✅ Custom visualization created")
                else:
                    st.warning("Failed to create custom visualization. You can still view the graph structure.")
        except Exception as e:
            st.error(f"Error building consolidated graph: {e}")
            # Fallback to individual processing
            triples_df = pd.DataFrame(canonical_triples)
            if 'subject' in triples_df.columns and 'object' in triples_df.columns:
                triples_df = triples_df.rename(columns={'subject': 'node_1', 'object': 'node_2', 'predicate': 'edge'})
            elif 'head' in triples_df.columns and 'tail' in triples_df.columns:
                triples_df = triples_df.rename(columns={'head': 'node_1', 'tail': 'node_2', 'relation': 'edge'})
            
            G, graphml_path = build_and_visualize_knowledge_graph(triples_df, output_dir)
    
    # Show company summary
    summary = company_manager.get_company_summary()
    with st.expander(" Company Data Summary"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Sources", summary['total_sources'])
        with col2:
            st.metric("Total Triples", summary['canonical_triples'])
        with col3:
            st.metric("Graph Available", "Yes" if summary['graph_exists'] else "No")
        
        if summary['sources']:
            st.write("**Processed Sources:**")
            for source in summary['sources']:
                st.write(f"- {source}")
    
    return company_name, G, canonical_triples, schema_info

def display_graph_metrics(G):
    """Display key metrics about the knowledge graph."""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Nodes", f"{G.number_of_nodes():,}")
    
    with col2:
        st.metric("Edges", f"{G.number_of_edges():,}")
    
    with col3:
        n_relations = len(set(nx.get_edge_attributes(G, 'edge').values()))
        st.metric("Unique Relations", f"{n_relations:,}")
    
    with col4:
        density = nx.density(G)
        st.metric("Graph Density", f"{density:.6f}")

def get_available_companies():
    """Get list of companies with processed data."""
    companies_dir = "companies"
    if not os.path.exists(companies_dir):
        os.makedirs(companies_dir)
    return [d for d in os.listdir(companies_dir) 
            if os.path.isdir(os.path.join(companies_dir, d)) and d != "_GLOBAL"]

@st.cache_data
def load_company_data(company_name):
    """Load processed data for a company."""
    company_dir = os.path.join("companies", company_name)
    graph_output_dir = os.path.join(company_dir, "graph_output")
    
    try:
        # Load canonical triples
        with open(os.path.join(company_dir, 'canonical_triples.json'), 'r') as f:
            canonical_triples = json.load(f)
        
        # Load schema info
        with open(os.path.join(company_dir, 'schema_info.json'), 'r') as f:
            schema_info = json.load(f)
        
        # Load graph
        graphml_path = os.path.join(graph_output_dir, 'knowledge_graph.graphml')
        if os.path.exists(graphml_path):
            #print(f"CACHE MISS/RECOMPUTE: Loading graph for {company_name} from {graphml_path}")
            G = nx.read_graphml(graphml_path)
            return G, canonical_triples, schema_info
        else:
            st.error(f"No graph found at {graphml_path}")
            return None, canonical_triples, schema_info
            
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None

def display_graph_analysis(G):
    """Display analysis of the graph structure."""
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top Connected Entities")
        degrees = dict(G.degree())
        top_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
        for node, degree in top_nodes:
            st.write(f"- {node}: {degree} connections")
    
    with col2:
        st.subheader("Most Common Relations")
        relations = [d.get('edge', d.get('relation', '')) for _, _, d in G.edges(data=True)]
        relation_counts = Counter(relations)
        for rel, count in relation_counts.most_common(10):
            st.write(f"- {rel}: {count} occurrences")

def main():
    st.title("DomynRAGKG")
    
    # Sidebar
    st.sidebar.title("Controls")
    
    # Get available companies
    available_companies = get_available_companies()
    
    # File upload section
    st.sidebar.header("Process New Document")
    uploaded_file = st.sidebar.file_uploader("Upload a PDF file (format: TICKER_10k.pdf)", type=['pdf'])
    
    # Process from local data dir (batch)
    st.sidebar.header("Process from Data Folder")
    st.sidebar.caption(f"Current data dir: {DATA_DIR}")
    selected_local_file = None
    try:
        if os.path.isdir(DATA_DIR):
            # Recursively list PDFs relative to DATA_DIR
            rel_paths = []
            for root, _, files in os.walk(DATA_DIR):
                for fn in files:
                    if fn.lower().endswith('.pdf'):
                        abs_path = os.path.join(root, fn)
                        rel_path = os.path.relpath(abs_path, DATA_DIR)
                        rel_paths.append(rel_path)
            rel_paths.sort()
            selected_local_file = st.sidebar.selectbox("Pick a local 10-K PDF", [""] + rel_paths, index=0)
    except Exception:
        pass
    
    if uploaded_file or selected_local_file:
        if uploaded_file:
            company_name = os.path.splitext(uploaded_file.name)[0].split('_')[0].upper()
            pdf_path_override = None
            st.sidebar.info(f"Detected company ticker: {company_name}")
        else:
            file_name = selected_local_file
            if not file_name:
                company_name = None
                pdf_path_override = None
            else:
                company_name = os.path.splitext(os.path.basename(file_name))[0].split('_')[0].upper()
                pdf_path_override = os.path.join(DATA_DIR, file_name)
        
        if st.sidebar.button("Process PDF"):
            if company_name in available_companies:
                st.sidebar.info(f"Company {company_name} already exists. New data will be merged with existing data.")
            if pdf_path_override:
                # Simulate upload route by reading file
                with open(pdf_path_override, 'rb') as f:
                    file_content = f.read()
                class _Tmp:
                    name = os.path.basename(pdf_path_override)
                    def getvalue(self_inner):
                        return file_content
                fake_upload = _Tmp()
                company_name, G, triples, schema_info = process_pdf(fake_upload)
            else:
                company_name, G, triples, schema_info = process_pdf(uploaded_file)
            if company_name:
                st.success(f"Successfully processed {company_name} data!")
                with st.spinner("Building FAISS indices (triples, chunks, nodes)..."):
                    build_company_faiss_indices(company_name)
                st.success("Vector indices built.")
                st.rerun()
            else:
                st.error("Processing failed. Please check logs or try again.")
    
    # Company selection for viewing
    if available_companies:
        st.sidebar.header("View Existing Graphs")
        selected_company = st.sidebar.selectbox(
            "Choose a company to view",
            [""] + available_companies,
            format_func=lambda x: "Select a company..." if x == "" else x
        )
        
        if selected_company:
            # Load data (cached)
            G, triples, schema_info = load_company_data(selected_company)
            
            if G is not None and triples is not None:
                # Display metrics
                display_graph_metrics(G)
                
                # Create tabs
                tab_titles = ["Graph Details", "Triple Values", "Schema", "RAG QA", "Export to Neo4j", "Global QA (Preindexed)", "Neo4j Cypher Query", "Evaluation", "How It Works"]
                tabs = st.tabs(tab_titles)
                
                # Tab 1: Graph Visualization (Neo4j Recommended)
                with tabs[0]:
                    st.header("KG Viz")
                    
                    if G.number_of_nodes() == 0:
                        st.warning("Graph is empty. Cannot display visualization.")
                    else:
                        st.info(f" **Graph Stats**: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
                        
                        # Recommend Neo4j for better performance
                        st.markdown("""
                        ###  **Recommended: Use Neo4j Browser for Visualization**
                        
                        **Why Neo4j is better:**
                        -  **10x faster** than HTML rendering
                        -  **Interactive exploration** with zoom/pan/search
                        -  **Query-based filtering** instead of loading everything
                        -  **No memory issues** with large graphs
                        
                        **Steps:**
                        1. Export your data using the "Export to Neo4j" tab
                        2. Open Neo4j Browser: http://localhost:7474
                        3. Run queries like: `MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 50`
                        """)
                        
                        # HTML visualization commented out for performance
                        # with st.expander(" Legacy HTML Visualization (Slow - Not Recommended - Explore First)"):
                        #     st.warning("HTML visualization is disabled for performance. Large graphs (1000+ nodes) can freeze your browser.")
                            
                        #     if st.checkbox("Enable HTML visualization anyway (may be slow)"):
                        #         # --- Add Degree Slider --- 
                        #         max_degree = 0
                        #         if G.number_of_nodes() > 0:
                        #             degrees = [d for n, d in G.degree()]
                        #             if degrees:
                        #                 max_degree = max(degrees)
                                
                        #         # Set slider range dynamically, but cap max reasonablely
                        #         slider_max = min(max_degree, 50) 
                        #         min_degree = st.slider("Filter nodes by minimum degree:", min_value=0, max_value=slider_max, value=5, step=1)
                                
                        #         # --- Filter Graph --- 
                        #         nodes_to_keep = [n for n, d in G.degree() if d >= min_degree]
                        #         subgraph = G.subgraph(nodes_to_keep)
                                
                        #         if subgraph.number_of_nodes() > 200:
                        #             st.error(f"Subgraph too large ({subgraph.number_of_nodes()} nodes). Increase minimum degree to reduce size.")
                        #         else:
                        #             st.info(f"Displaying subgraph with {subgraph.number_of_nodes()} nodes and {subgraph.number_of_edges()} edges (min degree = {min_degree}).")
                                    
                        #             # --- Generate and Display HTML for Subgraph --- 
                        #             # Use a temporary file for the visualization
                        #             with tempfile.NamedTemporaryFile(delete=False, suffix='.html') as tmp_file:
                        #                 html_path = tmp_file.name
                                    
                        #             success = generate_html_visualization(subgraph, html_path) # Pass subgraph here
                                    
                        #             if success and os.path.exists(html_path):
                        #                 try:
                        #                     with open(html_path, 'r', encoding='utf-8') as f:
                        #                         html_content = f.read()
                        #                     st.components.v1.html(html_content, height=800, scrolling=True)
                        #                 except Exception as e:
                        #                     st.error(f"Error reading visualization file: {e}")
                        #                 finally:
                        #                     # Clean up temporary file
                        #                     try:
                        #                         os.unlink(html_path)
                        #                     except OSError as e:
                        #                         print(f"Error deleting temp file {html_path}: {e}")
                        #             elif not success:
                        #                 st.error("Failed to generate visualization for the subgraph.")
                        #             else: 
                        #                 st.error("Visualization file was not created.")
                        #             if os.path.exists(html_path):
                        #                 os.unlink(html_path)

                    # --- Graph analysis section (Operates on Full Graph G) --- 
                    with st.expander("Graph Analysis (Full Graph)"):
                        display_graph_analysis(G) # Analyze the original full graph
                
                # Tab 2: Triple Explorer
                with tabs[1]:
                    st.header("Triple Values")
                    
                    # Search functionality
                    search_term = st.text_input("Search triples", "")
                    
                    # Filter triples based on search
                    filtered_triples = triples
                    if search_term:
                        filtered_triples = [t for t in triples 
                                          if (search_term.lower() in t.get('subject', '').lower() 
                                              or search_term.lower() in t.get('predicate', '').lower() 
                                              or search_term.lower() in t.get('object', '').lower())]
                    
                    # Display as dataframe
                    triples_df = pd.DataFrame(filtered_triples)
                    st.dataframe(triples_df, use_container_width=True)
                    
                    # Export functionality
                    if st.button("Export to CSV"):
                        csv = triples_df.to_csv(index=False)
                        b64 = base64.b64encode(csv.encode()).decode()
                        href = f'<a href="data:file/csv;base64,{b64}" download="{selected_company}_triples.csv">Download CSV</a>'
                        st.markdown(href, unsafe_allow_html=True)
                
                # Tab 3: Schema Info
                with tabs[2]:
                    st.header("Schema")
                    
                    # Relation definitions
                    st.subheader("Relation Def")
                    if schema_info and 'relation_definitions' in schema_info:
                        relations_df = pd.DataFrame([
                            {"Relation": k, "Definition": v} 
                            for k, v in schema_info['relation_definitions'].items()
                        ])
                        st.dataframe(relations_df, use_container_width=True)
                    
                    # Canonical mappings
                    st.subheader("Canonical Mappings")
                    if schema_info and 'relation_mapping' in schema_info:
                        mappings_df = pd.DataFrame([
                            {"Original": k, "Canonical": v} 
                            for k, v in schema_info['relation_mapping'].items()
                        ])
                        st.dataframe(mappings_df, use_container_width=True)
                    
                    # Failed relations
                    if schema_info and 'failed_relations' in schema_info and schema_info['failed_relations']:
                        st.subheader("Failed Relations")
                        st.warning(f"The following {len(schema_info['failed_relations'])} relations failed to process:")
                        st.write(schema_info['failed_relations'])

                # Tab 4: RAG QA - Enhanced Conversational
                with tabs[3]:
                    st.header(f"💬 Conversational QA: {selected_company}")
                    
                    # Import conversational agent
                    from rag_service.conversational_agent import get_company_agent
                    
                    # Get agent for this company
                    agent = get_company_agent(selected_company)
                    
                    # Conversation summary
                    summary = agent.get_conversation_summary()
                    if summary["total_turns"] > 0:
                        with st.expander(f"📊 Conversation Summary ({summary['total_turns']} turns)"):
                            col1, col2 = st.columns(2)
                            with col1:
                                if summary["temporal_entities"]:
                                    st.write("**Temporal Entities Discussed:**")
                                    st.write(", ".join(summary["temporal_entities"][:10]))
                            with col2:
                                st.write(f"**Last Question:** {summary['last_question'][:100]}...")
                            
                            # Clear conversation button
                            if st.button("🗑️ Clear Conversation History", key="clear_company_conv"):
                                agent.clear_conversation()
                                st.rerun()
                    
                    # Optional Neo4j filters
                    with st.expander("🔧 Advanced Retrieval Options"):
                        ent_types_str = st.text_input("Allowed entity labels (comma-separated)", value="", key="rag_entity_types")
                        rel_types_str = st.text_input("Preferred relationship types (comma-separated)", value="", key="rag_rel_types")
                        allowed_entity_types = [t.strip() for t in ent_types_str.split(',') if t.strip()]
                        preferred_rel_types = [t.strip() for t in rel_types_str.split(',') if t.strip()]
                    
                    # Chat interface
                    st.subheader("💬 Ask Questions")
                    
                    # Display conversation history
                    if agent.conversation_history:
                        st.write("**Recent Conversation:**")
                        for i, turn in enumerate(agent.conversation_history[-3:], 1):  # Show last 3 turns
                            with st.container():
                                st.markdown(f"**Q{len(agent.conversation_history)-3+i}:** {turn.question}")
                                
                                # Show temporal context if available
                                if turn.temporal_entities:
                                    st.caption(f"🕒 Temporal: {', '.join(turn.temporal_entities[:5])}")
                                
                                # Show answer with reasoning
                                if "🔗 **Reasoning Chain:**" in turn.answer:
                                    # Split answer into parts
                                    parts = turn.answer.split("🔗 **Reasoning Chain:**")
                                    st.markdown(parts[0])
                                    
                                    if len(parts) > 1:
                                        with st.expander("🔗 View Reasoning Chain"):
                                            reasoning_part = parts[1].split("⏱️ **Timeline Insights:**")[0] if "⏱️ **Timeline Insights:**" in parts[1] else parts[1]
                                            st.markdown("🔗 **Reasoning Chain:**" + reasoning_part)
                                            
                                            if "⏱️ **Timeline Insights:**" in parts[1]:
                                                timeline_part = parts[1].split("⏱️ **Timeline Insights:**")[1]
                                                st.markdown("⏱️ **Timeline Insights:**" + timeline_part)
                                else:
                                    st.markdown(turn.answer)
                                
                                st.divider()
                    
                    # Question input
                    user_question = st.text_area("Ask a question (builds on conversation history):", key=f"conv_rag_question_{selected_company}", height=100)
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        if st.button("Ask", key=f"ask_conv_rag_{selected_company}") and user_question:
                            with st.spinner("Analyzing with conversation context and temporal reasoning..."):
                                try:
                                    answer, context, metadata = agent.ask_conversational(
                                        user_question, 
                                        company_name=selected_company,
                                        is_global=False,
                                        companies_dir="companies",
                                        neo4j_bolt=NEO4J_BOLT_URI,
                                        neo4j_user=NEO4J_USER,
                                        neo4j_password=NEO4J_PASSWORD,
                                        neo4j_db=None,
                                        allowed_entity_types=allowed_entity_types if allowed_entity_types else None,
                                        preferred_rel_types=preferred_rel_types if preferred_rel_types else None,
                                    )
                                except Exception as e:
                                    st.error(f"🔧 DEBUG: Agent call failed: {str(e)}")
                                    answer = f"Error: {str(e)}"
                                    context = "No context due to error"
                                    metadata = {}
                            
                            #st.write("🔧 DEBUG: Agent call completed successfully!")
                            #st.write(f"🔧 DEBUG: Answer type: {type(answer)}, length: {len(str(answer))}")
                            
                            # Debug: Check if parsing will work
                            #st.write("🔧 DEBUG: Checking agent response format...")
                            #st.write(f"🔧 DEBUG: Contains reasoning chain marker: {'🔗 **Reasoning Chain:**' in answer}")
                            #st.write(f"🔧 DEBUG: Answer preview: {answer[:200]}...")
                            
                            # Parse and display agent response with evaluation inserted
                            if "🔗 **Reasoning Chain:**" in answer:
                                # Split the response to insert evaluation after the Answer section
                                parts = answer.split("🔗 **Reasoning Chain:**")
                                main_answer_section = parts[0].strip()
                                reasoning_section = "🔗 **Reasoning Chain:**" + parts[1] if len(parts) > 1 else ""
                                
                                #st.write(f"🔧 DEBUG: Successfully parsed - Main section length: {len(main_answer_section)}")
                                #st.write(f"🔧 DEBUG: Reasoning section length: {len(reasoning_section)}")
                                
                                # Display main answer section (includes Temporal Context + Answer)
                                st.markdown("**🤖 Enhanced Answer:**")
                                st.markdown(main_answer_section)
                                
                                # Insert QA Pipeline Evaluation
                                #st.write("🔧 DEBUG: About to run evaluation...")
                                try:
                                    from eval.qa_pipeline.qa_metrics import evaluate_qa_response
                                    #st.write("🔧 DEBUG: Import successful")
                                    eval_summary = evaluate_qa_response(
                                        query=user_question,
                                        response=main_answer_section,
                                        context={"retrieval_context": context},
                                        reasoning_chain=metadata.get("reasoning_steps", [])
                                    )
                                    #st.write("🔧 DEBUG: Evaluation completed")
                                    with st.expander("📊 Response Quality Analysis"):
                                        st.markdown(eval_summary)
                                        
                                        # Human Feedback Section
                                        st.divider()
                                        st.subheader("👤 Human Feedback")
                                        
                                        col_feedback1, col_feedback2 = st.columns([1, 3])
                                        with col_feedback1:
                                            # Thumbs up/down feedback
                                            feedback_col1, feedback_col2 = st.columns(2)
                                            with feedback_col1:
                                                thumbs_up = st.button("👍", key=f"thumbs_up_{selected_company}_{hash(user_question)}")
                                            with feedback_col2:
                                                thumbs_down = st.button("👎", key=f"thumbs_down_{selected_company}_{hash(user_question)}")
                                        
                                        with col_feedback2:
                                            # Comment box
                                            feedback_comment = st.text_area(
                                                "Optional feedback comment:",
                                                placeholder="What could be improved? What was particularly good?",
                                                key=f"feedback_comment_{selected_company}_{hash(user_question)}",
                                                height=80
                                            )
                                        
                                        # Process feedback
                                        if thumbs_up or thumbs_down:
                                            feedback_score = 1.0 if thumbs_up else 0.0
                                            if feedback_comment or thumbs_up or thumbs_down:
                                                # TODO: Store feedback in database/file for analysis
                                                st.success(f"✅ Feedback recorded: {'👍 Positive' if thumbs_up else '👎 Negative'}")
                                                if feedback_comment:
                                                    st.info(f"💬 Comment: {feedback_comment}")
                                                
                                                # Log feedback (placeholder for future database integration)
                                                import logging
                                                logging.info(f"Human feedback - Score: {feedback_score}, Comment: {feedback_comment}, Query: {user_question[:50]}...")
                                
                                except Exception as e:
                                    # Show error for debugging instead of silent fail
                                    st.error(f"⚠️ Evaluation module error: {str(e)}")
                                    st.info("💡 The response evaluation feature is temporarily unavailable.")
                                
                                # Display reasoning chain
                                if reasoning_section:
                                    with st.expander("🔗 View Reasoning Chain"):
                                        st.markdown(reasoning_section)
                            else:
                                # Fallback: display full answer if parsing fails
                                st.markdown("**🤖 Enhanced Answer with :**")
                                st.markdown(answer)
                            
                            # Show metadata
                            if metadata["temporal_entities"]:
                                st.info(f"🕒 **Temporal Entities Found:** {', '.join(metadata['temporal_entities'])}")
                            
                            if metadata["has_conversation_context"]:
                                st.success(f"💬 **Building on conversation** (Turn {metadata['conversation_turn']})")
                            
                            # Show retrieved context
                            with st.expander("📚 View Retrieved Context"):
                                st.text(context)
                            
                            # Add conversation input again for next question
                            st.divider()
                            st.subheader("💬 Continue Conversation")
                            next_question = st.text_area(
                                "Ask a follow-up question:", 
                                key=f"next_conv_rag_question_{selected_company}_{len(agent.conversation_history)}", 
                                height=100,
                                placeholder="Your question will build on the conversation above..."
                            )
                            if st.button("🚀 Ask Follow-up", key=f"ask_followup_{selected_company}_{len(agent.conversation_history)}") and next_question:
                                st.rerun()
                    
                    with col2:
                        # Export conversation
                        if agent.conversation_history:
                            if st.button("📥 Export Chat", key=f"export_company_conv_{selected_company}"):
                                from datetime import datetime
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                export_path = f"conversations/{selected_company}_conversation_{timestamp}.json"
                                import os
                                os.makedirs("conversations", exist_ok=True)
                                agent.export_conversation(export_path)
                                st.success(f"💾 Exported to {export_path}")
                                
                                # Also create a download button for immediate download
                                with open(export_path, 'r', encoding='utf-8') as f:
                                    chat_data = f.read()
                                st.download_button(
                                    label="⬇️ Download Chat File",
                                    data=chat_data,
                                    file_name=f"{selected_company}_chat_{timestamp}.json",
                                    mime="application/json",
                                    key=f"download_company_conv_{selected_company}_{timestamp}"
                                )
                    
                    # Help section
                    with st.expander("💡 Conversational QA Tips"):
                        st.markdown("""
                        **🚀 Enhanced Features:**
                        - **Memory**: Each question builds on previous conversation
                        - **Temporal Reasoning**: Automatically identifies time-based patterns
                        - **Reasoning Chain**: Shows step-by-step analysis
                        - **Context Integration**: Connects related questions across turns
                        
                        **📝 Example Questions:**
                        1. "What was Apple's revenue in 2020?"
                        2. "How did it change compared to 2019?" *(builds on previous)*
                        3. "What factors drove that change?" *(continues the analysis)*
                        4. "Show me the quarterly breakdown" *(temporal focus)*
                        
                        **🕒 Temporal Features:**
                        - Automatically detects years, quarters, trends
                        - Highlights temporal relationships
                        - Shows timeline insights
                        - Connects time-based questions
                        """)

                # Tab 5: Export to Neo4j (optional)
                with tabs[4]:
                    st.header("Export Graph to Neo4j (Optional)")
                    
                    st.markdown("""
                    Export the current company's knowledge graph to Neo4j for better visualization and querying.
                    
                    **Benefits:**
                    - 🚀 **10x faster** graph visualization
                    - 🔍 **Interactive exploration** with Neo4j Browser
                    - 📊 **Advanced querying** with Cypher
                    - 💾 **Persistent storage** across sessions
                    """)
                    
                    # Connection settings
                    st.subheader("Neo4j Connection")
                    bolt = st.text_input("Bolt URI", value=NEO4J_BOLT_URI or "bolt://localhost:7687", 
                                        help="Neo4j Bolt connection URI", key="neo4j_bolt_export")
                    user = st.text_input("Username", value=NEO4J_USER or "neo4j", key="neo4j_user_export")
                    pwd = st.text_input("Password", value=NEO4J_PASSWORD or "", type="password", key="neo4j_pwd_export")
                    
                    # Export options
                    st.subheader("Export Options")
                    clear_existing = st.checkbox("Clear existing relationships for this company", 
                                                help="Remove existing data for this company before export")
                    
                    # Export button
                    if st.button("Export to Neo4j", type="primary", key="export_neo4j_main"):
                        if not all([bolt, user, pwd]):
                            st.error("Please fill in all connection details")
                        else:
                            try:
                                with st.spinner("Exporting to Neo4j..."):
                                    if clear_existing:
                                        from service.graphdb_export import clear_company_relationships
                                        clear_company_relationships(bolt, user, pwd, selected_company)
                                        st.info(f"Cleared existing relationships for {selected_company}")
                                    
                                    export_networkx_to_neo4j(G, bolt, user, pwd)
                                    
                                    st.success(f"✅ Export complete! {selected_company} graph exported to Neo4j.")
                                    
                                    # Next steps
                                    st.markdown("""
                                    ### 🌐 Next Steps:
                                    1. **Open Neo4j Browser**: http://localhost:7474
                                    2. **Login** with your credentials
                                    3. **Try these queries**:
                                    ```cypher
                                    // Count all nodes
                                    MATCH (n) RETURN count(n)
                                    
                                    // Show sample graph
                                    MATCH (n)-[r]->(m) RETURN n,r,m LIMIT 50
                                    
                                    // Find specific entities
                                    MATCH (n:Entity) WHERE n.name CONTAINS 'revenue' RETURN n
                                    ```
                                    """)
                                    
                            except Exception as e:
                                st.error(f"❌ Export failed: {e}")
                                st.info("Make sure Neo4j is running and credentials are correct")
                    
                    # Graph info
                    st.info(f"**Current Graph**: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
                    
                    # Bulk export option
                    st.subheader("Bulk Export (All Companies)")
                    st.markdown("""
                    **Export all processed companies at once using the command line:**
                    ```bash
                    # Export all companies
                    python -m scripts.bulk_neo4j_export
                    
                    # Export specific companies
                    python -m scripts.bulk_neo4j_export --companies APPLE GOOGLE MICROSOFT
                    ```
                    """)
                
                # Tab 6: Global QA across all companies - Enhanced Conversational
                with tabs[5]:
                    from rag_service.global_agent import global_qa, global_hybrid_qa
                    from rag_service.conversational_agent import get_global_agent
                    
                    st.header(" Global Conversational QA")
                    
                    # Get global agent
                    global_agent = get_global_agent()
                    
                    # Conversation summary
                    summary = global_agent.get_conversation_summary()
                    if summary["total_turns"] > 0:
                        with st.expander(f"📊 Global Conversation Summary ({summary['total_turns']} turns)"):
                            col1, col2 = st.columns(2)
                            with col1:
                                if summary["companies_discussed"]:
                                    st.write("**Companies Discussed:**")
                                    st.write(", ".join(summary["companies_discussed"]))
                                if summary["temporal_entities"]:
                                    st.write("**Temporal Entities:**")
                                    st.write(", ".join(summary["temporal_entities"][:10]))
                            with col2:
                                st.write(f"**Last Question:** {summary['last_question'][:100]}...")
                            
                            # Clear conversation button
                            if st.button("🗑️ Clear Global Conversation", key="clear_global_conv"):
                                global_agent.clear_conversation()
                                st.rerun()
                    
                    # Settings
                    with st.expander("⚙️ Global QA Settings"):
                        mode = st.radio("Mode", ["Vector-only", "Vector-first Hybrid"], horizontal=True)
                        ent_types_str_g = st.text_input("Allowed entity labels (comma-separated, Neo4j)", value="Company,Person,Product,Geography,Organization", key="global_entity_types")
                        rel_types_str_g = st.text_input("Preferred relationship types (comma-separated, Neo4j)", value="GENERATED_REVENUE,LOCATED_IN,PARTNERED_WITH,SUBSIDIARY_OF,EMPLOYS,FACES_RISK_FROM,MITIGATES_RISK_BY,REPORTS_METRIC,OPERATES_IN,HEADQUARTERED_IN", key="global_rel_types")
                        allowed_entity_types_g = [t.strip() for t in ent_types_str_g.split(',') if t.strip()]
                        preferred_rel_types_g = [t.strip() for t in rel_types_str_g.split(',') if t.strip()]
                    
                    # Chat interface
                    st.subheader("💬 Cross-Company Questions")
                    
                    # Display conversation history
                    if global_agent.conversation_history:
                        st.write("**Recent Global Conversation:**")
                        for i, turn in enumerate(global_agent.conversation_history[-3:], 1):  # Show last 3 turns
                            with st.container():
                                st.markdown(f"**Q{len(global_agent.conversation_history)-3+i}:** {turn.question}")
                                
                                # Show company and temporal context
                                col1, col2 = st.columns(2)
                                with col1:
                                    if turn.company:
                                        st.caption(f"🏢 Selected: {turn.company}")
                                with col2:
                                    if turn.temporal_entities:
                                        st.caption(f"🕒 Temporal: {', '.join(turn.temporal_entities[:3])}")
                                
                                # Show answer with reasoning
                                if "🔗 **Reasoning Chain:**" in turn.answer:
                                    # Split answer into parts
                                    parts = turn.answer.split("🔗 **Reasoning Chain:**")
                                    st.markdown(parts[0])
                                    
                                    if len(parts) > 1:
                                        with st.expander("🔗 View Global Reasoning"):
                                            reasoning_part = parts[1].split("⏱️ **Timeline Insights:**")[0] if "⏱️ **Timeline Insights:**" in parts[1] else parts[1]
                                            st.markdown("🔗 **Reasoning Chain:**" + reasoning_part)
                                            
                                            if "⏱️ **Timeline Insights:**" in parts[1]:
                                                timeline_part = parts[1].split("⏱️ **Timeline Insights:**")[1]
                                                st.markdown("⏱️ **Timeline Insights:**" + timeline_part)
                                else:
                                    st.markdown(turn.answer)
                                
                                st.divider()
                    
                    # Question input
                    gq = st.text_area("Ask a cross-company question (builds on conversation):", key="global_conv_question", height=100)
                    
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        if st.button(" Ask Global", key="ask_global_conv_qa") and gq:
                            with st.spinner("🧠 Analyzing across all companies with temporal reasoning..."):
                                if mode == "Vector-only":
                                    answer, context, metadata = global_agent.ask_conversational(
                                        gq,
                                        is_global=True,
                                        companies_dir="companies"
                                    )
                                else:
                                    answer, context, metadata = global_agent.ask_conversational(
                                        gq,
                                        company_name="hybrid",  # Signal for hybrid mode
                                        is_global=True,
                                        companies_dir="companies",
                                        neo4j_bolt=NEO4J_BOLT_URI,
                                        neo4j_user=NEO4J_USER,
                                        neo4j_password=NEO4J_PASSWORD,
                                        neo4j_db=None,
                                        allowed_entity_types=allowed_entity_types_g or None,
                                        preferred_rel_types=preferred_rel_types_g or None,
                                    )
                            
                            # Parse and display global agent response with evaluation inserted
                            if "🔗 **Reasoning Chain:**" in answer:
                                # Split the response to insert evaluation after the Answer section
                                parts = answer.split("🔗 **Reasoning Chain:**")
                                main_answer_section = parts[0].strip()
                                reasoning_section = "🔗 **Reasoning Chain:**" + parts[1] if len(parts) > 1 else ""
                                
                                # Display main answer section (includes Temporal Context + Answer)
                                st.markdown("**🌐 Global Answer:**")
                                st.markdown(main_answer_section)
                            
                                # QA Pipeline Evaluation (automatic) - Global
                                try:
                                    from eval.qa_pipeline.qa_metrics import evaluate_qa_response
                                    eval_summary = evaluate_qa_response(
                                        query=gq,
                                        response=main_answer_section,
                                        context={"retrieval_context": context},
                                        reasoning_chain=metadata.get("reasoning_steps", [])
                                    )
                                    with st.expander("📊 Response Quality Analysis"):
                                        st.markdown(eval_summary)
                                        
                                        # Human Feedback Section
                                        st.divider()
                                        st.subheader("👤 Human Feedback")
                                        
                                        col_feedback1, col_feedback2 = st.columns([1, 3])
                                        with col_feedback1:
                                            # Thumbs up/down feedback
                                            feedback_col1, feedback_col2 = st.columns(2)
                                            with feedback_col1:
                                                thumbs_up = st.button("👍", key=f"thumbs_up_global_{hash(gq)}")
                                            with feedback_col2:
                                                thumbs_down = st.button("👎", key=f"thumbs_down_global_{hash(gq)}")
                                        
                                        with col_feedback2:
                                            # Comment box
                                            feedback_comment = st.text_area(
                                                "Optional feedback comment:",
                                                placeholder="What could be improved? What was particularly good?",
                                                key=f"feedback_comment_global_{hash(gq)}",
                                                height=80
                                            )
                                        
                                        # Process feedback
                                        if thumbs_up or thumbs_down:
                                            feedback_score = 1.0 if thumbs_up else 0.0
                                            if feedback_comment or thumbs_up or thumbs_down:
                                                # TODO: Store feedback in database/file for analysis
                                                st.success(f"✅ Feedback recorded: {'👍 Positive' if thumbs_up else '👎 Negative'}")
                                                if feedback_comment:
                                                    st.info(f"💬 Comment: {feedback_comment}")
                                            
                                                # Log feedback (placeholder for future database integration)
                                                import logging
                                                logging.info(f"Global Human feedback - Score: {feedback_score}, Comment: {feedback_comment}, Query: {gq[:50]}...")
                                except Exception as e:
                                    # Show error for debugging instead of silent fail
                                    st.error(f"⚠️ Evaluation module error: {str(e)}")
                                    st.info("💡 The response evaluation feature is temporarily unavailable.")
                                
                                # Display reasoning chain
                                if reasoning_section:
                                    st.markdown(reasoning_section)
                            else:
                                # Fallback: display full answer if parsing fails
                                st.markdown("**🌐 Global Answer with Temporal Reasoning:**")
                                st.markdown(answer)
                            
                            # Show metadata
                            if metadata.get("selected_company"):
                                st.success(f"🎯 **Focused on company**: {metadata['selected_company']}")
                            
                            if metadata["temporal_entities"]:
                                st.info(f"🕒 **Temporal Entities Found:** {', '.join(metadata['temporal_entities'])}")
                            
                            if metadata["has_conversation_context"]:
                                st.success(f"💬 **Building on global conversation** (Turn {metadata['conversation_turn']})")
                            
                            # Show retrieved context
                            with st.expander("📚 View Global Context"):
                                st.text(context)
                            
                            # Rerun to show updated conversation
                            st.rerun()
                    
                    with col2:
                        # Export conversation
                        if global_agent.conversation_history:
                            if st.button("📥 Export Global Chat", key="export_global_conv"):
                                from datetime import datetime
                                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                                export_path = f"conversations/global_conversation_{timestamp}.json"
                                os.makedirs("conversations", exist_ok=True)
                                global_agent.export_conversation(export_path)
                                st.success(f"💾 Exported to {export_path}")
                                
                                # Also create a download button for immediate download
                                with open(export_path, 'r', encoding='utf-8') as f:
                                    chat_data = f.read()
                                st.download_button(
                                    label="⬇️ Download Global Chat File",
                                    data=chat_data,
                                    file_name=f"global_chat_{timestamp}.json",
                                    mime="application/json",
                                    key=f"download_global_conv_{timestamp}"
                                )
                    
                    # Help section
                    with st.expander("💡 Global Conversational QA Tips"):
                        st.markdown("""
                        **🌐 Global QA Features:**
                        - **Cross-company analysis**: Compare multiple companies automatically
                        - **Company discovery**: System identifies most relevant companies
                        - **Temporal reasoning**: Tracks time-based patterns across companies
                        - **Conversation memory**: Builds on previous global questions
                        
                        **📝 Example Global Questions:**
                        1. "Which company had the highest revenue growth in 2020?"
                        2. "How did their strategies differ?" *(builds on previous)*
                        3. "What about their R&D spending patterns?" *(continues analysis)*
                        4. "Show me quarterly trends across all companies" *(temporal focus)*
                        
                        **🔄 Modes:**
                        - **Vector-only**: Fast search across all company data
                        - **Vector-first Hybrid**: Identifies relevant company, then uses graph traversal
                        """)
                
                with tabs[6]:
                    st.header("🔍 Neo4j Cypher Query Interface")

                    st.markdown("""
                    **Natural Language to Cypher**: Ask questions in plain English and get Cypher queries + results from Neo4j.

                    **Requirements:**
                    - Neo4j must be running (http://localhost:7474)
                    - Data must be exported to Neo4j (use Export tab first)
                    """)

                    # ----------------------------
                    # Utility functions
                    # ----------------------------
                    def _read_json(path):
                        with open(path, "r", encoding="utf-8") as f:
                            return json.load(f)

                    def _get_any(d, keys, default=None):
                        for k in keys:
                            if k in d and d[k] is not None:
                                return d[k]
                        return default

                    def _sanitize_rel(r: str) -> str:
                        if not r: return "RELATED_TO"
                        r = r.replace(" ", "_")
                        r = re.sub(r"[^A-Za-z0-9_]", "_", r)
                        r = re.sub(r"_+", "_", r).strip("_")
                        return (r or "RELATED_TO").upper()

                    def collect_triples_from_folder(base_dir: str):
                        triples = []
                        for name in os.listdir(base_dir):
                            cdir = os.path.join(base_dir, name, "graph_output")
                            if not os.path.isdir(cdir):
                                continue
                            path = None
                            for f in ["canonical_triples.json", "normalized_triples.json"]:
                                fpath = os.path.join(cdir, f)
                                if os.path.isfile(fpath):
                                    path = fpath
                                    break
                            if not path: 
                                continue

                            data = _read_json(path)
                            rows = data.get("triples") if isinstance(data, dict) else data
                            if not isinstance(rows, list):
                                continue

                            for row in rows:
                                s = _get_any(row, ["subject", "s", "head", "source", "from"])
                                o = _get_any(row, ["object", "o", "tail", "target", "to"])
                                p = _get_any(row, ["predicate", "p", "relation", "rel", "edge"])
                                if isinstance(s, dict): s = _get_any(s, ["text","value","name","id"])
                                if isinstance(o, dict): o = _get_any(o, ["text","value","name","id"])
                                if not s or not o: 
                                    continue
                                triples.append({
                                    "s": str(s).strip(),
                                    "o": str(o).strip(),
                                    "p": _sanitize_rel(str(p)),
                                    "src": name
                                })
                        return triples

                    def load_triples_to_neo4j(graph, triples, batch_size=500):
                        if not triples: return {"relationships": 0}
                        groups = defaultdict(list)
                        for t in triples: groups[t["p"]].append(t)

                        total = 0
                        for rel_type, rows in groups.items():
                            query = f"""
                            UNWIND $rows AS row
                            MERGE (s:Entity {{name: row.s}})
                            MERGE (o:Entity {{name: row.o}})
                            MERGE (s)-[r:{rel_type}]->(o)
                            ON CREATE SET r.source_companies = [row.src], r.count = 1
                            ON MATCH SET r.source_companies = coalesce(r.source_companies, []) + row.src,
                                        r.count = coalesce(r.count,0) + 1
                            """
                            for i in range(0, len(rows), batch_size):
                                chunk = rows[i:i+batch_size]
                                graph.run(query, rows=chunk)
                                total += len(chunk)
                        return {"relationships": total, "rel_types": len(groups)}

                    def schema_snapshot(graph):
                        labels = [r["label"] for r in graph.run("CALL db.labels()").data()]
                        rels = [r["relationshipType"] for r in graph.run("CALL db.relationshipTypes()").data()]
                        node_count = graph.run("MATCH (n) RETURN count(n) as c").evaluate()
                        rel_count = graph.run("MATCH ()-[r]->() RETURN count(r) as c").evaluate()
                        return {
                            "labels": labels,
                            "relationship_types": rels,
                            "node_count": node_count,
                            "relationship_count": rel_count
                        }

                    # ----------------------------
                    # Connect to Neo4j
                    # ----------------------------
                    neo4j_connected = False
                    neo4j_status_placeholder = st.empty()
                    try:
                        if NEO4J_BOLT_URI and NEO4J_USER and NEO4J_PASSWORD:
                            graph = Graph(NEO4J_BOLT_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
                            result = graph.run("RETURN 1 as test").data()
                            if result:
                                neo4j_connected = True
                                neo4j_status_placeholder.success("✅ Neo4j connection successful")

                                # bootstrap constraints & indexes
                                graph.run("CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE")
                                graph.run("CREATE FULLTEXT INDEX myIndex IF NOT EXISTS FOR (n:Person) ON EACH [n.name];")

                                # optional: manual load
                                if st.button("📥 Load triples into Neo4j"):
                                    triples = collect_triples_from_folder("companies")
                                    stats = load_triples_to_neo4j(graph, triples)
                                    st.success(f"Loaded {stats['relationships']} relationships across {stats['rel_types']} types")
                        else:
                            neo4j_status_placeholder.error("❌ Neo4j credentials not configured")
                    except Exception as e:
                        neo4j_status_placeholder.error(f"❌ Neo4j connection failed: {str(e)}")

                    # ----------------------------
                    # NL → Cypher → Result → Answer
                    # ----------------------------
                    if neo4j_connected:
                        user_question = st.text_area(
                            "Ask a question about your data:",
                            placeholder="e.g., 'What companies have the highest revenue?' or 'Show me Apple's key relationships'",
                            height=100
                        )
                        if st.button("🚀 Generate Query") and user_question.strip():
                            snap = schema_snapshot(graph)

                            from models.llm import generate_simple_response
                            import json
                            snap_summary = {
                            "node_labels": snap.get("node_labels", [])[:20],
                            "relationship_types": snap.get("relationship_types", [])[:50]
                            }
                            shortform_map = {
                                "AAPL": "APPLE",
                                "APPLE": "aapl",
                                "MSFT": "MICROSOFT",
                                "MICROSOFT": "msft",
                                "NVDA": "NVIDIA",
                                "NVIDIA": "nvda",
                                "GOOG": "GOOGLE",
                                "GOOGL": "GOOGLE",
                                "GOOGLE": "goog",
                                "META":"meta",
                                "AMZN":"AMAZON",
                                "AMAZON": "amzn",
                                "TESLA": "tsla",
                                "INTEL":"intc"    # could also map to GOOGL if you prefer
                            }

                            cypher_prompt = f"""
                            You are a Neo4j Cypher expert. Database snapshot: {json.dumps(snap_summary)}.
                            Nodes: (:Entity {{name}})
                            Shortform Map: {json.dumps(shortform_map)}
                            Relationships: {snap_summary['relationship_types']}
                            User Question: {user_question}
                            Return ONLY the Cypher query.

                            Rules:
                            - If the user question matches a company/entity, check both the full name and the shortform alias.
                            - Company names should be generated in query as lowercase shortform
                            - Return ONLY the Cypher query without markdown fences.
                            """
                            cypher_query = generate_simple_response(cypher_prompt).strip()
                            cypher_query = cypher_query.replace("```cypher", "").replace("```", "").strip()
                            st.markdown("### Generated Cypher")
                            st.code(cypher_query, language="cypher")

                            try:
                                result = graph.run(cypher_query).data()
                                st.markdown("### Extracted Info")
                                if result:
                                    df = pd.DataFrame(result)
                                    st.dataframe(df, use_container_width=True)
                                else:
                                    st.warning("No results found.")

                                # Generate final human-readable answer
                                answer_prompt = f"""
                                Based on the query results {result}, answer the user's question in natural language:
                                {user_question}
                                """
                                final_answer = generate_simple_response(answer_prompt).strip()
                                st.markdown("### Answer")
                                st.write(final_answer)

                            except Exception as err:
                                st.error(f"Query failed: {err}")

                # Tab 7: Neo4j Cypher Query
#                 with tabs[6]:
#                     st.header("🔍 Neo4j Cypher Query Interface")
                    
#                     st.markdown("""
#                     **Natural Language to Cypher**: Ask questions in plain English and get Cypher queries + results from Neo4j.
                    
#                     **Requirements:**
#                     - Neo4j must be running (http://localhost:7474)
#                     - Data must be exported to Neo4j (use Export tab first)
#                     """)
                    
#                     # Check Neo4j connection
#                     neo4j_connected = False
#                     neo4j_status_placeholder = st.empty()
                    
#                     try:
#                         from py2neo import Graph
#                         if NEO4J_BOLT_URI and NEO4J_USER and NEO4J_PASSWORD:
#                             graph = Graph(NEO4J_BOLT_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
#                             result = graph.run("RETURN 1 as test").data()
#                             if result:
#                                 neo4j_connected = True
#                                 neo4j_status_placeholder.success("✅ Neo4j connection successful")
#                         else:
#                             neo4j_status_placeholder.error("❌ Neo4j credentials not configured")
#                     except Exception as e:
#                         neo4j_status_placeholder.error(f"❌ Neo4j connection failed: {str(e)}")
                    
#                     if neo4j_connected:
#                         # Query interface
#                         user_question = st.text_area(
#                             "Ask a question about your data:",
#                             placeholder="e.g., 'What companies have the highest revenue?' or 'Show me Apple's key relationships'",
#                             height=100
#                         )
                        
#                         col1, col2 = st.columns([1, 4])
#                         with col1:
#                             query_button = st.button("🚀 Generate Query", type="primary")
                        
#                         if query_button and user_question.strip():
#                             with st.spinner("Generating Cypher query..."):
#                                 try:
#                                     # Import LLM function
#                                     from models.llm import generate_simple_response
                                    
#                                     # Create prompt for Cypher generation
#                                     cypher_prompt = f"""You are a Neo4j Cypher query expert. Generate a Cypher query to answer the user's question.

# Database Schema:
# - Nodes: Entity(name) - represents companies, people, concepts, financial metrics
# - Relationships: Business relationships converted to UPPERCASE for Neo4j (e.g., HEADQUARTERED_IN, GENERATES_REVENUE, DEVELOPS_PRODUCT)
# - Entity names are stored in the 'name' property (case-sensitive)
# - Note: Companies may have multiple entity nodes with different names (e.g., 'AAPL' and 'Apple' are separate entities for the same company)
# - Common relationship types: HEADQUARTERED_IN, GENERATES_REVENUE, DEVELOPS_PRODUCT, HAS_LIABILITY, INVESTS_IN, COMPETES_WITH

# User Question: {user_question}

# Generate a Cypher query that:
# 1. Answers the user's question accurately
# 2. Limits results appropriately (use LIMIT for large result sets)
# 3. Returns meaningful data with clear labels
# 4. Uses proper Cypher syntax

# Return ONLY the Cypher query, no explanations or markdown."""
                                    
#                                     # Generate Cypher query using simple text generation
#                                     cypher_query = generate_simple_response(cypher_prompt)
                                    
#                                     # Clean up the response
#                                     cypher_query = cypher_query.strip().strip('```').strip()
#                                     if cypher_query.lower().startswith('cypher'):
#                                         cypher_query = cypher_query[6:].strip()
                                    
#                                     # Try to extract from JSON if it's wrapped
#                                     try:
#                                         import json
#                                         if cypher_query.startswith('{') and 'query' in cypher_query:
#                                             parsed = json.loads(cypher_query)
#                                             if 'query' in parsed:
#                                                 cypher_query = parsed['query']
#                                     except:
#                                         pass  # Use the query as-is
                                    
#                                     # Display generated query
#                                     st.subheader("Generated Cypher Query:")
#                                     st.code(cypher_query, language="cypher")
                                    
#                                     # Execute query
#                                     try:
#                                         with st.spinner("Executing query..."):
#                                             result = graph.run(cypher_query).data()
                                            
#                                         st.subheader("Query Results:")
#                                         if result:
#                                             # Convert to DataFrame for better display
#                                             df = pd.DataFrame(result)
#                                             st.dataframe(df, use_container_width=True)
                                            
#                                             # Show result count
#                                             st.info(f"📊 Found {len(result)} results")
                                            
#                                             # Download option
#                                             csv = df.to_csv(index=False)
#                                             st.download_button(
#                                                 label="📥 Download Results as CSV",
#                                                 data=csv,
#                                                 file_name=f"neo4j_query_results.csv",
#                                                 mime="text/csv"
#                                             )
#                                         else:
#                                             st.warning("No results found for this query.")
                                            
#                                     except Exception as query_error:
#                                         st.error(f"Query execution failed: {str(query_error)}")
#                                         st.info("💡 Try rephrasing your question or check the generated Cypher syntax.")
                                        
#                                 except Exception as llm_error:
#                                     st.error(f"Failed to generate Cypher query: {str(llm_error)}")
                        
#                         # Example queries section
#                         with st.expander("📚 Example Queries"):
#                             st.markdown("""
#                             **Try these example questions:**
                            
#                             - "What companies are in the database?"
#                             - "Show me Apple's revenue relationships" (Note: try both 'Apple' and 'AAPL')
#                             - "Which companies have the most connections?"
#                             - "Find all entities related to artificial intelligence"
#                             - "What are the main business segments for Tesla?" (Note: try both 'Tesla' and 'TSLA')
#                             - "Show companies with headquarters information"
#                             """)
                            
#                             # Pre-built Cypher examples
#                             st.markdown("**Or use these Cypher queries directly:**")
#                             example_queries = {
#                                 "Count all entities": "MATCH (n:Entity) RETURN count(n) as total_entities",
#                                 "Show top 10 most connected entities": "MATCH (n:Entity) RETURN n.name, COUNT { (n)--() } as connections ORDER BY connections DESC LIMIT 10",
#                                 "Find Apple-related entities": "MATCH (n:Entity) WHERE n.name CONTAINS 'Apple' RETURN n.name LIMIT 20",
#                                 "Show relationship types": "MATCH ()-[r]->() RETURN type(r) as relationship_type, count(r) as count ORDER BY count DESC LIMIT 20"
#                             }
                            
#                             for desc, query in example_queries.items():
#                                 if st.button(f"Run: {desc}"):
#                                     try:
#                                         result = graph.run(query).data()
#                                         st.code(query, language="cypher")
#                                         if result:
#                                             df = pd.DataFrame(result)
#                                             st.dataframe(df)
#                                         else:
#                                             st.warning("No results found.")
#                                     except Exception as e:
#                                         st.error(f"Query failed: {str(e)}")
#                     else:
#                         st.warning("🔌 Please ensure Neo4j is running and data is exported before using this feature.")
#                         st.markdown("""
#                         **Setup Steps:**
#                         1. Start Neo4j Desktop or Community Server
#                         2. Use the "Export to Neo4j" tab to load your data
#                         3. Return here to query your knowledge graph
#                         """)
                
                # Tab 8: Evaluation
                with tabs[7]:
                    st.header("Knowledge Graph Evaluation")
                    
                    st.markdown("""
                    Comprehensive evaluation of knowledge graph quality using multiple approaches:
                    - **Automated Metrics**: Graph structure, extraction efficiency, domain coverage
                    - **LLM-as-a-Judge**: LLM evaluation of triple accuracy
                    - **Financial Domain**: Business-specific knowledge assessment
                    """)
                    
                    # === SECTION 1: INDIVIDUAL COMPANY EVALUATION ===
                    st.subheader(f"🏢 Individual Evaluation: {selected_company}")
                    st.markdown("*Evaluate the selected company's knowledge graph quality*")
                    
                    # Evaluation method selection for individual company
                    eval_mode = st.radio(
                        "Evaluation Method",
                        ["Automated Metrics (Fast)", "LLM Evaluation (Detailed)", "Both (Comprehensive)"],
                        horizontal=True,
                        key="individual_eval_mode"
                    )
                    
                    # Automated Metrics Section
                    if eval_mode in ["Automated Metrics (Fast)", "Both (Comprehensive)"]:
                        st.subheader("📊 Automated Metrics")
                        
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            # Manual button only - no auto-run to avoid performance issues
                            run_automated = st.button("Run Automated Analysis", type="primary", key="run_automated_metrics")
                            
                            if run_automated:
                                try:
                                    with st.spinner("Calculating automated metrics..."):
                                        from eval.automated_metrics import evaluate_company_automated
                                        
                                        # Run comprehensive automated evaluation
                                        metrics_result = evaluate_company_automated(selected_company)
                                    
                                    st.success("✅ Automated analysis complete!")
                                    
                                    # Overall Quality Score
                                    if "overall_quality" in metrics_result:
                                        overall_scores = metrics_result["overall_quality"]
                                        
                                        st.subheader("🎯 Overall Quality Scores")
                                        col1, col2, col3, col4, col5 = st.columns(5)
                                        
                                        with col1:
                                            st.metric("Overall", f"{overall_scores.get('overall', 0):.2f}", 
                                                     help="Weighted average of all quality dimensions")
                                        with col2:
                                            st.metric("Graph Structure", f"{overall_scores.get('graph_structure', 0):.2f}",
                                                     help="Graph connectivity and topology quality")
                                        with col3:
                                            st.metric("Extraction Efficiency", f"{overall_scores.get('extraction_efficiency', 0):.2f}",
                                                     help="How well information was extracted from source")
                                        with col4:
                                            st.metric("Financial Domain", f"{overall_scores.get('financial_domain', 0):.2f}",
                                                     help="Coverage of financial concepts and data")
                                        with col5:
                                            st.metric("Consistency", f"{overall_scores.get('consistency', 0):.2f}",
                                                     help="Internal consistency and duplicate handling")
                                    
                                    # Detailed Metrics in Expandable Sections
                                    with st.expander("🏗️ Graph Structure Analysis"):
                                        graph_metrics = metrics_result.get("graph_structure", {})
                                        if "error" not in graph_metrics:
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Nodes", graph_metrics.get("nodes", 0))
                                                st.metric("Density", f"{graph_metrics.get('density', 0):.4f}")
                                            with col2:
                                                st.metric("Edges", graph_metrics.get("edges", 0))
                                                st.metric("Avg Degree", f"{graph_metrics.get('avg_degree', 0):.2f}")
                                            with col3:
                                                st.metric("Connected Components", graph_metrics.get("connected_components", 0))
                                                st.metric("Largest Component", f"{graph_metrics.get('largest_component_ratio', 0):.1%}")
                                        else:
                                            st.error(f"Graph analysis error: {graph_metrics['error']}")
                                    
                                    with st.expander("⚡ Extraction Efficiency"):
                                        extraction_metrics = metrics_result.get("extraction_efficiency", {})
                                        if "error" not in extraction_metrics:
                                            col1, col2 = st.columns(2)
                                            with col1:
                                                st.metric("Total Triples", extraction_metrics.get("total_triples", 0))
                                                st.metric("Chunk Coverage", f"{extraction_metrics.get('chunk_coverage_ratio', 0):.1%}")
                                            with col2:
                                                st.metric("Triples per Chunk", f"{extraction_metrics.get('triples_per_chunk', 0):.2f}")
                                                st.metric("Active Chunks", extraction_metrics.get("chunks_with_triples", 0))
                                        else:
                                            st.error(f"Extraction analysis error: {extraction_metrics['error']}")
                                    
                                    with st.expander("🏢 Financial Domain Coverage"):
                                        financial_metrics = metrics_result.get("financial_domain", {})
                                        if "error" not in financial_metrics:
                                            # Financial concept coverage chart
                                            concept_coverage = financial_metrics.get("financial_concept_coverage", {})
                                            if concept_coverage:
                                                chart_data = pd.DataFrame(
                                                    list(concept_coverage.items()),
                                                    columns=['Concept', 'Triples']
                                                )
                                                st.bar_chart(chart_data.set_index('Concept'))
                                            
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Financial Coverage", f"{financial_metrics.get('financial_coverage_ratio', 0):.1%}")
                                            with col2:
                                                st.metric("Numerical Data", f"{financial_metrics.get('numerical_data_ratio', 0):.1%}")
                                            with col3:
                                                st.metric("Temporal Info", f"{financial_metrics.get('temporal_coverage_ratio', 0):.1%}")
                                        else:
                                            st.error(f"Financial analysis error: {financial_metrics['error']}")
                                    
                                    with st.expander("🔍 Entity & Relationship Analysis"):
                                        entity_metrics = metrics_result.get("entity_relation", {})
                                        if "error" not in entity_metrics:
                                            col1, col2 = st.columns(2)
                                            with col1:
                                                st.metric("Unique Entities", entity_metrics.get("unique_entities", 0))
                                                st.metric("Unique Predicates", entity_metrics.get("unique_predicates", 0))
                                                st.metric("Entity Reuse", f"{entity_metrics.get('entity_reuse_ratio', 0):.1%}")
                                            
                                            with col2:
                                                # Top entities
                                                top_entities = entity_metrics.get("top_entities", {})
                                                if top_entities:
                                                    st.write("**Most Connected Entities:**")
                                                    for entity, count in list(top_entities.items())[:5]:
                                                        st.write(f"• {entity}: {count} connections")
                                        else:
                                            st.error(f"Entity analysis error: {entity_metrics['error']}")
                                    
                                    with st.expander("✅ Consistency Analysis"):
                                        consistency_metrics = metrics_result.get("consistency", {})
                                        if "error" not in consistency_metrics:
                                            col1, col2 = st.columns(2)
                                            with col1:
                                                st.metric("Entity Consistency", f"{consistency_metrics.get('entity_consistency_score', 1):.2f}")
                                                st.metric("Potential Duplicates", consistency_metrics.get("potential_entity_duplicates", 0))
                                            with col2:
                                                st.metric("Predicate Consistency", f"{consistency_metrics.get('predicate_consistency_score', 1):.2f}")
                                                st.metric("Predicate Variations", consistency_metrics.get("predicate_variations", 0))
                                        else:
                                            st.error(f"Consistency analysis error: {consistency_metrics['error']}")
                                    
                                    # NEW ENHANCED METRICS
                                    with st.expander("⏰ Temporal Analysis"):
                                        temporal_metrics = metrics_result.get("temporal_analysis", {})
                                        if "error" not in temporal_metrics:
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Temporal Entities", temporal_metrics.get("temporal_entities", 0))
                                                st.metric("Time Series Completeness", f"{temporal_metrics.get('time_series_completeness', 0):.1%}")
                                            with col2:
                                                st.metric("Temporal Consistency", f"{temporal_metrics.get('temporal_consistency', 0):.2f}")
                                                time_coverage = temporal_metrics.get("time_coverage", {})
                                                if time_coverage:
                                                    st.metric("Years Covered", time_coverage.get("years_covered", 0))
                                            with col3:
                                                if time_coverage:
                                                    st.metric("Time Range", time_coverage.get("year_range", "N/A"))
                                                    st.metric("Coverage Span", f"{time_coverage.get('coverage_span', 0)} years")
                                            
                                            # Temporal patterns chart
                                            patterns = temporal_metrics.get("temporal_patterns", {})
                                            if patterns:
                                                st.write("**Temporal Pattern Distribution:**")
                                                pattern_df = pd.DataFrame(list(patterns.items()), columns=['Pattern', 'Count'])
                                                st.bar_chart(pattern_df.set_index('Pattern'))
                                        else:
                                            st.error(f"Temporal analysis error: {temporal_metrics['error']}")
                                    
                                    with st.expander("🧠 Semantic Coherence"):
                                        semantic_metrics = metrics_result.get("semantic_coherence", {})
                                        if "error" not in semantic_metrics:
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Predicate Diversity", f"{semantic_metrics.get('predicate_diversity', 0):.2f}")
                                                st.metric("Semantic Clusters", semantic_metrics.get("semantic_clusters", 0))
                                            with col2:
                                                st.metric("Relationship Coherence", f"{semantic_metrics.get('relationship_coherence', 0):.2f}")
                                                st.metric("Entity Context Richness", f"{semantic_metrics.get('entity_context_richness', 0):.1%}")
                                            with col3:
                                                st.metric("Domain Specificity", f"{semantic_metrics.get('domain_specificity', 0):.1%}")
                                        else:
                                            st.error(f"Semantic analysis error: {semantic_metrics['error']}")
                                    
                                    with st.expander("📊 Information Density"):
                                        density_metrics = metrics_result.get("information_density", {})
                                        if "error" not in density_metrics:
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Avg Triple Complexity", f"{density_metrics.get('avg_triple_complexity', 0):.2f}")
                                                st.metric("Information per Chunk", f"{density_metrics.get('information_per_chunk', 0):.2f}")
                                            with col2:
                                                st.metric("Entity Specificity", f"{density_metrics.get('entity_specificity', 0):.1%}")
                                                st.metric("Numerical Precision", f"{density_metrics.get('numerical_precision', 0):.1%}")
                                            with col3:
                                                st.metric("Contextual Completeness", f"{density_metrics.get('contextual_completeness', 0):.1%}")
                                        else:
                                            st.error(f"Information density error: {density_metrics['error']}")
                                    
                                    with st.expander("🔗 Cross-Reference Quality"):
                                        cross_ref_metrics = metrics_result.get("cross_reference_quality", {})
                                        if "error" not in cross_ref_metrics:
                                            col1, col2, col3 = st.columns(3)
                                            with col1:
                                                st.metric("Entity Connectivity", f"{cross_ref_metrics.get('entity_connectivity', 0):.1%}")
                                                st.metric("Cross-Reference Density", f"{cross_ref_metrics.get('cross_reference_density', 0):.4f}")
                                            with col2:
                                                st.metric("Isolated Entities", cross_ref_metrics.get("isolated_entities", 0))
                                                st.metric("Relationship Diversity", f"{cross_ref_metrics.get('relationship_diversity', 0):.2f}")
                                            with col3:
                                                hub_entities = cross_ref_metrics.get("hub_entities", [])
                                                if hub_entities:
                                                    st.write("**Top Hub Entities:**")
                                                    for hub in hub_entities[:3]:
                                                        st.write(f"• {hub['entity']}: {hub['degree']} connections")
                                        else:
                                            st.error(f"Cross-reference analysis error: {cross_ref_metrics['error']}")
                                    
                                    # Save detailed results
                                    st.info(f"📁 Detailed metrics saved to: eval/results/{selected_company}_automated_metrics.json")
                                    
                                    # Save results
                                    import os  # Ensure os is available in this scope
                                    import json  # Ensure json is available in this scope
                                    os.makedirs("eval/results", exist_ok=True)
                                    with open(f"eval/results/{selected_company}_automated_metrics.json", 'w') as f:
                                        json.dump(metrics_result, f, indent=2)
                                
                                except Exception as e:
                                    st.error(f"❌ Automated evaluation failed: {e}")
                                    st.info("Make sure the company has processed data")
                        
                        with col2:
                            st.info(f"**Company**: {selected_company}")
                            if G:
                                st.info(f"**Graph**: {G.number_of_nodes()} nodes")
                    
                    # End of Automated Metrics Section
                    
                    # LLM Evaluation Section  
                    if eval_mode in ["LLM Evaluation (Detailed)", "Both (Comprehensive)"]:
                        st.subheader("LLM")
                        
                        # Evaluation options
                        st.write("**Sampling Settings**")
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            eval_method = st.radio(
                                "Sampling Method",
                                ["Random Sample", "Per-Chunk Sample"],
                                help="Random: Sample N triples randomly. Per-Chunk: Sample N triples from each chunk."
                            )
                        
                        with col2:
                            if eval_method == "Random Sample":
                                sample_size = st.number_input("Total triples to evaluate", min_value=10, max_value=500, value=50)
                                n_per_chunk = 0
                            else:
                                n_per_chunk = st.number_input("Triples per chunk", min_value=1, max_value=20, value=5)
                                sample_size = 0
                        
                        # Current company evaluation
                        st.write(f"**Evaluate {selected_company} with LLM**")
                        
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            # Auto-run for "Both (Comprehensive)" mode
                            auto_run_llm = eval_mode == "Both (Comprehensive)"
                            run_llm_eval = st.button("Run LLM Evaluation", type="primary", key="run_llm_evaluation") or auto_run_llm
                            
                            if run_llm_eval:
                                try:
                                    with st.spinner("Running LLM-based triple evaluation..."):
                                        from eval.evaluate_triples import evaluate_triples_for_company
                                        
                                        # Run evaluation
                                        results = evaluate_triples_for_company(
                                            selected_company,
                                            n_per_chunk=n_per_chunk,
                                            total_triples=sample_size,
                                            output_dir="eval/results"
                                        )
                                    
                                    # Display results with enhanced verbosity
                                    st.success("✅ LLM evaluation complete!")
                                    
                                    # Summary metrics
                                    summary = results["summary"]
                                    
                                    # Enhanced summary display
                                    st.subheader("📊 Evaluation Summary")
                                    
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        st.metric("Correct Rate", f"{summary['correct_rate']:.1%}", 
                                                 delta=f"{summary['classification_counts']['CORRECT']} triples",
                                                 help="Triples that are factually accurate and well-formed")
                                    with col2:
                                        st.metric("Partial Rate", f"{summary['partial_rate']:.1%}",
                                                 delta=f"{summary['classification_counts']['PARTIAL']} triples",
                                                 help="Triples that are mostly correct but have minor issues")
                                    with col3:
                                        st.metric("Incorrect Rate", f"{summary['incorrect_rate']:.1%}",
                                                 delta=f"{summary['classification_counts']['INCORRECT']} triples",
                                                 help="Triples that are factually wrong or malformed")
                                    with col4:
                                        st.metric("Avg Confidence", f"{summary['avg_confidence']:.2f}",
                                                 delta=f"±{summary.get('confidence_std', 0):.2f}",
                                                 help="Average confidence score from Azure OpenAI o1/gpt-4o judge")
                                    
                                    # Quality assessment
                                    quality_score = (summary['correct_rate'] + summary['partial_rate'] * 0.5)
                                    if quality_score >= 0.8:
                                        quality_emoji = "🟢"
                                        quality_text = "Excellent"
                                    elif quality_score >= 0.6:
                                        quality_emoji = "🟡" 
                                        quality_text = "Good"
                                    else:
                                        quality_emoji = "🔴"
                                        quality_text = "Needs Improvement"
                                    
                                    st.info(f"{quality_emoji} **Overall Quality**: {quality_text} ({quality_score:.1%})")
                                    
                                    # Model information
                                    with st.expander("Evaluation Model Information"):
                                        st.markdown(f"""
                                        **Primary Judge**: Azure OpenAI `o1` (advanced reasoning)
                                        **Fallback Judge**: Azure OpenAI `gpt-4o` (when o1 fails)
                                        **Sample Size**: {summary.get('total_evaluated', len(results.get('evaluated_triples', [])))} triples
                                        **Evaluation Method**: Random sampling across all chunks
                                        **Confidence Range**: {summary.get('min_confidence', 0.0):.2f} - {summary.get('max_confidence', 1.0):.2f}
                                        """)
                                    
                                    # Detailed breakdown
                                    st.subheader("🔍 Detailed Analysis")
                                    
                                    # Classification counts
                                    counts = summary["classification_counts"]
                                    chart_data = pd.DataFrame({
                                        'Classification': ['Correct', 'Partial', 'Incorrect', 'Error'],
                                        'Count': [counts['CORRECT'], counts['PARTIAL'], counts['INCORRECT'], counts['ERROR']]
                                    })
                                    st.bar_chart(chart_data.set_index('Classification'))
                                    
                                    # Enhanced sample triples display
                                    st.subheader("📋 Evaluated Triples Sample")
                                    
                                    # Show all evaluated triples by default (more verbose)
                                    show_all = st.checkbox("Show all evaluated triples", value=True, 
                                                         help="Display all evaluated triples with detailed analysis")
                                    
                                    sample_triples = results["evaluated_triples"]
                                    display_triples = sample_triples if show_all else sample_triples[:5]
                                    
                                    if display_triples:
                                        for i, item in enumerate(display_triples, 1):
                                            triple = item["triple"]
                                            eval_result = item["evaluation"]
                                            
                                            # Color-code based on classification
                                            if eval_result['classification'] == 'CORRECT':
                                                color = "🟢"
                                                status = "✅ Correct"
                                            elif eval_result['classification'] == 'PARTIAL':
                                                color = "🟡"
                                                status = "⚠️ Partial"
                                            elif eval_result['classification'] == 'INCORRECT':
                                                color = "🔴"
                                                status = "❌ Incorrect"
                                            else:
                                                color = "⚫"
                                                status = "❓ Error"
                                            
                                            with st.expander(f"{color} Triple {i}: {triple['subject']} → {triple['predicate']} → {triple['object']}", 
                                                           expanded=(i <= 3)):  # Expand first 3 by default
                                                
                                                # Status and confidence
                                                col1, col2, col3 = st.columns([1, 1, 2])
                                                with col1:
                                                    st.markdown(f"**Status**: {status}")
                                                with col2:
                                                    st.markdown(f"**Confidence**: {eval_result['confidence']:.2f}")
                                                with col3:
                                                    st.markdown(f"**Source Chunk**: {item['chunk_id']}")
                                                
                                                # Triple details
                                                st.markdown("**Triple Components:**")
                                                triple_df = pd.DataFrame({
                                                    'Component': ['Subject', 'Predicate', 'Object'],
                                                    'Value': [triple['subject'], triple['predicate'], triple['object']]
                                                })
                                                st.dataframe(triple_df, hide_index=True, use_container_width=True)
                                                
                                                # Evaluation reasoning
                                                st.markdown("**Judge Reasoning:**")
                                                st.markdown(f"> {eval_result['reasoning']}")
                                                
                                                # Additional metadata
                                                if 'chunk_text' in item:
                                                    with st.expander("📄 Source Context (First 200 chars)"):
                                                        st.text(item['chunk_text'][:200] + "..." if len(item['chunk_text']) > 200 else item['chunk_text'])
                                    
                                    # Summary statistics for displayed triples
                                    if display_triples:
                                        st.markdown("---")
                                        classifications = [item["evaluation"]["classification"] for item in display_triples]
                                        confidences = [item["evaluation"]["confidence"] for item in display_triples]
                                        
                                        col1, col2, col3 = st.columns(3)
                                        with col1:
                                            st.metric("Displayed Triples", len(display_triples))
                                        with col2:
                                            st.metric("Avg Confidence", f"{sum(confidences)/len(confidences):.2f}")
                                        with col3:
                                            correct_count = classifications.count('CORRECT')
                                            st.metric("Correct in Sample", f"{correct_count}/{len(display_triples)}")
                                    
                                    # File locations with more detail
                                    st.subheader("📁 Export Files")
                                    st.markdown(f"""
                                    **Detailed results saved to:**
                                    - **JSON**: `eval/results/{selected_company}_evaluation_random{sample_size}.json` (machine-readable)
                                    - **CSV**: `eval/results/{selected_company}_evaluation_random{sample_size}.csv` (spreadsheet format)
                                    - **Summary**: `eval/results/{selected_company}_evaluation_random{sample_size}_summary.csv` (aggregate metrics)
                                    
                                    **Files contain:**
                                    - Individual triple evaluations with reasoning
                                    - Confidence scores and classifications  
                                    - Source chunk information and context
                                    - Aggregate statistics and quality metrics
                                    """)
                                    
                                except Exception as e:
                                    st.error(f"❌ LLM evaluation failed: {e}")
                                    st.info("Make sure the company has processed data (canonical_triples.json and source_chunks.json)")
                        
                        with col2:
                            st.info(f"**Available triples**: {len(triples) if triples else 0}")
                    
                    # === SECTION 2: BATCH EVALUATION (ALL COMPANIES) ===
                    st.divider()
                    st.subheader("🔄 Batch Evaluation (All Companies)")
                    st.markdown("*Evaluate all processed companies simultaneously with comparative analysis*")
                    
                    st.markdown("""
                    **Interactive batch evaluation for all processed companies with real-time progress:**
                    """)
                    
                    # Configuration options
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        eval_type = st.radio(
                            "Evaluation Type:",
                            ["LLM Evaluation", "Automated Metrics", "Both"],
                            help="LLM: Quality assessment using AI. Automated: Fast structural metrics. Both: Complete analysis.",
                            key="batch_eval_type"
                        )
                    
                    # LLM evaluation options (only show if LLM or Both selected)
                    if eval_type in ["LLM Evaluation", "Both"]:
                        with col2:
                            eval_method = st.radio(
                                "LLM Sampling Method:",
                                ["Random Sampling", "Per-Chunk Sampling"],
                                help="Random: Sample N triples randomly. Per-chunk: Sample N triples from each chunk.",
                                key="batch_eval_method"
                            )
                    
                    # Initialize variables
                    eval_method = "Random Sampling"  # Default
                    total_triples = 0
                    samples_per_chunk = 0
                    
                    if eval_type in ["LLM Evaluation", "Both"]:
                        with col3:
                            if eval_method == "Random Sampling":
                                total_triples = st.number_input("Total triples to sample:", min_value=10, max_value=500, value=50, step=10)
                                samples_per_chunk = 0
                            else:
                                samples_per_chunk = st.number_input("Samples per chunk:", min_value=1, max_value=20, value=3, step=1)
                                total_triples = 0
                    
                    # Button placement
                    st.write("")  # Spacing
                    run_batch_eval = st.button("🚀 Run Batch Evaluation", type="primary")
                    
                    # Run batch evaluation
                    if run_batch_eval:
                        try:
                            # Import basic functions first
                            from eval.company_evaluator import get_company_directories
                            from eval.automated_metrics import evaluate_company_automated
                            import os
                            import time
                            
                            # Try to import LLM evaluation if needed
                            evaluate_triples_for_company = None
                            if eval_type in ["LLM Evaluation", "Both"]:
                                try:
                                    from eval.evaluate_triples import evaluate_triples_for_company
                                except ImportError as llm_import_error:
                                    st.error(f"Could not import LLM evaluation module: {str(llm_import_error)}")
                                    st.info("💡 This is likely due to missing dependencies (e.g., 'instructor' package)")
                                    st.info("🔄 Switching to 'Automated Metrics' only mode...")
                                    eval_type = "Automated Metrics"
                                except Exception as llm_error:
                                    st.error(f"Error importing LLM evaluation: {str(llm_error)}")
                                    st.info("🔄 Switching to 'Automated Metrics' only mode...")
                                    eval_type = "Automated Metrics"
                            
                            # Get companies to evaluate
                            companies = get_company_directories()
                            
                            if not companies:
                                st.error("No companies found with required files (canonical_triples.json and source_chunks.json)")
                            else:
                                st.success(f"Found {len(companies)} companies to evaluate: {', '.join(companies)}")
                                
                                # Create progress tracking
                                progress_bar = st.progress(0)
                                status_text = st.empty()
                                results_container = st.container()
                                
                                # Results tracking
                                evaluation_results = {}
                                results_data = []
                                
                                # Evaluate each company
                                for i, company in enumerate(companies):
                                    status_text.text(f"Evaluating {company}... ({i+1}/{len(companies)})")
                                    progress_bar.progress((i) / len(companies))
                                    
                                    try:
                                        company_result = {"company": company}
                                        
                                        # Run automated metrics if requested
                                        if eval_type in ["Automated Metrics", "Both"]:
                                            automated_results = evaluate_company_automated(company)
                                            company_result["automated_metrics"] = automated_results
                                        
                                        # Run LLM evaluation if requested and available
                                        if eval_type in ["LLM Evaluation", "Both"] and evaluate_triples_for_company is not None:
                                            llm_results = evaluate_triples_for_company(
                                                company, 
                                                samples_per_chunk, 
                                                total_triples, 
                                                "eval/results"
                                            )
                                            company_result["llm_evaluation"] = llm_results
                                        
                                        # Store results
                                        evaluation_results[company] = company_result
                                        
                                        # Prepare data for CSV and display
                                        row = {"company": company}
                                        
                                        # Add LLM evaluation metrics if available
                                        if "llm_evaluation" in company_result:
                                            llm_res = company_result["llm_evaluation"]
                                            row.update({
                                                "total_sampled_triples": llm_res["total_sampled_triples"],
                                                "correct_rate": llm_res["summary"]["correct_rate"],
                                                "partial_rate": llm_res["summary"]["partial_rate"], 
                                                "incorrect_rate": llm_res["summary"]["incorrect_rate"],
                                                "error_rate": llm_res["summary"]["error_rate"],
                                                "avg_confidence": llm_res["summary"]["avg_confidence"],
                                                "correct_count": llm_res["summary"]["classification_counts"]["CORRECT"],
                                                "partial_count": llm_res["summary"]["classification_counts"]["PARTIAL"],
                                                "incorrect_count": llm_res["summary"]["classification_counts"]["INCORRECT"],
                                                "error_count": llm_res["summary"]["classification_counts"]["ERROR"]
                                            })
                                        
                                        # Add automated metrics if available
                                        if "automated_metrics" in company_result:
                                            auto_res = company_result["automated_metrics"]
                                            if "overall_quality" in auto_res:
                                                row.update({
                                                    "graph_structure_score": auto_res["overall_quality"].get("graph_structure", 0),
                                                    "extraction_efficiency_score": auto_res["overall_quality"].get("extraction_efficiency", 0),
                                                    "semantic_coherence_score": auto_res["overall_quality"].get("semantic_coherence", 0),
                                                    "overall_quality_score": auto_res["overall_quality"].get("overall", 0)
                                                })
                                            if "graph_structure" in auto_res:
                                                row.update({
                                                    "total_nodes": auto_res["graph_structure"].get("nodes", 0),
                                                    "total_edges": auto_res["graph_structure"].get("edges", 0),
                                                    "graph_density": auto_res["graph_structure"].get("density", 0),
                                                    "avg_degree": auto_res["graph_structure"].get("avg_degree", 0)
                                                })
                                        
                                        results_data.append(row)
                                        
                                        # Show immediate results in expandable section
                                        with results_container.expander(f"✅ {company} - Complete", expanded=False):
                                            if "llm_evaluation" in company_result:
                                                st.subheader("🤖 LLM Evaluation Results")
                                                llm_res = company_result["llm_evaluation"]
                                                col1, col2, col3 = st.columns(3)
                                                with col1:
                                                    st.metric("Sampled Triples", llm_res["total_sampled_triples"])
                                                    st.metric("Correct", f"{llm_res['summary']['correct_rate']:.1%}", 
                                                             f"{llm_res['summary']['classification_counts']['CORRECT']} triples")
                                                with col2:
                                                    st.metric("Partial", f"{llm_res['summary']['partial_rate']:.1%}",
                                                             f"{llm_res['summary']['classification_counts']['PARTIAL']} triples")
                                                    st.metric("Incorrect", f"{llm_res['summary']['incorrect_rate']:.1%}",
                                                             f"{llm_res['summary']['classification_counts']['INCORRECT']} triples")
                                                with col3:
                                                    st.metric("Avg Confidence", f"{llm_res['summary']['avg_confidence']:.2f}")
                                                    st.metric("Errors", f"{llm_res['summary']['error_rate']:.1%}",
                                                             f"{llm_res['summary']['classification_counts']['ERROR']} triples")
                                            
                                            if "automated_metrics" in company_result:
                                                st.subheader("📊 Automated Metrics Results")
                                                auto_res = company_result["automated_metrics"]
                                                
                                                col1, col2, col3 = st.columns(3)
                                                with col1:
                                                    if "graph_structure" in auto_res:
                                                        st.metric("Total Nodes", auto_res["graph_structure"].get("nodes", 0))
                                                        st.metric("Total Edges", auto_res["graph_structure"].get("edges", 0))
                                                with col2:
                                                    if "graph_structure" in auto_res:
                                                        st.metric("Graph Density", f"{auto_res['graph_structure'].get('density', 0):.4f}")
                                                        st.metric("Avg Degree", f"{auto_res['graph_structure'].get('avg_degree', 0):.2f}")
                                                with col3:
                                                    if "overall_quality" in auto_res:
                                                        st.metric("Overall Quality", f"{auto_res['overall_quality'].get('overall', 0):.2f}")
                                                        st.metric("Graph Structure", f"{auto_res['overall_quality'].get('graph_structure', 0):.2f}")
                                                
                                                # Show additional metrics in an expander
                                                with st.expander("📈 Detailed Automated Metrics"):
                                                    if "extraction_efficiency" in auto_res:
                                                        st.write("**Extraction Efficiency:**")
                                                        ef_metrics = auto_res["extraction_efficiency"]
                                                        st.write(f"- Triples per chunk: {ef_metrics.get('triples_per_chunk', 0):.2f}")
                                                        st.write(f"- Unique entities: {ef_metrics.get('unique_entities', 0)}")
                                                        st.write(f"- Unique relations: {ef_metrics.get('unique_relations', 0)}")
                                                    
                                                    if "financial_domain" in auto_res:
                                                        st.write("**Financial Domain Metrics:**")
                                                        fd_metrics = auto_res["financial_domain"]
                                                        st.write(f"- Financial entities: {fd_metrics.get('financial_entities', 0)}")
                                                        st.write(f"- Revenue relations: {fd_metrics.get('revenue_relations', 0)}")
                                                        st.write(f"- Risk relations: {fd_metrics.get('risk_relations', 0)}")
                                                    
                                                    if "temporal_analysis" in auto_res:
                                                        st.write("**Temporal Analysis:**")
                                                        temp_metrics = auto_res["temporal_analysis"]
                                                        st.write(f"- Temporal entities: {temp_metrics.get('temporal_entities', 0)}")
                                                        st.write(f"- Year span: {temp_metrics.get('year_span', 0)}")
                                        
                                    except Exception as e:
                                        st.error(f"Error evaluating {company}: {str(e)}")
                                        evaluation_results[company] = {"error": str(e)}
                                        
                                        with results_container.expander(f"❌ {company} - Failed", expanded=False):
                                            st.error(f"Error: {str(e)}")
                                
                                # Complete progress
                                progress_bar.progress(1.0)
                                status_text.text("✅ Batch evaluation complete!")
                                
                                # Show summary results
                                if results_data:
                                    st.subheader("📊 Summary Results")
                                    
                                    # Create summary DataFrame
                                    df = pd.DataFrame(results_data)
                                    
                                    # Display appropriate summary table based on evaluation type
                                    if eval_type == "LLM Evaluation":
                                        summary_cols = ['company', 'total_sampled_triples', 'correct_rate', 'partial_rate', 'incorrect_rate', 'avg_confidence']
                                        summary_df = df[summary_cols].copy()
                                        summary_df['correct_rate'] = summary_df['correct_rate'].apply(lambda x: f"{x:.1%}")
                                        summary_df['partial_rate'] = summary_df['partial_rate'].apply(lambda x: f"{x:.1%}")
                                        summary_df['incorrect_rate'] = summary_df['incorrect_rate'].apply(lambda x: f"{x:.1%}")
                                        summary_df['avg_confidence'] = summary_df['avg_confidence'].apply(lambda x: f"{x:.2f}")
                                    elif eval_type == "Automated Metrics":
                                        summary_cols = ['company', 'total_nodes', 'total_edges', 'graph_density', 'overall_quality_score']
                                        available_cols = [col for col in summary_cols if col in df.columns]
                                        summary_df = df[available_cols].copy()
                                        if 'graph_density' in summary_df.columns:
                                            summary_df['graph_density'] = summary_df['graph_density'].apply(lambda x: f"{x:.4f}")
                                        if 'overall_quality_score' in summary_df.columns:
                                            summary_df['overall_quality_score'] = summary_df['overall_quality_score'].apply(lambda x: f"{x:.2f}")
                                    else:  # Both
                                        # Show both LLM and automated metrics
                                        llm_cols = ['company', 'total_sampled_triples', 'correct_rate', 'avg_confidence']
                                        auto_cols = ['total_nodes', 'total_edges', 'overall_quality_score']
                                        
                                        available_cols = [col for col in llm_cols + auto_cols if col in df.columns]
                                        summary_df = df[available_cols].copy()
                                        
                                        # Format columns
                                        if 'correct_rate' in summary_df.columns:
                                            summary_df['correct_rate'] = summary_df['correct_rate'].apply(lambda x: f"{x:.1%}")
                                        if 'avg_confidence' in summary_df.columns:
                                            summary_df['avg_confidence'] = summary_df['avg_confidence'].apply(lambda x: f"{x:.2f}")
                                        if 'overall_quality_score' in summary_df.columns:
                                            summary_df['overall_quality_score'] = summary_df['overall_quality_score'].apply(lambda x: f"{x:.2f}")
                                    
                                    st.dataframe(summary_df, use_container_width=True)
                                    
                                    # Overall statistics based on evaluation type
                                    col1, col2, col3, col4 = st.columns(4)
                                    with col1:
                                        companies_evaluated = len(df)
                                        st.metric("Companies Evaluated", companies_evaluated)
                                    
                                    if eval_type in ["LLM Evaluation", "Both"] and 'total_sampled_triples' in df.columns:
                                        with col2:
                                            total_triples_evaluated = df['total_sampled_triples'].sum()
                                            st.metric("Total Triples Evaluated", total_triples_evaluated)
                                        with col3:
                                            if 'correct_rate' in df.columns:
                                                avg_correct_rate = df['correct_rate'].mean()
                                                st.metric("Average Correct Rate", f"{avg_correct_rate:.1%}")
                                        with col4:
                                            if 'avg_confidence' in df.columns:
                                                avg_confidence = df['avg_confidence'].mean()
                                                st.metric("Average Confidence", f"{avg_confidence:.2f}")
                                    
                                    if eval_type in ["Automated Metrics", "Both"]:
                                        if eval_type == "Automated Metrics":  # Use remaining columns for automated metrics only
                                            with col2:
                                                if 'total_nodes' in df.columns:
                                                    total_nodes = df['total_nodes'].sum()
                                                    st.metric("Total Nodes", total_nodes)
                                            with col3:
                                                if 'total_edges' in df.columns:
                                                    total_edges = df['total_edges'].sum()
                                                    st.metric("Total Edges", total_edges)
                                            with col4:
                                                if 'overall_quality_score' in df.columns:
                                                    avg_quality = df['overall_quality_score'].mean()
                                                    st.metric("Avg Quality Score", f"{avg_quality:.2f}")
                                        else:  # "Both" - show key automated metrics in a second row
                                            st.write("")  # Spacing
                                            col1_auto, col2_auto, col3_auto, col4_auto = st.columns(4)
                                            with col1_auto:
                                                if 'total_nodes' in df.columns:
                                                    total_nodes = df['total_nodes'].sum()
                                                    st.metric("Total Nodes", total_nodes)
                                            with col2_auto:
                                                if 'total_edges' in df.columns:
                                                    total_edges = df['total_edges'].sum()
                                                    st.metric("Total Edges", total_edges)
                                            with col3_auto:
                                                if 'graph_density' in df.columns:
                                                    avg_density = df['graph_density'].mean()
                                                    st.metric("Avg Graph Density", f"{avg_density:.4f}")
                                            with col4_auto:
                                                if 'overall_quality_score' in df.columns:
                                                    avg_quality = df['overall_quality_score'].mean()
                                                    st.metric("Avg Quality Score", f"{avg_quality:.2f}")
                                    
                                    # CSV Download
                                    st.subheader("📥 Download Results")
                                    
                                    # Determine filename based on evaluation type and method
                                    if eval_type == "LLM Evaluation":
                                        if eval_method == "Random Sampling":
                                            filename = f"batch_llm_evaluation_random{total_triples}.csv"
                                        else:
                                            filename = f"batch_llm_evaluation_perchunk{samples_per_chunk}.csv"
                                    elif eval_type == "Automated Metrics":
                                        filename = f"batch_automated_metrics.csv"
                                    else:  # Both
                                        if eval_method == "Random Sampling":
                                            filename = f"batch_complete_evaluation_random{total_triples}.csv"
                                        else:
                                            filename = f"batch_complete_evaluation_perchunk{samples_per_chunk}.csv"
                                    
                                    csv_data = df.to_csv(index=False)
                                    st.download_button(
                                        label="📊 Download Full Results CSV",
                                        data=csv_data,
                                        file_name=filename,
                                        mime="text/csv"
                                    )
                                    
                                    # Summary CSV
                                    summary_csv = summary_df.to_csv(index=False)
                                    st.download_button(
                                        label="📋 Download Summary CSV", 
                                        data=summary_csv,
                                        file_name=f"summary_{filename}",
                                        mime="text/csv"
                                    )
                                    
                                    st.success(f"✅ Batch evaluation completed! Results saved to eval/results/ and available for download.")
                                
                        except ImportError as e:
                            st.error(f"Could not import evaluation modules: {str(e)}")
                            st.info("Make sure the eval/ directory and modules are available.")
                            st.info("💡 **Tip**: Try 'Automated Metrics' only if you're having import issues with LLM evaluation.")
                        except Exception as e:
                            st.error(f"Unexpected error during batch evaluation: {str(e)}")
                    
                    # Manual command reference
                    with st.expander("💻 Manual Command Reference", expanded=False):
                        st.markdown("""
                        **Alternative: Run from terminal:**
                        ```bash
                        # Run automated metrics for all companies
                        python -m eval.automated_metrics --all --output eval/results/all_companies_automated.json
                        
                        # Run LLM evaluation for all companies (50 random triples each)
                        python -m eval.company_evaluator --total 50
                        
                        # Run LLM evaluation with per-chunk sampling (3 triples per chunk)
                        python -m eval.company_evaluator --samples 3
                        ```
                        
                        Results will be saved in `eval/results/` with both individual company reports and comparative analysis.
                        """)
                
                # Tab 9: How It Works
                with tabs[8]:
                    st.header("System Guide: QA RAG")
                    
                    st.markdown("""
                    **A comprehensive Knowledge Graph system for SEC 10-K financial documents with Azure OpenAI integration for demo**
                    
                    This guide covers the complete end-to-end pipeline from PDF ingestion to conversational QA, 
                    including architecture, algorithms, evaluation, and comparisons to state-of-the-art research.
                    """)
                    
                    # System Architecture Overview
                    st.subheader(" System Architecture Overview")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.info("""
                        **Core Pipeline Phases:**
                        1. PDF Ingestion & Table-aware Text Extraction
                        2. Table-aware Chunking for LLM Processing
                        3. Triple Extraction via Azure OpenAI
                        4. Normalization & Deduplication
                        5. Schema (Predicate) Canonicalization
                        6. Entity Canonicalization
                        7. Knowledge Graph Construction
                        8. Vector Indexing with FAISS
                        9. Agentic Hybrid RAG (Vector + Graph)
                        10. Neo4j Export & Evaluation
                        """)
                    
                    with col2:
                        st.success("""
                        **Key Technologies:**
                        - **Azure OpenAI**: gpt-4o (QA), o1 (evaluation), gpt-4o-mini (bulk), text-embedding-3-large
                        - **Graph Database**: Neo4j Community Edition
                        - **Vector Store**: FAISS with cosine similarity
                        - **UI Framework**: Streamlit
                        - **Graph Processing**: Local GraphML, Neo4j
                        - **PDF Processing**: pdfplumber and pypdf2 with table extraction
                        - **NLP**: NLTK for lemmatization and POS tagging
                        """)
                    
                    # Company-Level Deduplication
                    st.subheader("🏢 Company-Level Data Management")
                    
                    st.markdown("""
                    **Advanced Multi-PDF Processing with Intelligent Deduplication**
                    
                    The system handles multiple PDFs from the same company (e.g., AAPL_2020.pdf, AAPL_2021.pdf) with sophisticated deduplication:
                    """)
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("""
                        **Source Tracking**
                        - Maintains `data_sources.json` per company
                        - Prevents reprocessing of identical files
                        - Tracks processing timestamps and statistics
                        - Supports selective data clearing
                        """)
                    
                    with col2:
                        st.markdown("""
                        **Triple-Level Deduplication**
                        - Normalizes (subject, predicate, object) tuples
                        - Uses semantic similarity for entity merging
                        - Preserves source provenance for traceability
                        - Handles cross-document entity resolution
                        """)
                    
                    with col3:
                        st.markdown("""
                        **Consolidated Knowledge Graphs**
                        - Merges data across multiple company sources
                        - Rebuilds unified NetworkX graphs
                        - Updates FAISS indices automatically
                        - Maintains schema consistency
                        """)
                    
                    # Pipeline Phases in Detail
                    st.subheader("🔄 Detailed Pipeline Phases")
                    
                    # Phase 1: Document Ingestion
                    with st.expander("1: Document Ingestion & Preparation", expanded=False):
                        st.markdown("""
                        **1.1: PDF Loading and Text Extraction**
                        - Uses `pdfplumber` for accurate multi-column and tabular text extraction
                        - Handles complex layouts with `x_tolerance=2, y_tolerance=2`
                        - Extracts ~100k+ characters from typical 10-K filings
                        
                        **1.2: Table Identification and Extraction**
                        - `page.extract_tables()` preserves financial data structure
                        - Wraps tables with markers: `--- TABLE P-I ---` ... `--- END TABLE P-I ---`
                        - Prevents table fragmentation during text processing
                        
                        **1.3: Text Aggregation and Cleaning**
                        - Concatenates per-page text with table blocks
                        - Normalizes whitespace (collapses 3+ newlines to `\\n\\n`)
                        - Preserves table semantics and document structure
                        """)
                    
                    # Phase 2: Chunking
                    with st.expander("2: Table-Aware Text Chunking", expanded=False):
                        st.markdown("""
                        **Intelligent Chunking Strategy:**
                        - `RecursiveCharacterTextSplitter` with prioritized separators: `["\\n\\n\\n", "\\n\\n", "\\n", ". ", ", ", " ", ""]`
                        - **Table Protection**: Identifies tables >80% of chunk_size, processes separately
                        - **Parameters**: `chunk_size=1536`, `chunk_overlap=~20%`
                        
                        **Why This Matters:**
                        - Preserves semantic integrity of financial tables
                        - Reduces boundary artifacts in LLM processing
                        - Improves extraction quality and reduces failures
                        """)
                    
                    # Phase 3: Triple Extraction
                    with st.expander("3: LLM Triple Extraction", expanded=False):
                        st.markdown("""
                        **Azure OpenAI Integration:**
                        - **Primary Model**: `gpt-4o-mini` for cost-efficient bulk processing
                        - **Structured Output**: Pydantic models with `instructor` library
                        - **Parallel Processing**: `ThreadPoolExecutor` with configurable `batch_size=10`, `max_workers=4`
                        
                        **Robustness Features:**
                        - Retry logic with exponential backoff (up to 3 attempts)
                        - Graceful error handling and failure tracking
                        - Rich system prompts with "Preferred Predicates" guidance
                        
                        **Performance Optimization:**
                        - Batched API calls to maximize throughput
                        - Dynamic concurrency adjustment based on rate limits
                        - Comprehensive error logging and recovery
                        """)
                    
                    # Phase 4: Normalization
                    with st.expander("4: Normalization & Deduplication", expanded=False):
                        st.markdown("""
                        **Advanced Text Normalization:**
                        - **POS-Aware Lemmatization**: `nltk.word_tokenize` + `nltk.pos_tag` + `WordNetLemmatizer`
                        - **Surface Variation Reduction**: "acquired" → "acquire", "companies" → "company"
                        - **Cleaning Pipeline**: Lowercase, strip whitespace, collapse spaces
                        
                        **Deduplication Strategy:**
                        - Set-based deduplication on `(normalized_subject, normalized_predicate, normalized_object)`
                        - Filters empty triples after normalization
                        - Preserves source chunk provenance for traceability
                        """)
                    
                    # Phase 5: Schema Canonicalization
                    with st.expander("5: Schema (Predicate) Canonicalization", expanded=False):
                        st.markdown("""
                        **Semantic Schema Unification:**
                        - **Definition Generation**: LLM creates concise relation definitions
                        - **Embedding-Based Grouping**: Azure OpenAI `text-embedding-3-large` (3072 dimensions)
                        - **Similarity Threshold**: Groups predicates with cosine similarity > 0.90
                        
                        **Process Flow:**
                        1. Extract unique predicates from normalized triples
                        2. Generate LLM definitions for each predicate
                        3. Compute embedding vectors for semantic comparison
                        4. Group synonymous relations (e.g., "generated revenue" → "generated_revenue")
                        5. Update all triples with canonical predicate labels
                        """)
                    
                    # Phase 6: Entity Canonicalization
                    with st.expander("6: Entity Canonicalization", expanded=False):
                        st.markdown("""
                        **Intelligent Entity Merging:**
                        - **Candidate Filtering**: Excludes entities with digits (dates, amounts, IDs)
                        - **Embedding Similarity**: Groups entity aliases using cosine similarity > 0.90
                        - **Canonical Mapping**: "apple" → "apple inc", "u.s." → "united states"
                        
                        **Benefits:**
                        - Reduces node duplication in knowledge graphs
                        - Improves entity linking accuracy in QA
                        - Maintains entity provenance and traceability
                        """)
                    
                    # Phase 7: Graph Construction
                    with st.expander("7: Knowledge Graph Construction", expanded=False):
                        st.markdown("""
                        **Multi-Format Graph Persistence:**
                        - **NetworkX MultiGraph**: In-memory graph processing
                        - **GraphML Format**: Machine-readable, interoperable storage
                        - **PyVis HTML**: Interactive visualization with physics simulation
                        - **Neo4j Export**: Production-ready graph database integration
                        
                        **Graph Structure:**
                        - **Nodes**: Canonical entities with unique identifiers
                        - **Edges**: Canonical predicates as relationship types
                        - **Attributes**: Source provenance and metadata preservation
                        """)
                    
                    # Vector Indexing
                    st.subheader("Vector Indexing with FAISS")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("""
                        **Multi-Level Indexing Strategy:**
                        - **Triples Index**: "subject predicate object" text with full metadata
                        - **Chunks Index**: Raw chunk content with provenance
                        - **Nodes Index**: Entity labels for semantic entity search
                        
                        **Technical Implementation:**
                        - **Embeddings**: Azure OpenAI `text-embedding-3-large` (3072D)
                        - **Index Type**: `IndexFlatIP` for cosine similarity via dot product
                        - **Normalization**: L2 normalized vectors for accurate similarity
                        """)
                    
                    with col2:
                        st.markdown("""
                        **Per-Company Organization:**
                        - Separate FAISS indices per company for efficiency
                        - Global indices for cross-company search
                        - Metadata preservation: `triples_meta.json`, `chunks_meta.json`, `nodes_meta.json`
                        
                        **Query Processing:**
                        - Embed query → top-k per index → merge results
                        - `format_vector_context` produces compact, provenance-rich context
                        - Configurable top-k values (typically 10-15 per index)
                        """)
                    
                    # Neo4j Integration
                    st.subheader("Neo4j Graph Database Integration")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.info("""
                        **Database Schema:**
                        - **Nodes**: Label `Entity` with unique `name` property
                        - **Constraints**: `CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE`
                        - **Relationships**: Uppercase canonical predicate types
                        
                        **Export Features:**
                        - `export_networkx_to_neo4j()` handles node merging by name
                        - Bulk export scripts for multiple companies
                        - Clear existing relationships option for clean updates
                        """)
                    
                    with col2:
                        st.success("""
                        **Production Benefits:**
                        - **Neo4j Browser**: Professional graph visualization
                        - **Cypher Queries**: Powerful graph query language
                        - **Scalability**: Handles large graphs efficiently
                        - **ACID Compliance**: Production-ready data integrity
                        
                        **Future Enhancements:**
                        - Direct Cypher queries in RAG pipeline
                        - Real-time graph updates
                        - Advanced graph algorithms (PageRank, centrality)
                        """)
                    
                    # RAG Strategy Overview
                    st.subheader("RAG Strategy Comparison")
                    
                    st.markdown("""
                    **This system implements two sophisticated retrieval strategies for answering questions about financial knowledge graphs.
                    Understanding how they work will help you choose the best approach for your queries.**
                    """)
                    
                    # Strategy Overview
                    st.subheader("Strategy Overview")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("""
                        ### Vector-First (Global QA)
                        **Philosophy**: *"Let the data tell us which company is most relevant"*
                        
                        **Best for:**
                        - Cross-company comparisons
                        - Exploratory questions
                        - When you don't know which company to focus on
                        
                        **Example Questions:**
                        - "Which company had the highest R&D spending?"
                        - "Compare revenue growth across tech companies"
                        - "Find companies with supply chain risks"
                        """)
                    
                    with col2:
                        st.markdown("""
                        ### ⚡ Hybrid (Company-Specific QA)
                        **Philosophy**: *"Start with known company's graph structure"*
                        
                        **Best for:**
                        - Deep company-specific analysis
                        - Detailed financial breakdowns
                        - When you know which company to analyze
                        
                        **Example Questions:**
                        - "What was Apple's revenue breakdown by segment?"
                        - "Explain Google's R&D investment strategy"
                        - "How did Microsoft's cloud revenue change?"
                        """)
                    
                    # Process Flow Diagram
                    st.subheader("🔄 Process Flow Diagram")
                    
                    # Mermaid diagram
                    mermaid_diagram = '''
graph TD
    A["User Query: What was Apple's revenue in 2020?"] --> B{Strategy Selection}
    
    B -->|Vector-First| C[Vector-First RAG]
    B -->|Hybrid| D[Hybrid RAG]
    
    %% Vector-First Flow
    C --> E["1. Global FAISS Search"]
    E --> F["Search Triples Index<br/>Top 20 results"]
    E --> G["Search Chunks Index<br/>Top 10 results"]
    E --> H["Search Nodes Index<br/>Top 10 results"]
    
    F --> I["Infer Company<br/>from Context"]
    G --> I
    H --> I
    
    I --> J{Company Identified?}
    J -->|Yes| K["2. Company Graph Traversal"]
    J -->|No| L["Use Vector Context Only"]
    
    K --> M["Entity Linking in Company KG"]
    M --> N["3-hop Neighborhood<br/>Expansion"]
    N --> O["Merge Vector + Graph Context"]
    L --> P["Vector Context Only"]
    
    %% Hybrid Flow
    D --> Q["1. Entity Linking"]
    Q --> R["Find Entities in Question<br/>using LLM + Fuzzy Match"]
    R --> S{Entities Found?}
    
    S -->|Yes| T["2. Graph Traversal"]
    S -->|No| U["Fallback to Vector"]
    
    T --> V["3-hop Neighborhood<br/>from Linked Entities"]
    V --> W["Extract Graph Triples"]
    
    U --> X["3. Vector Search"]
    T --> X
    
    X --> Y["FAISS Search:<br/>Triples + Chunks + Nodes"]
    Y --> Z["Merge All Contexts"]
    
    %% Final Steps
    O --> AA["Generate Answer<br/>using  LLM   "]
    P --> AA
    Z --> AA
    
    AA --> BB["Return Answer + Context"]
    
    %% Styling
    classDef vectorFirst fill:#e1f5fe
    classDef hybrid fill:#f3e5f5
    classDef llm fill:#fff3e0
    classDef result fill:#e8f5e8
    
    class C,E,F,G,H,I,J,K,L,M,N,O,P vectorFirst
    class D,Q,R,S,T,U,V,W,X,Y,Z hybrid
    class AA llm
    class BB result
                    '''
                    
                    # Since Streamlit doesn't natively support Mermaid, let's create a visual flow using columns and text
                    st.markdown("""
                    **Process Flow Overview:**
                    """)
                    
                    # Create visual flow using columns
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("""
                        ### 🚀 Vector-First Strategy Flow
                        
                        ```
                        1️⃣ User Query
                           ↓
                        2️⃣ Global FAISS Search
                           ├── Search Triples (Top 20)
                           ├── Search Chunks (Top 10)
                           └── Search Nodes (Top 10)
                           ↓
                        3️⃣ Infer Company from Context
                           ↓
                        4️⃣ Company Graph Traversal
                           ├── Entity Linking
                           └── 3-hop Expansion
                           ↓
                        5️⃣ Merge Vector + Graph Context
                           ↓
                        6️⃣ Generate Answer ( LLM   )
                        ```
                        """)
                    
                    with col2:
                        st.markdown("""
                        ### ⚡ Hybrid Strategy Flow
                        
                        ```
                        1️⃣ User Query + Known Company
                           ↓
                        2️⃣ Direct Entity Linking
                           ├── LLM-based matching
                           ├── Fuzzy matching
                           └── Substring matching
                           ↓
                        3️⃣ Graph Traversal
                           ├── 3-hop Neighborhood
                           └── Extract Triples
                           ↓
                        4️⃣ Vector Search Enhancement
                           ├── Company Triples
                           ├── Company Chunks
                           └── Company Nodes
                           ↓
                        5️⃣ Merge All Contexts
                           ↓
                        6️⃣ Generate Answer ( LLM   )
                        ```
                        """)
                    
                    # Add a visual comparison
                    st.markdown("""
                    ---
                    ### 🔄 Key Diferences
                    """)
                    
                    col1, col2, col3 = st.columns([1, 0.1, 1])
                    
                    with col1:
                        st.info("""
                        **Vector-First Approach** \n
                        
                        \n **Scope**: Global (All Companies)
                        \n **Discovery**: Data-driven company selection
                        \n **Strength**: Cross-company insights
                        \n **Speed**: Slower (comprehensive search)
                        
                        \n **Flow**: Global Search → Company Discovery → Focused Analysis
                        """)
                    
                    with col2:
                        st.markdown("**VS**")
                    
                    with col3:
                        st.success("""
                        **Hybrid Approach** \n
                        
                        \n **Scope**: Company-specific
                        \n **Discovery**: Pre-selected company
                        \n **Strength**: Deep company analysis
                        \n **Speed**: Faster (targeted search)
                        
                        \n **Flow**: Company Selection → Entity Linking → Enhanced Search
                        """)
                    
                    # Detailed Explanations
                    st.subheader("🎯 Detailed Process Breakdown")
                    
                    # Vector-First Explanation
                    with st.expander("🚀 Vector-First Strategy Deep Dive"):
                        st.markdown("""
                        ### Step 1: Global Vector Search
                        ```python
                        # Search across ALL companies simultaneously
                        global_faiss_search(query="What was Apple's revenue?")
                        ├── Triples Index: 20 most relevant triples across all companies
                        ├── Chunks Index: 10 most relevant text chunks 
                        └── Nodes Index: 10 most relevant entities
                        ```
                        
                        ### Step 2: Company Inference
                        ```python
                        # Analyze results to identify the most relevant company
                        context_analysis(vector_results) 
                        → "APPLE mentioned 15 times, GOOGLE 2 times" 
                        → selected_company = "APPLE"
                        ```
                        
                        ### Step 3: Targeted Graph Traversal
                        ```python
                        # Now focus on Apple's specific knowledge graph
                        apple_kg.entity_linking("revenue") 
                        → 3-hop neighborhood expansion
                        → Extract related triples about Apple's financials
                        ```
                        
                        ### Step 4: Context Merging
                        ```python
                        final_context = vector_context + graph_context
                        # Rich context from both global search AND Apple-specific graph
                        ```
                        
                        **Advantages:**
                        - 🌐 **Global perspective** - finds the most relevant company automatically
                        - 🔍 **Cross-company insights** - can compare multiple companies
                        - 🎯 **Smart focusing** - narrows down to specific company after broad search
                        - 📊 **Comprehensive coverage** - doesn't miss relevant information from other companies
                        """)
                    
                    # Hybrid Explanation
                    with st.expander("⚡ Hybrid Strategy Deep Dive"):
                        st.markdown("""
                        ### Step 1: Direct Entity Linking
                        ```python
                        # Already know we're asking about a specific company (e.g., Apple)
                        apple_kg.find_entities("revenue", "2020") 
                        → Uses LLM + fuzzy matching + substring search
                        → Links: ["revenue", "net_sales", "2020", "fiscal_year"]
                        ```
                        
                        ### Step 2: Graph Neighborhood Expansion
                        ```python
                        # Traverse Apple's graph from linked entities
                        for entity in linked_entities:
                            expand_3_hops(entity) 
                        → revenue → reported_by → Apple
                        → revenue → for_period → 2020
                        → revenue → amount → $274.5_billion
                        ```
                        
                        ### Step 3: Vector Search Enhancement
                        ```python
                        # Search Apple's specific FAISS indices
                        apple_vector_search(query) 
                        ├── Apple triples about revenue
                        ├── Apple chunks mentioning 2020 financials
                        └── Apple nodes related to financial metrics
                        ```
                        
                        ### Step 4: Context Fusion
                        ```python
                        # Combine structured graph knowledge with semantic vector matches
                        hybrid_context = graph_triples + vector_triples + text_chunks
                        ```
                        
                        **Advantages:**
                        - ⚡ **Fast and focused** - starts with known company's graph structure
                        - 🏗️ **Structured knowledge** - leverages graph relationships directly
                        - 🎯 **Deep analysis** - provides detailed company-specific insights
                        - 🔗 **Rich connections** - follows actual knowledge graph relationships
                        """)
                    
                    # Technical Implementation
                    with st.expander("🔧 Technical Implementation Details"):
                        st.markdown("""
                        ### Vector Indices Structure
                        ```
                        companies/
                        ├── _GLOBAL/faiss/          # Vector-First uses this
                        │   ├── triples.index       # All companies' triples
                        │   ├── chunks.index        # All companies' chunks  
                        │   └── nodes.index         # All companies' entities
                        └── APPLE/faiss/            # Hybrid uses this
                            ├── triples.index       # Apple-specific triples
                            ├── chunks.index        # Apple-specific chunks
                            └── nodes.index         # Apple-specific entities
                        ```
                        
                        ### Entity Linking Methods
                        Both strategies use multiple approaches:
                        1. **LLM-based**: "Find entities in: 'Apple revenue 2020'"
                        2. **Fuzzy matching**: "revenue" → "net_sales", "total_revenue"  
                        3. **Substring matching**: "2020" → "fiscal_year_2020"
                        4. **Embedding similarity**: semantic matching of concepts
                        
                        ### Graph Traversal
                        - **Depth**: 3-hop neighborhood expansion
                        - **Max triples**: Up to 500 triples per query
                        - **Filtering**: Entity types and relationship preferences
                        - **Backends**: Neo4j (live) or GraphML (cached)
                        
                        ### LLM Integration
                        - **Answer Generation**:  LLM for high-quality responses
                        - **Entity Linking**:  LLM for understanding query entities
                        - **Fallbacks**: Ollama for bulk processing tasks
                        """)
                    
                    # Comparison Table
                    st.subheader("📊 Strategy Comparison")
                    
                    comparison_data = {
                        "Aspect": [
                            "Starting Point", 
                            "Company Discovery", 
                            "Primary Strength", 
                            "Context Richness", 
                            "Performance", 
                            "Best For"
                        ],
                        "Vector-First": [
                            "Global search across all companies",
                            "Inferred from vector search results",
                            "Great for exploratory queries",
                            "Broader but potentially less focused",
                            "Slower (searches everything first)",
                            "Which company had the highest revenue?"
                        ],
                        "Hybrid": [
                            "Known company's graph structure",
                            "Pre-specified",
                            "Excellent for deep company-specific questions",
                            "Deeper and more structured",
                            "Faster (targeted from start)",
                            "What was Apple's revenue breakdown?"
                        ]
                    }
                    
                    comparison_df = pd.DataFrame(comparison_data)
                    st.dataframe(comparison_df, use_container_width=True)
                    
                    # Try It Out Section
                    st.subheader("🎮 Try Both Strategies")
                    
                    st.markdown("""
                    ### Vector-First Strategy
                    1. Go to the **"Global QA (Preindexed)"** tab
                    2. Try questions like:
                       - *"Which company had the highest R&D spending?"*
                       - *"Compare revenue growth across companies"*
                       - *"Find companies mentioning supply chain risks"*
                    
                    ### Hybrid Strategy  
                    1. Go to the **"Query Graph (RAG)"** tab
                    2. Select a specific company (e.g., APPLE, GOOGLE)
                    3. Try questions like:
                       - *"What was Apple's R&D spending breakdown?"*
                       - *"Explain Google's cloud revenue strategy"*
                       - *"How did Microsoft's operating margins change?"*
                    
                    ### 🧠 Both strategies use ** LLM   ** for final answer generation, ensuring high-quality, coherent responses!
                    """)
                    
                    # Performance Tips
                    st.subheader("⚡ Performance Tips")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.info("""
                        **For Vector-First:**
                        - Use broad, exploratory questions
                        - Let the system discover relevant companies
                        - Great for research and discovery
                        - Expect slightly longer response times
                        """)
                    
                    with col2:
                        st.info("""
                        **For Hybrid:**
                        - Use specific, targeted questions
                        - Know which company you want to analyze
                        - Great for detailed analysis
                        - Faster response times
                        """)
                    
                    # NEW: Conversational QA Architecture
                    st.subheader("Conversational QA Architecture")
                    
                    st.markdown("""
                    This system now implements advanced conversational capabilities with memory and temporal reasoning,
                    building on the foundational Vector-First and Hybrid strategies described above.
                    """)
                    
                    conv_col1, conv_col2 = st.columns(2)
                    
                    with conv_col1:
                        st.markdown("""
                        **Company-Specific Conversations**
                        
                        ```
                        User Question
                           ↓
                        Conversation History Analysis
                           ├── Previous Questions Context
                           ├── Temporal Entity Tracking
                           └── Context Integration
                           ↓
                        Enhanced Retrieval
                           ├── Vector Search (FAISS)
                           ├── Graph Traversal (Neo4j/GraphML)
                           └── Context Merging
                           ↓
                        Temporal Reasoning
                           ├── Time Pattern Detection
                           ├── Trend Analysis
                           └── Reasoning Chain Generation
                           ↓
                        Structured Answer Generation
                        ```
                        """)
                    
                    with conv_col2:
                        st.markdown("""
                        **Global Cross-Company Analysis**
                        
                        ```
                        Cross-Company Question
                           ↓
                        Global Conversation Context
                           ├── Multi-Company History
                           ├── Comparative Analysis Memory
                           └── Global Temporal Patterns
                           ↓
                        Vector-First Discovery
                           ├── Global FAISS Search
                           ├── Company Inference
                           └── Relevance Ranking
                           ↓
                        Company-Specific Deep Dive
                           ├── Selected Company KG
                           ├── Comparative Context
                           └── Timeline Analysis
                           ↓
                        Comparative Answer with Insights
                        ```
                        """)
                    
                    # Conversational Memory System
                    st.subheader("Conversational Memory System")
                    
                    with st.expander("Memory Architecture Details"):
                        memory_col1, memory_col2 = st.columns(2)
                        
                        with memory_col1:
                            st.markdown("""
                            **Per-Company Agents**
                            - Individual conversation history per company
                            - Company-specific temporal entity tracking
                            - Context building from previous interactions
                            - Reasoning chain continuity
                            - Export/import conversation logs
                            """)
                        
                        with memory_col2:
                            st.markdown("""
                            **Global Agent**
                            - Cross-company conversation memory
                            - Multi-company comparative analysis
                            - Global temporal pattern recognition
                            - Company discovery from context
                            - Comprehensive conversation export
                            """)
                        
                        st.info("""
                        **Conversation Turn Structure:**
                        - Timestamp and question tracking
                        - Answer with reasoning chains
                        - Temporal entities extracted
                        - Context used for generation
                        - Company association (if applicable)
                        """)
                    
                    # Advanced Temporal Reasoning
                    st.subheader("Advanced Temporal Reasoning")
                    
                    with st.expander("Temporal Analysis Engine"):
                        temporal_col1, temporal_col2 = st.columns(2)
                        
                        with temporal_col1:
                            st.markdown("""
                            **Temporal Entity Detection**
                            - Years, quarters, fiscal periods
                            - Relative time expressions
                            - Change indicators (growth, decline)
                            - Temporal prepositions
                            - Business cycle terminology
                            """)
                        
                        with temporal_col2:
                            st.markdown("""
                            **Temporal Reasoning Process**
                            - Pattern extraction from questions
                            - Historical context integration
                            - Trend analysis and projections
                            - Comparative temporal analysis
                            - Timeline insight generation
                            """)
                        
                        st.success("""
                        **Enhanced Answer Format:**
                        - **Temporal Context**: Key time periods and trends identified
                        - **Main Answer**: Response with temporal reasoning integrated
                        - **Reasoning Chain**: Step-by-step analytical process
                        - **Timeline Insights**: Notable temporal patterns and relationships
                        """)
                    
                    # Enhanced Features Overview
                    st.subheader("Enhanced Conversational Features")
                    
                    feature_col1, feature_col2 = st.columns(2)
                    
                    with feature_col1:
                        st.info("""
                        **Memory & Context**
                        - Session-based conversation persistence
                        - Context window optimization
                        - Previous question integration
                        - Follow-up question understanding
                        - Conversation export capabilities
                        
                        **Temporal Intelligence**
                        - Automatic time entity extraction
                        - Temporal relationship analysis
                        - Timeline pattern recognition
                        - Historical trend analysis
                        - Time-based comparative insights
                        """)
                    
                    with feature_col2:
                        st.success("""
                        **Advanced Answer Generation**
                        - Structured response formatting
                        - Step-by-step reasoning chains
                        - Timeline insights highlighting
                        - Context-aware follow-ups
                        - Multi-turn conversation coherence
                        
                        **Quality Assurance**
                        - Conversation coherence checking
                        - Temporal accuracy validation
                        - Context relevance assessment
                        - Reasoning chain verification
                        - Answer consistency tracking
                        """)
                    
                    # Conversation Patterns
                    st.subheader("Conversation Pattern Examples")
                    
                    pattern_col1, pattern_col2 = st.columns(2)
                    
                    with pattern_col1:
                        st.markdown("""
                        **Exploratory Analysis Pattern**
                        ```
                        1. "What companies had revenue growth in 2020?"
                        2. "How did their strategies differ?"
                        3. "Which had the best margins?"
                        4. "Show me their quarterly patterns"
                        ```
                        
                        **Deep Dive Analysis Pattern**
                        ```
                        1. "What was Apple's main revenue source in 2020?"
                        2. "How did it change from previous years?"
                        3. "What risks did they identify?"
                        4. "How are they addressing those risks?"
                        ```
                        """)
                    
                    with pattern_col2:
                        st.markdown("""
                        **Comparative Analysis Pattern**
                        ```
                        1. "Compare Apple and Microsoft's R&D spending"
                        2. "Which company invested more in AI?"
                        3. "How did their approaches differ?"
                        4. "What were the outcomes by quarter?"
                        ```
                        
                        **Temporal Analysis Pattern**
                        ```
                        1. "Show me Google's revenue trends over 3 years"
                        2. "What drove the changes in 2020?"
                        3. "How did COVID impact their business?"
                        4. "Which segments recovered fastest?"
                        ```
                        """)
                    
                    # Technical Architecture Extensions
                    st.subheader("Extended Technical Architecture")
                    
                    with st.expander("Conversational AI Engine"):
                        st.markdown("""
                        **Memory Management:**
                        - Session-based conversation persistence
                        - Context window optimization
                        - Temporal entity continuity
                        - Reasoning chain tracking
                        - Turn-based conversation state
                        
                        **Enhanced Prompting:**
                        - Conversation history integration
                        - Temporal reasoning emphasis
                        - Structured response formatting
                        - Context-aware question understanding
                        - Multi-turn coherence maintenance
                        
                        **LLM Integration:**
                        -  LLM    for QA responses
                        - Ollama for bulk processing
                        - Temperature control for consistency
                        - Fallback mechanisms for reliability
                        - Response validation and parsing
                        """)
                    
                    with st.expander("Temporal Reasoning Implementation"):
                        st.markdown("""
                        **Pattern Recognition:**
                        ```python
                        temporal_patterns = [
                            r'\\b(20\\d{2})\\b',           # Years like 2020, 2021
                            r'\\b(Q[1-4])\\b',            # Quarters like Q1, Q2
                            r'\\b(fiscal\\s+year)\\b',    # Fiscal year
                            r'\\b(year\\s+over\\s+year)\\b', # YoY
                            r'\\b(increased?|decreased?)\\b' # Change indicators
                        ]
                        ```
                        
                        **Context Integration:**
                        - Previous conversation analysis
                        - Temporal entity extraction
                        - Historical pattern recognition
                        - Timeline construction
                        - Trend analysis integration
                        
                        **Response Enhancement:**
                        - Temporal context highlighting
                        - Reasoning chain generation
                        - Timeline insight extraction
                        - Pattern explanation
                        - Comparative temporal analysis
                        """)
                    
                    with st.expander("Conversation Management System"):
                        st.markdown("""
                        **Agent Architecture:**
                        ```python
                        class ConversationalQAAgent:
                            - conversation_history: List[ConversationTurn]
                            - max_history: int = 10
                            - temporal_patterns: List[str]
                            
                            def ask_conversational(question, company, **kwargs):
                                # Build conversation context
                                # Extract temporal entities
                                # Generate enhanced prompt
                                # Process with temporal reasoning
                                # Update conversation history
                        ```
                        
                        **Turn Management:**
                        - Timestamp tracking
                        - Question-answer pairing
                        - Context preservation
                        - Temporal entity linking
                        - Reasoning chain storage
                        
                        **Export Capabilities:**
                        - JSON conversation logs
                        - Temporal entity maps
                        - Reasoning chain documentation
                        - Context usage analysis
                        - Performance metrics
                        """)
                    
                    # Performance Optimization for Conversations
                    st.subheader("Conversational Performance Optimization")
                    
                    perf_col1, perf_col2, perf_col3 = st.columns(3)
                    
                    with perf_col1:
                        st.info("""
                        **For Speed**
                        - Limit conversation history depth
                        - Use efficient temporal pattern matching
                        - Cache conversation contexts
                        - Optimize reasoning chain generation
                        """)
                    
                    with perf_col2:
                        st.success("""
                        **For Accuracy**
                        - Allow deeper conversation context
                        - Enable full reasoning chains
                        - Use comprehensive temporal analysis
                        - Maintain conversation coherence
                        """)
                    
                    with perf_col3:
                        st.warning("""
                        **For Scale**
                        - Export conversations regularly
                        - Monitor memory usage
                        - Batch similar conversations
                        - Use conversation summarization
                        """)
                    
                    # Advanced Usage Guidelines
                    st.subheader("Advanced Usage Guidelines")
                    
                    with st.expander("Best Practices for Conversational QA"):
                        st.markdown("""
                        **Conversation Starters:**
                        - Begin with broad, exploratory questions
                        - Include specific time periods when relevant
                        - Ask follow-up questions that build on previous answers
                        - Use temporal language for time-based analysis
                        
                        **Follow-up Strategies:**
                        - Reference previous answers: "How did that compare to..."
                        - Ask for deeper analysis: "What factors drove that change?"
                        - Request temporal breakdowns: "Show me quarterly trends"
                        - Seek comparative insights: "How did other companies perform?"
                        
                        **Temporal Question Techniques:**
                        - Specify time ranges: "between 2019 and 2021"
                        - Ask about trends: "how did X change over time?"
                        - Request comparisons: "compared to the previous year"
                        - Seek patterns: "what quarterly patterns emerged?"
                        
                        **Conversation Management:**
                        - Export valuable conversations before clearing
                        - Use conversation summaries to track topics
                        - Clear conversations when switching focus areas
                        - Monitor conversation turn counts for context limits
                        """)
                    
                    with st.expander("Evaluation & Quality Assurance"):
                        st.markdown("""
                        **Conversation Quality Metrics:**
                        - Answer coherence across turns
                        - Temporal accuracy in reasoning
                        - Context relevance maintenance
                        - Reasoning chain validity
                        - Follow-up question understanding
                        
                        **Automated Assessment:**
                        - Graph structure analysis
                        - Information extraction efficiency
                        - Financial domain coverage
                        - Entity and relationship consistency
                        - Overall quality scoring
                        
                        **LLM-as-a-Judge Evaluation:**
                        - Triple accuracy assessment using  LLM   
                        - Answer quality evaluation
                        - Reasoning chain validation
                        - Temporal accuracy checking
                        - Conversation coherence analysis
                        """)
                    
                    # Getting Started with Conversations
                    st.subheader("Getting Started with Conversational QA")
                    
                    st.info("""
                    **Quick Start Guide:**
                    
                    **Company-Specific Conversations:**
                    1. Select a company from the dropdown
                    2. Navigate to "Query Graph (RAG)" tab
                    3. Start with broad questions, then narrow down
                    4. Use the reasoning chains to understand analysis
                    5. Export valuable conversations
                    
                    **Global Cross-Company Analysis:**
                    1. Navigate to "Global QA (Preindexed)" tab
                    2. Ask comparative questions across companies
                    3. Let the system discover relevant companies
                    4. Build on previous questions for deeper insights
                    5. Use temporal language for trend analysis
                    
                    **Best Practices:**
                    - Start broad, then narrow with follow-up questions
                    - Include specific time periods for temporal analysis
                    - Use reasoning chains to understand AI analysis
                    - Export conversations before clearing history
                    - Leverage both company-specific and global modes
                    
                    **Example Conversation Flows:**
                    - Revenue Analysis: "What was revenue?" → "How did it change?" → "What drove changes?"
                    - Competitive Analysis: "Who had highest R&D?" → "How did strategies differ?" → "What were outcomes?"
                    - Temporal Analysis: "Show trends over time" → "What caused changes in 2020?" → "How did recovery look?"
                    """)
                    
                    # Performance, Scalability, and Engineering Best Practices
                    st.subheader("⚡ Performance, Scalability & Engineering Best Practices")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.info("""
                        **Parallel Processing & Concurrency**
                        - `ThreadPoolExecutor` for LLM calls with configurable workers
                        - Batch processing: `batch_size=10`, `max_workers=4` (tunable)
                        - Dynamic concurrency adjustment based on rate limits
                        - Exponential backoff for API retry logic
                        
                        **Memory Efficiency**
                        - Per-company FAISS indices prevent memory bloat
                        - Streaming processing for large document sets
                        - Disk caching of intermediate results
                        - Lazy loading of NetworkX graphs
                        
                        **Caching Strategy**
                        - `normalized_triples.json` reuse to skip re-extraction
                        - Streamlit `@st.cache_data` for UI performance
                        - Company-level data persistence and incremental updates
                        """)
                    
                    with col2:
                        st.success("""
                        **Scalability Considerations**
                        - **Single 10-K**: Fits comfortably in memory (~1-2GB)
                        - **Corporate Scale**: DB-backed graphs for large corpora
                        - **Canonicalization Complexity**: O(R²)/O(E²) for pairwise similarity
                        - **Threshold Pruning**: Reduces merges, acceptable at 10-K scale
                        
                        **Production Readiness**
                        - Comprehensive error handling and graceful degradation
                        - Detailed progress tracking and observability
                        - Configurable parameters via environment/secrets
                        - Clean separation of concerns and modular architecture
                        
                        **Code Quality & OOP Design**
                        - Structured modules by responsibility
                        - Pydantic models for type safety
                        - Clear interfaces and extensible architecture
                        """)
                    
                    # Evaluation Strategy
                    st.subheader("🔬 Comprehensive Evaluation Strategy")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("""
                        **Triple-Level Evaluation (Implemented)**
                        - **LLM-as-Judge**: Azure OpenAI `o1` for superior reasoning
                        - **Structured Scoring**: `{is_valid, classification, confidence, reasoning}`
                        - **Sampling Strategies**: Random or per-chunk sampling
                        - **Classifications**: CORRECT, PARTIAL, INCORRECT
                        - **Persistence**: Results saved to CSV/JSON with aggregated metrics
                        
                        **Automated Graph Metrics**
                        - Graph structure analysis (nodes, edges, density, connectivity)
                        - Information extraction efficiency (triples per chunk, coverage)
                        - Financial domain coverage (concept detection, numerical/temporal data)
                        - Entity & relationship consistency analysis
                        """)
                    
                    with col2:
                        st.markdown("""
                        **QA-Level Evaluation (Framework)**
                        - `evaluate_qa_for_company()` collects answers + context
                        - **Faithfulness Scoring**: LLM-judge rubric for grounding
                        - **Exact Match/F1**: Where applicable for factual queries
                        - **A/B Testing**: Graph-only vs Vector-only vs Hybrid comparison
                        
                        **Performance Metrics**
                        - Response latency and cost tracking
                        - Context relevance and coverage analysis
                        - Answer consistency across multiple runs
                        - Conversation coherence in multi-turn scenarios
                        """)
                    
                    # Comparison to Related Work
                    st.subheader("📚 Comparison to State-of-the-Art Research")
                    
                    with st.expander("🔬 Extract-Define-Canonicalize (EDC) Framework", expanded=False):
                        st.markdown("""
                        **Alignment with EDC Pattern ([arXiv:2404.03868](https://arxiv.org/pdf/2404.03868))**
                        
                        Our system follows the proven EDC approach:
                        - **Extract**: Open triple extraction from financial documents
                        - **Define**: LLM-generated relation definitions for semantic understanding
                        - **Canonicalize**: Embedding-based grouping for schema consolidation
                        
                        **Improvements Over Baseline EDC:**
                        - **Hybrid RAG Layer**: Combines FAISS vector recall with graph neighborhoods for superior QA grounding
                        - **Table-Aware Processing**: Specialized chunking and provenance tracking for financial tabular data
                        - **Production Integration**: GraphML + Neo4j export, comprehensive evaluation, UI/UX for practical deployment
                        - **Multi-Source Deduplication**: Company-level consolidation across multiple document sources
                        """)
                    
                    with st.expander("🔗 Graph-Augmented RAG Literature", expanded=False):
                        st.markdown("""
                        **Consistency with Hybrid Retrieval Research ([arXiv:2407.10909](https://arxiv.org/pdf/2407.10909))**
                        
                        Our approach aligns with findings that combining graph structure with text embeddings:
                        - **Increases Grounding**: Structural relationships provide factual anchoring
                        - **Reduces Hallucinations**: Graph constraints limit generation to supported facts
                        - **Improves Complex Query Handling**: Multi-hop reasoning through graph traversal
                        
                        **Implementation Advantages:**
                        - **3-Hop Graph Neighborhoods**: Structural context for entity relationships
                        - **FAISS Top-K Integration**: Semantic similarity for content recall
                        - **Unified Context Merging**: Single, grounded context fed to LLM
                        - **Agentic Orchestration**: Intelligent strategy selection based on query characteristics
                        """)
                    
                    # Technical Specifications
                    st.subheader("⚙️ Technical Specifications & Parameters")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("""
                        **Chunking Parameters**
                        - `chunk_size`: 1536 tokens
                        - `chunk_overlap`: ~20% (307 tokens)
                        - Table protection threshold: 80%
                        
                        **Processing Concurrency**
                        - `batch_size`: 10 chunks
                        - `max_workers`: 4 threads
                        - Retry attempts: 3 with exponential backoff
                        """)
                    
                    with col2:
                        st.markdown("""
                        **Canonicalization Thresholds**
                        - Relation similarity: 0.90 cosine
                        - Entity similarity: 0.90 cosine (0.94 in UI)
                        - Embedding model: text-embedding-3-large (3072D)
                        
                        **Graph Retrieval**
                        - Traversal depth: 3 hops
                        - Max context triples: 500-750
                        - Entity linking: LLM + fuzzy + substring
                        """)
                    
                    with col3:
                        st.markdown("""
                        **FAISS Configuration**
                        - Index type: `IndexFlatIP` (cosine via dot product)
                        - Vector normalization: L2 normalized
                        - Top-k per index: 10-15 results
                        
                        **File Organization**
                        - Per-company: `companies/<COMPANY>/`
                        - Persistence: JSON, GraphML, HTML, FAISS
                        - Global indices: Cross-company search
                        """)
                    
                    # Worked Example
                    st.subheader("💡 Worked Example: Apple 10-K Processing")
                    
                    with st.expander("📊 Complete Pipeline Walkthrough", expanded=False):
                        st.markdown("""
                        **Document Processing:**
                        - **Input**: `AAPL_10k_2021.pdf` (~70 pages, 270k characters)
                        - **Chunking**: ~100 chunks with table preservation
                        - **Extraction**: 3,000+ raw triples from financial narratives and tables
                        
                        **Canonicalization Results:**
                        - **Relations**: "generated revenue" → "generated_revenue", "reported sales" → "reported_sales"
                        - **Entities**: "apple" → "apple inc", "u.s." → "united states"
                        - **Deduplication**: 2,100 canonical triples after normalization
                        
                        **Knowledge Graph:**
                        - **Nodes**: 850 canonical entities (companies, locations, products, metrics)
                        - **Edges**: 2,100 relationships with 45 unique predicate types
                        - **Formats**: NetworkX → GraphML → Neo4j → PyVis HTML
                        
                        **QA Example:**
                        - **Question**: "What caused Apple's net sales to decrease in 2023?"
                        - **Graph Context**: 3-hop neighborhood around "net sales", "2023", "apple inc"
                        - **Vector Context**: Chunks about currency weakness, product mix changes
                        - **Answer**: Grounded response citing foreign exchange impacts and market conditions
                        """)
                    
                    # Future Enhancements
                    st.subheader("🚀 Future Enhancements & Roadmap")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("""
                        **Technical Improvements**
                        - Direct Neo4j Cypher queries in RAG pipeline
                        - Real-time graph updates and incremental processing
                        - Advanced graph algorithms (PageRank, centrality, community detection)
                        - Multi-modal processing (charts, images from PDFs)
                        
                        **Scalability Enhancements**
                        - Distributed processing for large document corpora
                        - Cloud-native deployment with auto-scaling
                        - Stream processing for real-time document ingestion
                        - Federated search across multiple knowledge graphs
                        """)
                    
                    with col2:
                        st.markdown("""
                        **Advanced Analytics**
                        - Temporal knowledge graph evolution tracking
                        - Cross-company relationship discovery
                        - Anomaly detection in financial patterns
                        - Predictive modeling based on graph structure
                        
                        **User Experience**
                        - Natural language query interface improvements
                        - Interactive graph exploration tools
                        - Collaborative annotation and validation
                        - Custom dashboard creation for financial analysts
                        """)
                    
                    # Temporal Analysis Trade-offs
                    st.subheader("⏰ Temporal Analysis Considerations")
                    
                    with st.expander("🔄 Current Triple Deduplication Trade-offs"):
                        st.markdown("""
                        **Current System Behavior:**
                        
                        The system performs triple-level deduplication across multiple years of filings for the same company. 
                        This design choice has important implications for temporal analysis:
                        
                        **What Gets Merged (Potential Loss):**
                        ```python
                        # These identical triples get merged into one:
                        ("AMD", "headquartered_in", "Santa Clara, CA")  # from 2020 filing
                        ("AMD", "headquartered_in", "Santa Clara, CA")  # from 2021 filing
                        ("AMD", "headquartered_in", "Santa Clara, CA")  # from 2022 filing
                        # Result: Single triple, temporal validation lost
                        ```
                        
                        **What Stays Separate (Preserved):**
                        ```python
                        # Different values remain separate:
                        ("AMD", "reported_revenue", "$24.7 billion")  # 2020
                        ("AMD", "reported_revenue", "$23.6 billion")  # 2021  
                        ("AMD", "reported_revenue", "$23.6 billion")  # 2022
                        ```
                        
                        **Trade-off Analysis:**
                        
                        ✅ **Pros (Current Approach):**
                        - Cleaner, less redundant knowledge graph
                        - Reduced storage and computational overhead
                        - Simplified querying for static company facts
                        - Faster graph traversal and reasoning
                        
                        ⚠️ **Cons (Limitations):**
                        - Lost temporal validation (can't confirm facts across multiple years)
                        - Reduced trend analysis granularity for static information
                        - Missing provenance for when facts were first reported vs. reconfirmed
                        - Limited ability to track information consistency over time
                        
                        **Why This Decision Was Made:**
                        
                        This trade-off was chosen due to:
                        - **System complexity**: Implementing full temporal reasoning significantly increases complexity
                        - **Performance considerations**: Temporal-aware storage and querying requires more resources
                        - **Use case prioritization**: Focus on current financial analysis rather than historical trend analysis
                        - **Development timeline**: Balancing feature completeness with implementation speed
                        
                        **Future Temporal Enhancement Options:**
                        
                        **Option 1: Temporal-Aware Predicates**
                        ```python
                        ("AMD", "headquartered_in_2020", "Santa Clara, CA")
                        ("AMD", "headquartered_in_2021", "Santa Clara, CA") 
                        ("AMD", "headquartered_in_2022", "Santa Clara, CA")
                        ```
                        
                        **Option 2: Rich Triple Metadata**
                        ```python
                        {
                          "subject": "AMD",
                          "predicate": "headquartered_in", 
                          "object": "Santa Clara, CA",
                          "temporal_context": {
                            "years": [2020, 2021, 2022],
                            "first_reported": 2020,
                            "last_confirmed": 2022,
                            "sources": ["AMD_10k_2020.pdf", "AMD_10k_2021.pdf", "AMD_10k_2022.pdf"]
                          }
                        }
                        ```
                        
                        **Option 3: Temporal Graph Layers**
                        - Separate subgraphs for each year with cross-temporal links
                        - Enable queries like "Show me facts that changed between 2020-2022"
                        - Support temporal reasoning: "When did AMD first report this partnership?"
                        
                        **Implementation Priority:**
                        
                        For production systems requiring sophisticated temporal analysis, implementing Option 2 
                        (Rich Triple Metadata) would provide the best balance of functionality and performance, 
                        enabling both current-state queries and historical trend analysis.
                        """)
                    

            else:
                st.error(f"Failed to load data for {selected_company}. Try processing the document again or check file paths.")
    else:
        st.info("No processed documents available. Please upload a PDF or pick one from the data folder to begin.")

if __name__ == "__main__":
    main() 
from typing import Optional
from py2neo import Graph, Node, Relationship
import networkx as nx


def export_networkx_to_neo4j(G: nx.Graph, bolt_uri: str, user: str, password: str, database: Optional[str] = None) -> None:
    """
    Export a NetworkX graph to Neo4j using py2neo with batch processing for performance.
    Creates nodes with label Entity and relationships with type EDGE.
    """
    graph = Graph(bolt_uri, auth=(user, password), name=database) if database else Graph(bolt_uri, auth=(user, password))

    # Create constraints to avoid duplicate nodes by name
    try:
        graph.run("CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
    except Exception:
        pass

    print(f"   Processing {G.number_of_nodes()} nodes in batches...")
    
    # BATCH PROCESS NODES (much faster)
    batch_size = 1000
    nodes_list = list(G.nodes())
    
    for i in range(0, len(nodes_list), batch_size):
        batch = nodes_list[i:i + batch_size]
        node_params = [{"name": str(node)} for node in batch]
        
        # Use UNWIND for batch node creation
        query = """
        UNWIND $nodes AS node
        MERGE (e:Entity {name: node.name})
        """
        graph.run(query, nodes=node_params)
        print(f"   Nodes: {min(i + batch_size, len(nodes_list))}/{len(nodes_list)}")

    print(f"   Processing {G.number_of_edges()} relationships in batches...")
    
    # BATCH PROCESS RELATIONSHIPS (much faster)
    edges_list = list(G.edges(data=True))
    
    for i in range(0, len(edges_list), batch_size):
        batch = edges_list[i:i + batch_size]
        edge_params = []
        
        for u, v, data in batch:
            label = data.get("edge", data.get("relation", "RELATED_TO")).upper()
            edge_params.append({
                "from_name": str(u),
                "to_name": str(v),
                "rel_type": label
            })
        
        # Group edges by relationship type for proper batch processing
        edges_by_type = {}
        for edge_param in edge_params:
            rel_type = edge_param['rel_type']
            if rel_type not in edges_by_type:
                edges_by_type[rel_type] = []
            edges_by_type[rel_type].append(edge_param)
        
        # Process each relationship type separately with ACTUAL TYPES
        for rel_type, typed_edges in edges_by_type.items():
            # Clean relationship type for Neo4j (no spaces, special chars)
            clean_rel_type = rel_type.replace(' ', '_').replace('-', '_').upper()
            
            # Use dynamic relationship type in query - NO FALLBACK BULLSHIT
            query = f"""
            UNWIND $edges AS edge
            MATCH (from:Entity {{name: edge.from_name}})
            MATCH (to:Entity {{name: edge.to_name}})
            MERGE (from)-[r:`{clean_rel_type}`]->(to)
            """
            
            # Execute with actual relationship type - PERIOD.
            graph.run(query, edges=typed_edges)
        
        print(f"   Edges: {min(i + batch_size, len(edges_list))}/{len(edges_list)}")
    
    print(f"   ✅ Export completed!")


def clear_company_relationships(bolt_uri: str, user: str, password: str, company_name: str, database: Optional[str] = None) -> None:
    """
    Optional utility to clear relationships that touch a given company node by name.
    """
    graph = Graph(bolt_uri, auth=(user, password), name=database) if database else Graph(bolt_uri, auth=(user, password))
    # Delete relationships where either end is the company node
    graph.run("MATCH (c:Entity {name: $name})-[r]-() DELETE r", name=company_name)


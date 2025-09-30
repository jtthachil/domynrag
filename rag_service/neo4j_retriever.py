from typing import List, Tuple
from py2neo import Graph
from models.llm import generate_response
from utils.prompts import entity_prompt


def get_graph(bolt_uri: str, user: str, password: str, database: str | None = None) -> Graph:
    if database:
        return Graph(bolt_uri, auth=(user, password), name=database)
    return Graph(bolt_uri, auth=(user, password))


def link_entities_to_neo4j(
    question: str,
    graph: Graph,
    llm_based_extraction: bool = True,
    allowed_types: List[str] | None = None,
) -> List[str]:
    """
    Extract candidate entities from question and link to Neo4j nodes by name (case-insensitive exact or substring match).
    """
    potential_entities: List[str] = []

    if llm_based_extraction:
        try:
            prompt = entity_prompt.format(question=question)
            entity_string = generate_response(prompt, str)
            potential_entities = [e.strip().lower() for e in entity_string.split(',') if e.strip()]
        except Exception:
            potential_entities = []

    if not potential_entities:
        potential_entities = [tok for tok in question.lower().split() if tok]

    found: List[str] = []
    for ent in potential_entities:
        # exact match
        if allowed_types:
            rec = graph.run(
                """
                MATCH (e:Entity) 
                WHERE toLower(e.name) = $n AND ANY(t IN labels(e) WHERE t IN $types)
                RETURN e.name AS name LIMIT 1
                """,
                n=ent,
                types=allowed_types,
            ).data()
        else:
            rec = graph.run(
                "MATCH (e:Entity) WHERE toLower(e.name) = $n RETURN e.name AS name LIMIT 1",
                n=ent,
            ).data()
        if rec:
            name = rec[0]["name"]
            if name not in found:
                found.append(name)
            continue
        # substring match
        if allowed_types:
            rec = graph.run(
                """
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS $n AND ANY(t IN labels(e) WHERE t IN $types)
                RETURN e.name AS name LIMIT 1
                """,
                n=ent,
                types=allowed_types,
            ).data()
        else:
            rec = graph.run(
                "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS $n RETURN e.name AS name LIMIT 1",
                n=ent,
            ).data()
        if rec:
            name = rec[0]["name"]
            if name not in found:
                found.append(name)

    return found


def retrieve_graph_context_neo4j(
    graph: Graph,
    start_nodes: List[str],
    depth: int = 2,
    max_triples: int = 750,
    prefer_rels: List[str] | None = None,
) -> str:
    if not start_nodes:
        return ""

    context: set[str] = set()
    frontier: set[str] = set(start_nodes)
    visited: set[str] = set()

    for _ in range(max(1, depth)):
        if not frontier:
            break
        next_frontier: set[str] = set()
        for name in list(frontier):
            if name in visited:
                continue
            visited.add(name)

            # outgoing
            if prefer_rels:
                q_out = (
                    "MATCH (s:Entity {name: $n})-[r]->(o:Entity) "
                    "WITH s, r, o, CASE WHEN type(r) IN $prefs THEN 1 ELSE 0 END AS score "
                    "RETURN s.name AS s, type(r) AS rel, o.name AS o, score ORDER BY score DESC LIMIT 500"
                )
            else:
                q_out = (
                    "MATCH (s:Entity {name: $n})-[r]->(o:Entity) "
                    "RETURN s.name AS s, type(r) AS rel, o.name AS o, 0 AS score LIMIT 500"
                )
            params = {"n": name}
            if prefer_rels:
                params["prefs"] = prefer_rels
            for rec in graph.run(q_out, **params).data():
                triple = f"({rec['s']}) -> [{rec['rel']}] -> ({rec['o']})"
                if triple not in context:
                    context.add(triple)
                if rec["o"] not in visited:
                    next_frontier.add(rec["o"])
                if len(context) >= max_triples:
                    return "\n".join(sorted(context))

            # incoming
            if prefer_rels:
                q_in = (
                    "MATCH (p:Entity)-[r]->(s:Entity {name: $n}) "
                    "WITH p, r, s, CASE WHEN type(r) IN $prefs THEN 1 ELSE 0 END AS score "
                    "RETURN p.name AS s, type(r) AS rel, s.name AS o, score ORDER BY score DESC LIMIT 500"
                )
            else:
                q_in = (
                    "MATCH (p:Entity)-[r]->(s:Entity {name: $n}) "
                    "RETURN p.name AS s, type(r) AS rel, s.name AS o, 0 AS score LIMIT 500"
                )
            params = {"n": name}
            if prefer_rels:
                params["prefs"] = prefer_rels
            for rec in graph.run(q_in, **params).data():
                triple = f"({rec['s']}) -> [{rec['rel']}] -> ({rec['o']})"
                if triple not in context:
                    context.add(triple)
                if rec["s"] not in visited:
                    next_frontier.add(rec["s"])
                if len(context) >= max_triples:
                    return "\n".join(sorted(context))

        frontier = next_frontier

    if not context:
        return f"Entities found in graph: {', '.join(start_nodes)}"
    return "\n".join(sorted(context))


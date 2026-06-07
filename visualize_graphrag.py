"""
Visualize HippoRAG knowledge graph as interactive HTML.

Generates:
1. Full graph HTML (interactive, with physics layout)
2. Summary statistics
3. Subgraph views by community
"""
import os
import sys
import io
import json
import multiprocessing

multiprocessing.freeze_support()
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import igraph as ig
import numpy as np
from pyvis.network import Network
from collections import Counter

GRAPH_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag\hipporag_data\deepseek-chat_facebook_contriever"
OUTPUT_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag\visualization"

def load_graph():
    graph_path = os.path.join(GRAPH_DIR, "graph.pickle")
    print(f"Loading graph from {graph_path}...")
    g = ig.Graph.Read_Pickle(graph_path)
    return g

def get_graph_stats(g):
    num_nodes = g.vcount()
    num_edges = g.ecount()

    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    chunk_nodes = [v for v in g.vs if v["name"].startswith("chunk-")]

    stats = {
        "total_nodes": num_nodes,
        "entity_nodes": len(entity_nodes),
        "chunk_nodes": len(chunk_nodes),
        "total_edges": num_edges,
    }

    print(f"\n{'='*50}")
    print(f"Graph Statistics")
    print(f"{'='*50}")
    print(f"  Total nodes:  {stats['total_nodes']}")
    print(f"  Entity nodes: {stats['entity_nodes']}")
    print(f"  Chunk nodes:  {stats['chunk_nodes']}")
    print(f"  Total edges:  {stats['total_edges']}")
    print(f"  Avg degree:   {num_edges*2/num_nodes:.1f}" if num_nodes > 0 else "")

    # Top entities by degree
    degrees = g.degree(entity_nodes)
    entity_degrees = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:30]
    print(f"\n  Top 30 entities by degree:")
    for v, d in entity_degrees:
        name = v["content"][:60] if v["content"] else v["name"]
        print(f"    [{d:3d}] {name}")

    return stats, entity_degrees

def visualize_full_graph(g, max_nodes=500):
    """Create interactive HTML visualization of the full graph (sampled if too large)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    net = Network(
        height="900px", width="100%", bgcolor="#1a1a2e",
        font_color="white", directed=False,
        select_menu=True, filter_menu=True,
    )
    net.barnes_hut(
        gravity=-5000, central_gravity=0.3,
        spring_length=100, spring_strength=0.001,
        damping=0.09, overlap=0,
    )

    # Sample nodes if graph is too large
    if g.vcount() > max_nodes:
        print(f"\nGraph has {g.vcount()} nodes, sampling top {max_nodes} by degree...")
        degrees = np.array(g.degree())
        top_idx = np.argsort(degrees)[-max_nodes:]
        subgraph = g.subgraph(top_idx.tolist())
    else:
        subgraph = g

    print(f"Visualizing {subgraph.vcount()} nodes, {subgraph.ecount()} edges...")

    # Add nodes
    for v in subgraph.vs:
        name = v["name"]
        content = v["content"][:80] if v["content"] else name
        degree = subgraph.degree(v)

        if name.startswith("entity-"):
            color = "#00d4ff"
            group = "entity"
            size = min(8 + degree * 2, 40)
            label = content[:40]
        else:
            color = "#ff6b6b"
            group = "chunk"
            size = min(5 + degree, 25)
            label = content[:35] + "..."

        net.add_node(
            name, label=label, title=content,
            color=color, size=size, group=group,
        )

    # Add edges
    for edge in subgraph.es:
        source = subgraph.vs[edge.source]["name"]
        target = subgraph.vs[edge.target]["name"]
        weight = edge["weight"] if "weight" in edge.attributes() else 1.0
        width = min(weight * 0.5, 3)
        net.add_edge(source, target, width=width, color="#ffffff30", value=weight)

    html_path = os.path.join(OUTPUT_DIR, "graphrag_full.html")
    net.save_graph(html_path)
    print(f"\nFull graph saved: {html_path}")
    return html_path

def visualize_top_entities(g, top_n=100):
    """Create a focused view of top entities and their connections."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    degrees = g.degree(entity_nodes)
    top_entities = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:top_n]

    net = Network(
        height="900px", width="100%", bgcolor="#0d1117",
        font_color="white", directed=False,
        select_menu=True, filter_menu=True,
    )
    net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=150, spring_strength=0.001)

    added_nodes = set()

    for v, d in top_entities:
        name = v["name"]
        content = v["content"][:60] if v["content"] else name
        net.add_node(name, label=content, title=content,
                     color="#58a6ff", size=min(10 + d * 2, 50), group="entity")
        added_nodes.add(name)

        # Add connected nodes (1-hop)
        neighbors = g.neighbors(v)
        for nb_idx in neighbors:
            nb = g.vs[nb_idx]
            nb_name = nb["name"]
            if nb_name not in added_nodes:
                nb_content = nb["content"][:60] if nb["content"] else nb_name
                nb_degree = g.degree(nb)
                if nb_name.startswith("chunk-"):
                    color, group, size = "#f97583", "chunk", min(5 + nb_degree, 20)
                    label = nb_content[:30] + "..."
                else:
                    color, group, size = "#58a6ff", "entity", min(8 + nb_degree * 2, 40)
                    label = nb_content[:40]
                net.add_node(nb_name, label=label, title=nb_content,
                             color=color, size=size, group=group)
                added_nodes.add(nb_name)

            # Add edge
            weight = g.es[g.get_eid(v.index, nb_idx, error=False)]["weight"] if g.get_eid(v.index, nb_idx, error=False) is not None else 1.0
            net.add_edge(name, nb_name, width=min(weight * 0.3, 2), color="#ffffff20")

    html_path = os.path.join(OUTPUT_DIR, "graphrag_top_entities.html")
    net.save_graph(html_path)
    print(f"Top entities graph saved: {html_path}")
    return html_path

def visualize_entity_graph(g, top_n=200):
    """Entity-only graph (no chunk nodes), showing relationships between concepts."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    degrees = g.degree(entity_nodes)
    top_entities = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:top_n]

    top_indices = set(v.index for v, _ in top_entities)

    net = Network(
        height="900px", width="100%", bgcolor="#0f0f23",
        font_color="white", directed=False,
        select_menu=True, filter_menu=True,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.1, spring_length=120, spring_strength=0.002)

    for v, d in top_entities:
        name = v["name"]
        content = v["content"][:50] if v["content"] else name

        # Color by degree
        if d > 30:
            color = "#ff4444"
        elif d > 15:
            color = "#ffaa00"
        elif d > 8:
            color = "#44ff44"
        else:
            color = "#4488ff"

        net.add_node(name, label=content, title=f"{content}\ndegree: {d}",
                     color=color, size=min(6 + d * 1.5, 45), group="entity")

    # Add only entity-entity edges
    edge_count = 0
    for v, _ in top_entities:
        for nb_idx in g.neighbors(v):
            if nb_idx in top_indices and nb_idx > v.index:
                nb = g.vs[nb_idx]
                eid = g.get_eid(v.index, nb_idx, error=False)
                if eid is not None:
                    weight = g.es[eid]["weight"] if "weight" in g.es.attributes() else 1.0
                    net.add_edge(v["name"], nb["name"],
                                 width=min(weight * 0.5, 4), color="#ffffff30", value=weight)
                    edge_count += 1

    html_path = os.path.join(OUTPUT_DIR, "graphrag_entities_only.html")
    net.save_graph(html_path)
    print(f"Entity-only graph saved: {html_path} ({edge_count} edges)")
    return html_path

def save_stats_json(stats, entity_degrees):
    stats["top_entities"] = [
        {"name": v["content"][:80], "degree": int(d)}
        for v, d in entity_degrees
    ]
    stats_path = os.path.join(OUTPUT_DIR, "graph_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Stats saved: {stats_path}")

def main():
    g = load_graph()
    stats, entity_degrees = get_graph_stats(g)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\nGenerating visualizations...")
    visualize_full_graph(g, max_nodes=500)
    visualize_top_entities(g, top_n=100)
    visualize_entity_graph(g, top_n=200)
    save_stats_json(stats, entity_degrees)

    print(f"\n{'='*50}")
    print(f"All visualizations saved to: {OUTPUT_DIR}")
    print(f"Open the .html files in a browser to explore interactively.")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()

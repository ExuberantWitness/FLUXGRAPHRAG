"""
Self-contained GraphRAG visualization (no CDN dependencies).
Generates:
1. Static PNG images via matplotlib
2. Self-contained HTML with embedded vis-network JS
"""
import os, sys, io, json, multiprocessing, textwrap
multiprocessing.freeze_support()
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import igraph as ig
import numpy as np
from collections import Counter

GRAPH_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag\hipporag_data\deepseek-chat_facebook_contriever"
OUTPUT_DIR = r"E:\DATA\vscode\hipporag\outputs\graphrag\visualization"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_graph():
    return ig.Graph.Read_Pickle(os.path.join(GRAPH_DIR, "graph.pickle"))


def vis_matplotlib(g):
    """Static matplotlib visualization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    degrees = g.degree(entity_nodes)
    top = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:80]

    top_idx = [v.index for v, _ in top]
    top_set = set(top_idx)
    sub = g.subgraph(top_idx)

    # Relabel for display
    name_map = {}
    for v, d in top:
        content = v["content"][:25] if v["content"] else v["name"][:15]
        name_map[v["name"]] = content

    fig, axes = plt.subplots(1, 2, figsize=(30, 14))

    # --- Plot 1: Force-directed layout ---
    ax = axes[0]
    ax.set_title("Top 80 Entities - Force Layout", fontsize=16, color='white')
    layout = sub.layout_fruchterman_reingold(niter=500)
    coords = np.array(layout.coords)

    degs = np.array(sub.degree())
    sizes = 20 + degs * 3
    colors_map = plt.cm.plasma(degs / max(degs.max(), 1))

    ax.set_facecolor('#0d1117')
    for edge in sub.es:
        s, t = edge.source, edge.target
        ax.plot([coords[s, 0], coords[t, 0]], [coords[s, 1], coords[t, 1]],
                color='#ffffff10', linewidth=0.3, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], s=sizes, c=colors_map, alpha=0.8, zorder=2, edgecolors='white', linewidths=0.3)

    for i, (v, d) in enumerate(top[:40]):
        ax.annotate(name_map[v["name"]], (coords[i, 0], coords[i, 1]),
                    fontsize=6, color='#c9d1d9', ha='center', va='bottom',
                    xytext=(0, 5), textcoords='offset points')
    ax.set_xticks([]); ax.set_yticks([])

    # --- Plot 2: Degree distribution + top entities bar chart ---
    ax2 = axes[1]
    ax2.set_facecolor('#0d1117')
    top30 = top[:30]
    names = [name_map[v["name"]] for v, _ in top30]
    degs30 = [d for _, d in top30]
    colors_bar = plt.cm.cool(np.linspace(0.2, 0.9, len(names)))

    bars = ax2.barh(range(len(names)), degs30, color=colors_bar, edgecolor='#30363d', linewidth=0.5)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names, fontsize=8, color='#c9d1d9')
    ax2.set_xlabel('Degree (connections)', fontsize=12, color='#c9d1d9')
    ax2.set_title('Top 30 Entities by Connectivity', fontsize=16, color='white')
    ax2.invert_yaxis()
    ax2.tick_params(colors='#8b949e')
    for spine in ax2.spines.values():
        spine.set_color('#30363d')

    for bar, d in zip(bars, degs30):
        ax2.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2,
                 str(d), va='center', fontsize=7, color='#8b949e')

    fig.patch.set_facecolor('#0d1117')
    plt.tight_layout()
    png_path = os.path.join(OUTPUT_DIR, "graphrag_overview.png")
    fig.savefig(png_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"PNG saved: {png_path}")


def vis_entity_clusters(g):
    """Entity co-occurrence heatmap for top entities."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    degrees = g.degree(entity_nodes)
    top50 = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:50]
    top50_idx = {v.index: i for i, (v, _) in enumerate(top50)}
    names = [v["content"][:20] if v["content"] else v["name"][:12] for v, _ in top50]

    # Build adjacency matrix
    adj = np.zeros((50, 50))
    for v, _ in top50:
        i = top50_idx[v.index]
        for nb_idx in g.neighbors(v):
            if nb_idx in top50_idx:
                j = top50_idx[nb_idx]
                eid = g.get_eid(v.index, nb_idx, error=False)
                w = g.es[eid]["weight"] if eid is not None and "weight" in g.es.attributes() else 1.0
                adj[i, j] += w

    fig, ax = plt.subplots(figsize=(16, 14))
    ax.set_facecolor('#0d1117')
    im = ax.imshow(adj, cmap='YlOrRd', aspect='auto', interpolation='nearest')
    ax.set_xticks(range(50)); ax.set_yticks(range(50))
    ax.set_xticklabels(names, rotation=90, fontsize=6, color='#c9d1d9', ha='center')
    ax.set_yticklabels(names, fontsize=6, color='#c9d1d9')
    ax.set_title('Entity Co-occurrence Heatmap (Top 50)', fontsize=14, color='white')
    fig.colorbar(im, ax=ax, shrink=0.6, label='Edge Weight')
    fig.patch.set_facecolor('#0d1117')
    plt.tight_layout()
    png_path = os.path.join(OUTPUT_DIR, "graphrag_heatmap.png")
    fig.savefig(png_path, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"Heatmap saved: {png_path}")


def vis_selfcontained_html(g, top_n=200):
    """Self-contained HTML with embedded vis-network (downloaded JS)."""
    import requests

    # Download vis-network JS
    vis_js_url = "https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.2/dist/vis-network.min.js"
    vis_css_url = "https://cdnjs.cloudflare.com/ajax/libs/vis-network/9.1.2/dist/dist/vis-network.min.css"

    print("Downloading vis-network JS/CSS for self-contained HTML...")
    try:
        vis_js = requests.get(vis_js_url, timeout=30).text
        vis_css = requests.get(vis_css_url, timeout=30).text
    except Exception as e:
        print(f"Cannot download vis-network: {e}")
        print("Trying with proxy...")
        proxies = {"http": "http://127.0.0.1:6789", "https": "http://127.0.0.1:6789"}
        vis_js = requests.get(vis_js_url, timeout=30, proxies=proxies).text
        vis_css = requests.get(vis_css_url, timeout=30, proxies=proxies).text

    # Build graph data
    entity_nodes = [v for v in g.vs if v["name"].startswith("entity-")]
    degrees = g.degree(entity_nodes)
    top_entities = sorted(zip(entity_nodes, degrees), key=lambda x: -x[1])[:top_n]
    top_indices = set(v.index for v, _ in top_entities)

    nodes_json = []
    for v, d in top_entities:
        content = (v["content"] or v["name"])[:60]
        if d > 30: color = "#ff4444"
        elif d > 15: color = "#ffaa00"
        elif d > 8: color = "#44ff44"
        else: color = "#4488ff"
        nodes_json.append({
            "id": v["name"], "label": content[:30],
            "title": f"{content}\ndegree: {d}",
            "color": color, "size": min(6 + d * 1.5, 45),
            "font": {"color": "#c9d1d9", "size": 10}
        })

    edges_json = []
    for v, _ in top_entities:
        for nb_idx in g.neighbors(v):
            if nb_idx in top_indices:
                nb = g.vs[nb_idx]
                if nb.index > v.index:
                    eid = g.get_eid(v.index, nb_idx, error=False)
                    w = g.es[eid]["weight"] if eid is not None and "weight" in g.es.attributes() else 1.0
                    edges_json.append({
                        "from": v["name"], "to": nb["name"],
                        "width": min(w * 0.3, 3), "color": "#ffffff18"
                    })

    nodes_str = json.dumps(nodes_json, ensure_ascii=False)
    edges_str = json.dumps(edges_json, ensure_ascii=False)

    html = textwrap.dedent(f"""\
    <!DOCTYPE html>
    <html><head><meta charset="utf-8">
    <title>GraphRAG - Entity Knowledge Graph</title>
    <style>{vis_css}
    body {{ margin:0; padding:0; background:#0f0f23; }}
    #mynetwork {{ width:100vw; height:100vh; }}
    #info {{ position:fixed; top:10px; left:10px; background:#161b22ee; color:#c9d1d9;
             padding:12px 16px; border-radius:8px; font:13px monospace; z-index:999;
             border:1px solid #30363d; }}
    #search {{ position:fixed; top:10px; right:10px; z-index:999; }}
    #search input {{ background:#0d1117; color:#c9d1d9; border:1px solid #30363d;
                     padding:8px 12px; border-radius:6px; font:13px monospace; width:200px; }}
    </style></head><body>
    <div id="info">Nodes: {len(nodes_json)} | Edges: {len(edges_json)}</div>
    <div id="search"><input type="text" placeholder="Search entity..." id="searchInput"></div>
    <div id="mynetwork"></div>
    <script>{vis_js}</script>
    <script>
    var nodes = new vis.DataSet({nodes_str});
    var edges = new vis.DataSet({edges_str});
    var container = document.getElementById('mynetwork');
    var data = {{nodes: nodes, edges: edges}};
    var options = {{
      physics: {{barnesHut: {{gravitationalConstant: -8000, centralGravity: 0.1,
                              springLength: 120, springConstant: 0.002, damping: 0.09}}}},
      interaction: {{hover: true, tooltipDelay: 100, navigationButtons: true, keyboard: true}}
    }};
    var network = new vis.Network(container, data, options);
    document.getElementById('searchInput').addEventListener('keyup', function(e) {{
      var q = e.target.value.toLowerCase();
      nodes.forEach(function(n) {{
        var match = !q || n.label.toLowerCase().indexOf(q) >= 0;
        nodes.update({{id: n.id, hidden: !match}});
      }});
    }});
    </script></body></html>""")

    html_path = os.path.join(OUTPUT_DIR, "graphrag_entities_selfcontained.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Self-contained HTML saved: {html_path} ({len(html)/1024:.0f} KB)")


def main():
    g = load_graph()
    print(f"Graph: {g.vcount()} nodes, {g.ecount()} edges\n")

    print("[1/3] Generating matplotlib visualizations...")
    vis_matplotlib(g)

    print("\n[2/3] Generating entity co-occurrence heatmap...")
    vis_entity_clusters(g)

    print("\n[3/3] Generating self-contained HTML...")
    vis_selfcontained_html(g, top_n=200)

    print(f"\nDone! Files in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

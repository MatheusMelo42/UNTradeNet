"""Replace Louvain by Leiden in the UNTradeNet pipeline.
Run from the UNTradeNet folder:  python switch_to_leiden.py          (shows what would change)
                                 python switch_to_leiden.py --apply  (backs up, then changes)
Touches .py, .yaml, .sh and requirements.txt in src/, scripts/, tests/, config/, thesis/rerun.sh. Text reports stay as they are."""
import re, shutil, sys
from datetime import datetime
from pathlib import Path

ROOT = Path.cwd(); APPLY = "--apply" in sys.argv
assert (ROOT / "src/eda/community_stability.py").exists(), "run this inside the UNTradeNet folder"

NEW_FUNC = '''def _to_igraph(G: nx.Graph) -> tuple[ig.Graph, list[Any]]:
    nodes = list(G.nodes())
    pos = {n: i for i, n in enumerate(nodes)}
    edges = [(pos[u], pos[v], float(d.get("weight", 1.0))) for u, v, d in G.edges(data=True) if u != v]
    edges = [e for e in edges if e[2] > 0]
    H = ig.Graph(n=len(nodes), edges=[e[:2] for e in edges], edge_attrs={"weight": [e[2] for e in edges]})
    return H, nodes


def leiden_partition(
    G: nx.Graph,
    *,
    random_state: int = 42,
    resolution: float = 1.0,
    n_runs: int = 20,
) -> tuple[dict[Any, int], float]:
    """Leiden algorithm (Traag, Waltman and van Eck 2019) for modularity with a resolution parameter.

    Each run repeats the algorithm until the partition no longer changes. Of `n_runs` runs with different
    seeds the one with the highest quality is kept. Returns (country -> community, modularity at resolution 1).
    """
    if G.number_of_nodes() == 0:
        return {}, float("nan")
    H, nodes = _to_igraph(G)
    runs = [
        leidenalg.find_partition(
            H,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            n_iterations=-1,
            seed=random_state + r,
        )
        for r in range(n_runs)
    ]
    best = max(runs, key=lambda p: p.quality())
    mod = H.modularity(best.membership, weights="weight") if H.ecount() else float("nan")
    return dict(zip(nodes, best.membership)), float(mod)


'''
FUNC = re.compile(r"def louvain_partition\(.*?(?=^def )", re.S | re.M)
IMPORT = re.compile(r"try:\n[ \t]+import community as community_louvain\nexcept ImportError:\n[ \t]+community_louvain = None\n")

def convert(path: Path, text: str) -> str:
    if path.name == "community_stability.py":
        assert FUNC.search(text) and IMPORT.search(text), "community_stability.py is not in the expected form"
        text = IMPORT.sub("import igraph as ig\nimport leidenalg\n", text, 1)
        text = FUNC.sub(lambda _: NEW_FUNC, text, 1)
    if path.name == "requirements.txt":
        text = re.sub(r"(?mi)^python-louvain.*$", "igraph>=0.11\nleidenalg>=0.10", text)
        if "leidenalg" not in text: text = text.rstrip("\n") + "\nigraph>=0.11\nleidenalg>=0.10\n"
    text = re.sub(r"import community, ", "import igraph, leidenalg, ", text)
    return text.replace("louvain", "leiden").replace("Louvain", "Leiden").replace("LOUVAIN", "LEIDEN")

files = [ROOT / "requirements.txt", ROOT / "thesis/rerun.sh"]
for d in ("src", "scripts", "tests", "config"):
    files += [p for p in (ROOT / d).rglob("*") if p.suffix in {".py", ".yaml", ".yml", ".sh"} and "__pycache__" not in p.parts]
stamp = ROOT / "thesis/review_backup" / f"before_leiden_{datetime.now():%Y%m%d_%H%M%S}"
left = []
for p in files:
    if not p.exists(): continue
    old = p.read_text(encoding="utf-8"); new = convert(p, old)
    target = p.with_name(p.name.replace("louvain", "leiden"))
    if new == old and target == p: continue
    print(("changed " if APPLY else "would change ") + str(p.relative_to(ROOT)) + (f" -> {target.name}" if target != p else ""))
    if re.search(r"community_leiden|import community\b", new): left.append(str(p.relative_to(ROOT)))
    if APPLY:
        b = stamp / p.relative_to(ROOT); b.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, b)
        target.write_text(new, encoding="utf-8")
        if target != p: p.unlink()
print("Backup:", stamp if APPLY else "(dry run, nothing written)")
if left: print("CHECK BY HAND, these still call the old package directly:", left)

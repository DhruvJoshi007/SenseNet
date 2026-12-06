"""PON tree topology: OLT_PORT -> feeder -> SPLITTER_1 (1:n_branches)
-> branch_k (distribution fiber + 1:onts_per_branch splitter) -> drop_j -> ONT_j.

NOTE: a fault on the feeder and a fault at the first splitter affect exactly
the same set of ONTs (all of them), so power telemetry cannot tell them apart.
They are treated as ONE segment called "feeder".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from config import Config


@dataclass
class Topology:
    graph: nx.DiGraph
    n_onts: int
    branch_of_ont: np.ndarray                    # branch index per ONT
    segments: dict[str, dict] = field(default_factory=dict)  # name -> {type, onts, parent}

    def get_onts_under(self, node: str) -> list[int]:
        return list(self.segments[node]["onts"])

    def get_segment_of_ont(self, ont: int) -> str:
        return f"drop_{ont}"

    def list_segments(self) -> list[dict]:
        return [{"name": n, **s} for n, s in self.segments.items()]

    def mask(self, node: str) -> np.ndarray:
        m = np.zeros(self.n_onts, bool)
        m[self.segments[node]["onts"]] = True
        return m

    def level(self, node: str) -> str:
        return self.segments[node]["type"]

    @property
    def branches(self) -> list[str]:
        return [n for n, s in self.segments.items() if s["type"] == "branch"]


def build_topology(cfg: Config) -> Topology:
    g = nx.DiGraph()
    g.add_node("OLT_PORT", type="olt")
    g.add_node("feeder", type="feeder")
    g.add_edge("OLT_PORT", "feeder")
    branch_of = np.zeros(cfg.n_onts, int)
    segs: dict[str, dict] = {"feeder": {"type": "feeder", "onts": list(range(cfg.n_onts)), "parent": None}}
    for k in range(cfg.n_branches):
        b = f"branch_{k}"
        g.add_node(b, type="branch")
        g.add_edge("feeder", b)
        onts = list(range(k * cfg.onts_per_branch, (k + 1) * cfg.onts_per_branch))
        segs[b] = {"type": "branch", "onts": onts, "parent": "feeder"}
        for j in onts:
            d = f"drop_{j}"
            g.add_node(d, type="drop")
            g.add_node(f"ONT_{j}", type="ont", branch=k)
            g.add_edge(b, d)
            g.add_edge(d, f"ONT_{j}")
            segs[d] = {"type": "drop", "onts": [j], "parent": b}
            branch_of[j] = k
    return Topology(g, cfg.n_onts, branch_of, segs)


if __name__ == "__main__":
    topo = build_topology(Config())
    print(nx.forest_str(topo.graph) if hasattr(nx, "forest_str") else "\n".join(nx.generate_network_text(topo.graph)))
    for s in topo.list_segments()[:7]:
        print(f"{s['name']:10s} {s['type']:7s} descendants={len(s['onts'])}")

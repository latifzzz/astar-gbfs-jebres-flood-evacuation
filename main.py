"""Program utama untuk menjalankan eksperimen perbandingan A* dan GBFS."""

from __future__ import annotations

import csv
import json
import math
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypedDict

import networkx as nx

from algorithm import Adjacency, Heuristic, Node, SearchResult, astar, build_adjacency, build_heuristic, gbfs

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

REPEATS = 10  # setiap pencarian diulang 10 kali, waktunya dirata-rata
FLOOD_LAT_MAX = -7.563  # ruas dengan salah satu ujung di selatan lintang ini dianggap rawan banjir
FLOOD_RATIO = 0.10
FLOOD_SEED = 42


class TestPoint(TypedDict):
    """Satu titik uji dari titik-uji.json beserta simpul graf terdekatnya (node_id)."""

    id: str
    name: str
    lat: float
    lon: float
    source: str
    node_id: Node
    snap_distance_m: float


class TestPointData(TypedDict):
    """Isi titik-uji.json, berupa daftar titik asal dan tempat evakuasi."""

    asal: list[TestPoint]
    tujuan: list[TestPoint]


@dataclass
class RouteResult:
    """Hasil A* dan GBFS untuk satu rute pada satu skenario (satu baris di hasil_eksperimen.csv)."""

    skenario: str
    rute: str
    asal: str
    tujuan: str
    reachable: bool
    astar_m: float
    gbfs_m: float
    selisih_m: float
    selisih_pct: float
    astar_expanded: int
    gbfs_expanded: int
    astar_frontier_max: int
    gbfs_frontier_max: int
    astar_ms: float
    gbfs_ms: float


@dataclass
class ScenarioSummary:
    """Rata-rata hasil semua rute pada satu skenario (satu baris di ringkasan.csv)."""

    skenario: str
    total_rute: int
    rute_tercapai: int
    rata_astar_m: float
    rata_gbfs_m: float
    rata_selisih_pct: float
    maks_selisih_pct: float
    rata_astar_expanded: float
    rata_gbfs_expanded: float
    rata_astar_ms: float
    rata_gbfs_ms: float


def load_points(path: Path) -> TestPointData:
    """Baca titik asal dan tempat evakuasi dari titik-uji.json."""
    data: TestPointData = json.loads(path.read_text(encoding="utf-8"))
    return data


def load_graph(path: Path) -> nx.MultiDiGraph[Node]:
    """Baca graf jalan dari berkas GraphML hasil OSMnx."""
    graph: nx.MultiDiGraph[Node] = nx.MultiDiGraph(nx.read_graphml(path, node_type=int))

    # GraphML menyimpan atribut sebagai teks, jadi diubah ke float dulu
    for _, attrs in graph.nodes(data=True):
        attrs["x"] = float(attrs["x"])
        attrs["y"] = float(attrs["y"])
    for _, _, attrs in graph.edges(data=True):
        attrs["length"] = float(attrs["length"])
    return graph


def simulate_flood(graph: nx.MultiDiGraph[Node]) -> tuple[nx.MultiDiGraph[Node], list[tuple[Node, Node]]]:
    """Buat salinan graf dengan sebagian ruas di zona rawan banjir ditutup secara acak.

    Ruas ditutup pada kedua arah. Fungsi ini mengembalikan graf baru dan
    daftar pasangan ruas yang ditutup.
    """
    # kumpulkan pasangan ruas yang salah satu ujungnya ada di zona rawan.
    # (u, v) dan (v, u) dihitung satu pasangan.
    candidate_set: set[tuple[Node, Node]] = set()
    for u, v in graph.edges():
        if graph.nodes[u]["y"] <= FLOOD_LAT_MAX or graph.nodes[v]["y"] <= FLOOD_LAT_MAX:
            candidate_set.add((min(u, v), max(u, v)))

    # diurutkan dulu supaya hasil acak dengan seed yang sama selalu sama
    candidates = sorted(candidate_set)
    n_closed = round(len(candidates) * FLOOD_RATIO)
    closed = random.Random(FLOOD_SEED).sample(candidates, n_closed)

    # hapus ruas yang ditutup pada kedua arah
    flooded = graph.copy()
    for u, v in closed:
        while flooded.has_edge(u, v):
            flooded.remove_edge(u, v)
        while flooded.has_edge(v, u):
            flooded.remove_edge(v, u)
    return flooded, closed


def time_search(
    search: Callable[[Adjacency, Node, Node, Heuristic], SearchResult],
    adj: Adjacency,
    start: Node,
    goal: Node,
    h: Heuristic,
) -> tuple[SearchResult, float]:
    """Jalankan search sebanyak REPEATS kali, lalu kembalikan hasil dan rata-rata waktunya (ms)."""
    times_ms: list[float] = []
    result = SearchResult([], math.inf, 0, 0)
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        result = search(adj, start, goal, h)
        times_ms.append((time.perf_counter() - t0) * 1000)
    return result, statistics.mean(times_ms)


def check_optimal(graph: nx.MultiDiGraph[Node], start: Node, goal: Node, result: SearchResult) -> None:
    """Pastikan panjang rute A* sama dengan hasil Dijkstra dari NetworkX."""
    try:
        best = float(nx.shortest_path_length(graph, start, goal, weight="length"))
    except nx.NetworkXNoPath:
        best = math.inf

    if best == result.cost_m:
        return
    if abs(best - result.cost_m) > 1e-6:
        raise AssertionError(f"A* {result.cost_m} m != Dijkstra {best} m untuk {start} -> {goal}")


def run_scenario(name: str, graph: nx.MultiDiGraph[Node], points: TestPointData) -> list[RouteResult]:
    """Jalankan A* dan GBFS untuk setiap pasangan asal-tujuan pada satu skenario."""
    adj = build_adjacency(graph)
    rows: list[RouteResult] = []

    for goal in points["tujuan"]:
        # heuristik cukup dihitung sekali per tujuan
        h = build_heuristic(graph, goal["node_id"])

        for origin in points["asal"]:
            start = origin["node_id"]
            target = goal["node_id"]

            # cari rute dengan kedua algoritma, lalu cek A* dengan Dijkstra
            astar_result, astar_ms = time_search(astar, adj, start, target, h)
            gbfs_result, gbfs_ms = time_search(gbfs, adj, start, target, h)
            check_optimal(graph, start, target, astar_result)

            # hitung selisih panjang rute GBFS terhadap A*
            reachable = not math.isinf(astar_result.cost_m) and not math.isinf(gbfs_result.cost_m)
            gap = gbfs_result.cost_m - astar_result.cost_m
            if reachable:
                gap_pct = round(gap / astar_result.cost_m * 100, 2)
            else:
                gap_pct = math.nan

            rows.append(
                RouteResult(
                    skenario=name,
                    rute=f"{origin['id']}->{goal['id']}",
                    asal=origin["name"],
                    tujuan=goal["name"],
                    reachable=reachable,
                    astar_m=round(astar_result.cost_m, 2),
                    gbfs_m=round(gbfs_result.cost_m, 2),
                    selisih_m=round(gap, 2),
                    selisih_pct=gap_pct,
                    astar_expanded=astar_result.expanded,
                    gbfs_expanded=gbfs_result.expanded,
                    astar_frontier_max=astar_result.frontier_max,
                    gbfs_frontier_max=gbfs_result.frontier_max,
                    astar_ms=round(astar_ms, 4),
                    gbfs_ms=round(gbfs_ms, 4),
                )
            )
    return rows


def summarize(name: str, rows: list[RouteResult]) -> ScenarioSummary:
    """Hitung rata-rata hasil satu skenario dari rute yang bisa dicapai."""
    ok: list[RouteResult] = []
    for r in rows:
        if r.reachable:
            ok.append(r)

    return ScenarioSummary(
        skenario=name,
        total_rute=len(rows),
        rute_tercapai=len(ok),
        rata_astar_m=round(statistics.mean([r.astar_m for r in ok]), 2),
        rata_gbfs_m=round(statistics.mean([r.gbfs_m for r in ok]), 2),
        rata_selisih_pct=round(statistics.mean([r.selisih_pct for r in ok]), 2),
        maks_selisih_pct=round(max([r.selisih_pct for r in ok]), 2),
        rata_astar_expanded=round(statistics.mean([r.astar_expanded for r in ok]), 1),
        rata_gbfs_expanded=round(statistics.mean([r.gbfs_expanded for r in ok]), 1),
        rata_astar_ms=round(statistics.mean([r.astar_ms for r in ok]), 3),
        rata_gbfs_ms=round(statistics.mean([r.gbfs_ms for r in ok]), 3),
    )


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Simpan daftar dict ke berkas CSV. Header diambil dari key dict pertama."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    # load data titik uji, graf jalan, dan graf hasil simulasi banjir
    points = load_points(DATA / "titik-uji.json")
    normal = load_graph(DATA / "jebres-walk.graphml")
    flooded, closed = simulate_flood(normal)
    print(f"Graf: {normal.number_of_nodes()} simpul, {normal.number_of_edges()} sisi berarah")
    print(f"Simulasi banjir: {len(closed)} pasangan ruas ditutup (lintang <= {FLOOD_LAT_MAX})")

    # jalankan A* dan GBFS pada kedua skenario
    normal_rows = run_scenario("Normal", normal, points)
    flood_rows = run_scenario("Banjir_10pct", flooded, points)
    all_rows = normal_rows + flood_rows
    summaries = [summarize("Normal", normal_rows), summarize("Banjir_10pct", flood_rows)]
    print(f"Semua {len(all_rows)} kasus uji: panjang rute A* sama dengan Dijkstra\n")

    # simpan hasil ke CSV
    RESULTS.mkdir(exist_ok=True)
    write_csv(RESULTS / "hasil_eksperimen.csv", [asdict(r) for r in all_rows])
    write_csv(RESULTS / "ringkasan.csv", [asdict(s) for s in summaries])

    # tampilkan ringkasan di terminal
    print(f"{'Skenario':<14}{'A* (m)':>10}{'GBFS (m)':>10}{'Selisih':>10}{'Simpul A*':>11}{'Simpul GBFS':>13}")
    for s in summaries:
        print(
            f"{s.skenario:<14}{s.rata_astar_m:>10.2f}{s.rata_gbfs_m:>10.2f}{s.rata_selisih_pct:>9.2f}%"
            f"{s.rata_astar_expanded:>11.1f}{s.rata_gbfs_expanded:>13.1f}"
        )


if __name__ == "__main__":
    main()

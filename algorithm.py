"""Implementasi algoritma A* dan Greedy Best-First Search."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import networkx as nx

Node = int
Adjacency = dict[Node, list[tuple[Node, float]]]
Heuristic = dict[Node, float]


@dataclass
class SearchResult:
    """Hasil satu kali pencarian rute.

    cost_m bernilai math.inf jika tujuan tidak bisa dicapai.
    expanded dan frontier_max menunjukkan seberapa banyak kerja pencarian.
    """

    path: list[Node]
    cost_m: float
    expanded: int
    frontier_max: int


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Hitung jarak Haversine (meter) antara dua titik lintang/bujur."""
    earth_radius_m = 6_371_009.0  # jari-jari rata-rata bumi

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = phi2 - phi1
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    a = min(1.0, max(0.0, a))  # jaga dari galat pembulatan di luar [0, 1]
    return 2.0 * earth_radius_m * math.asin(math.sqrt(a))


def node_distance(graph: nx.MultiDiGraph[Node], u: Node, v: Node) -> float:
    """Hitung jarak Haversine (meter) antara dua simpul graf."""
    a = graph.nodes[u]
    b = graph.nodes[v]
    return haversine(a["y"], a["x"], b["y"], b["x"])


def build_adjacency(graph: nx.MultiDiGraph[Node]) -> Adjacency:
    """Ubah graf menjadi adjacency list {u: [(v, bobot), ...]}.

    Bobot sisi adalah panjang ruas jalan dalam meter.
    """
    adj: Adjacency = {}
    for u in sorted(graph.nodes):
        neighbors: list[tuple[Node, float]] = []
        for v in sorted(graph[u]):
            # kalau ada beberapa ruas paralel u -> v, ambil yang terpendek
            length = math.inf
            for edge in graph[u][v].values():
                length = min(length, float(edge["length"]))
            if math.isinf(length) or math.isnan(length) or length < 0:
                raise ValueError(f"panjang ruas ({u}, {v}) tidak valid: {length}")
            neighbors.append((v, length))
        adj[u] = neighbors
    return adj


def build_heuristic(graph: nx.MultiDiGraph[Node], goal: Node) -> Heuristic:
    """Hitung h(n), yaitu jarak Haversine dari setiap simpul ke goal."""
    h: Heuristic = {}
    for n in graph.nodes:
        h[n] = node_distance(graph, n, goal)
    return h


def reconstruct_path(parent: dict[Node, Node], goal: Node) -> list[Node]:
    """Susun rute dengan menelusuri parent mundur dari goal ke titik awal."""
    path = [goal]
    node = goal
    while node in parent:
        node = parent[node]
        path.append(node)
    path.reverse()
    return path


def astar(adj: Adjacency, start: Node, goal: Node, h: Heuristic) -> SearchResult:
    """Cari rute terpendek dengan A*, frontier diurutkan menurut f(n) = g(n) + h(n)."""
    # isi frontier: (f, urutan masuk, simpul, g). urutan masuk dipakai
    # sebagai pemecah seri: kalau f sama, simpul yang masuk lebih dulu diambil.
    insert_order = 0
    frontier: list[tuple[float, int, Node, float]] = [(h[start], insert_order, start, 0.0)]
    best_g: dict[Node, float] = {start: 0.0}  # g(n) terbaik yang diketahui untuk setiap simpul
    parent: dict[Node, Node] = {}  # simpul sebelumnya di jalur terbaik
    expanded = 0
    frontier_max = 1

    while len(frontier) > 0:
        # ambil simpul dengan f terkecil
        _, _, current, current_g = heapq.heappop(frontier)

        # lazy deletion: heapq tidak bisa mengubah f milik entri yang sudah
        # ada di dalamnya. jadi saat ditemukan jalur lebih pendek ke sebuah
        # simpul, entri baru dimasukkan dan entri lama dibiarkan. entri lama
        # dikenali dari g-nya yang tidak sama dengan best_g, lalu dilewati.
        if current_g != best_g[current]:
            continue

        # tujuan diperiksa saat diambil dari frontier, bukan saat dimasukkan
        if current == goal:
            return SearchResult(reconstruct_path(parent, goal), current_g, expanded, frontier_max)

        # periksa semua tetangga current
        expanded += 1
        for neighbor, edge_length in adj[current]:
            cost_to_neighbor = current_g + edge_length

            # simpan kalau tetangga belum pernah ditemukan, atau jalur lewat
            # current lebih pendek dari jalur yang sudah diketahui
            if cost_to_neighbor < best_g.get(neighbor, math.inf):
                best_g[neighbor] = cost_to_neighbor
                parent[neighbor] = current
                insert_order += 1
                f = cost_to_neighbor + h[neighbor]
                heapq.heappush(frontier, (f, insert_order, neighbor, cost_to_neighbor))
        frontier_max = max(frontier_max, len(frontier))

    return SearchResult([], math.inf, expanded, frontier_max)


def gbfs(adj: Adjacency, start: Node, goal: Node, h: Heuristic) -> SearchResult:
    """Cari rute dengan GBFS, frontier diurutkan menurut f(n) = h(n).

    Simpul ditandai sudah dikunjungi saat masuk frontier dan tidak pernah
    diperbarui lagi, jadi rutenya belum tentu yang terpendek.
    """
    # isi frontier: (h, urutan masuk, simpul)
    insert_order = 0
    frontier: list[tuple[float, int, Node]] = [(h[start], insert_order, start)]
    visited: set[Node] = {start}  # simpul yang sudah pernah masuk frontier
    route_length: dict[Node, float] = {start: 0.0}  # hanya untuk mencatat panjang rute
    parent: dict[Node, Node] = {}  # simpul sebelumnya di jalur
    expanded = 0
    frontier_max = 1

    while len(frontier) > 0:
        # ambil simpul dengan h terkecil, yaitu yang terlihat paling dekat ke tujuan
        _, _, current = heapq.heappop(frontier)
        if current == goal:
            return SearchResult(reconstruct_path(parent, goal), route_length[current], expanded, frontier_max)

        # tetangga yang belum pernah dilihat langsung masuk frontier.
        # tetangga yang sudah dilihat dilewati, walaupun ada jalur lebih pendek.
        expanded += 1
        for neighbor, edge_length in adj[current]:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            parent[neighbor] = current
            route_length[neighbor] = route_length[current] + edge_length
            insert_order += 1
            heapq.heappush(frontier, (h[neighbor], insert_order, neighbor))
        frontier_max = max(frontier_max, len(frontier))

    return SearchResult([], math.inf, expanded, frontier_max)

"""Membuat gambar-gambar untuk makalah."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from algorithm import Node, SearchResult, astar, build_adjacency, build_heuristic, gbfs
from main import DATA, FLOOD_LAT_MAX, RESULTS, TestPoint, load_graph, load_points, simulate_flood

FIGURES = Path(__file__).resolve().parent / "figures"
TEXT_WIDTH_IN = 15.5 / 2.54

# biru dan oranye dari palet Okabe-Ito, tetap bisa dibedakan oleh pembaca buta warna
C_ASTAR = "#0072B2"
C_GBFS = "#D55E00"
C_ROAD = "#cfcfcf"
C_INK = "#1a1a1a"
C_FLOOD = "#dbe9f6"
WHITE_BOX = {"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none"}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "STIX Two Text"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "savefig.dpi": 300,
    }
)

XY = tuple[float, float]
CsvRow = dict[str, str]

# proyeksi datar dari derajat ke meter, cukup akurat untuk wilayah selebar ~7 km
LAT0 = -7.56
LON0 = 110.85
M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON = 111_320.0 * math.cos(math.radians(LAT0))


def to_xy(lon: float, lat: float) -> XY:
    """Ubah bujur/lintang menjadi koordinat meter relatif terhadap (LON0, LAT0)."""
    x = (lon - LON0) * M_PER_DEG_LON
    y = (lat - LAT0) * M_PER_DEG_LAT
    return x, y


def node_xy(graph: nx.MultiDiGraph[Node], n: Node) -> XY:
    """Posisi simpul graf dalam koordinat meter."""
    return to_xy(graph.nodes[n]["x"], graph.nodes[n]["y"])


def segments(graph: nx.MultiDiGraph[Node], edges: list[tuple[Node, Node]]) -> list[list[XY]]:
    """Ubah daftar ruas menjadi segmen garis untuk LineCollection."""
    lines: list[list[XY]] = []
    for u, v in edges:
        lines.append([node_xy(graph, u), node_xy(graph, v)])
    return lines


def all_edges(graph: nx.MultiDiGraph[Node]) -> list[tuple[Node, Node]]:
    """Daftar semua ruas (u, v) di graf."""
    edges: list[tuple[Node, Node]] = []
    for u, v in graph.edges():
        edges.append((u, v))
    return edges


def id_num(value: float, decimals: int = 0) -> str:
    """Format angka gaya Indonesia, misalnya 2.569,02."""
    text = format(value, ",." + str(decimals) + "f")  # contoh: 2,569.02
    # tukar pemisah ribuan dan desimal
    text = text.replace(",", "_").replace(".", ",").replace("_", ".")
    return text


def tick_label(value: float, position: int | None) -> str:
    """Format label angka pada sumbu log."""
    return id_num(value)


def route_label(rute: str) -> str:
    """Ubah O1->T2 menjadi O1→T2."""
    return rute.replace("->", "→")


def load_rows() -> list[CsvRow]:
    """Baca results/hasil_eksperimen.csv."""
    with open(RESULTS / "hasil_eksperimen.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_row(rows: list[CsvRow], scenario: str, route: str) -> CsvRow:
    """Cari baris CSV untuk satu skenario dan rute."""
    for row in rows:
        if row["skenario"] == scenario and row["rute"] == route:
            return row
    raise KeyError(f"baris {scenario} {route} tidak ditemukan")


def find_point(points: list[TestPoint], point_id: str) -> TestPoint:
    """Cari titik uji berdasarkan id-nya."""
    for p in points:
        if p["id"] == point_id:
            return p
    raise KeyError(f"titik {point_id} tidak ditemukan")


def jebres_polygon() -> list[XY]:
    """Ambil garis batas Kecamatan Jebres dalam koordinat meter."""
    with open(DATA / "batas-kecamatan-surakarta.geojson", encoding="utf-8") as f:
        geojson = json.load(f)

    for feature in geojson["features"]:
        if feature["properties"].get("Kecamatan") == "Kecamatan Jebres":
            outline: list[XY] = []
            for lon, lat in feature["geometry"]["coordinates"][0]:
                outline.append(to_xy(lon, lat))
            return outline
    raise KeyError("Kecamatan Jebres tidak ditemukan di GeoJSON")


def map_axes(ax: Axes, title: str) -> None:
    """Atur tampilan sumbu sebagai peta dengan skala sama, tanpa angka sumbu, dan bingkai abu-abu tipis."""
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color("#7a7a7a")
    ax.set_title(title, loc="left")


def scale_bar(ax: Axes, length_m: float, label: str, at: XY = (0.06, 0.06)) -> None:
    """Gambar skala peta. at adalah posisinya dalam pecahan lebar/tinggi sumbu."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    width = x1 - x0
    height = y1 - y0
    bx = x0 + width * at[0]
    by = y0 + height * at[1]

    # latar putih supaya garis skala tidak tertimpa jalan
    ax.add_patch(
        Rectangle(
            (bx - width * 0.02, by - height * 0.025),
            length_m + width * 0.04,
            height * 0.085,
            facecolor="white",
            edgecolor="none",
            alpha=0.9,
            zorder=9,
        )
    )
    ax.plot([bx, bx + length_m], [by, by], color=C_INK, lw=1.6, solid_capstyle="butt", zorder=10)
    ax.text(bx + length_m / 2, by + height * 0.018, label, ha="center", va="bottom", fontsize=7, zorder=10)


def north_arrow(ax: Axes, at: XY = (0.93, 0.86)) -> None:
    """Gambar panah utara berlabel "U"."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + (x1 - x0) * at[0]
    y = y0 + (y1 - y0) * at[1]
    ax.add_patch(
        FancyArrowPatch(
            (x, y), (x, y + (y1 - y0) * 0.07), arrowstyle="-|>", mutation_scale=8, color=C_INK, lw=0.8, zorder=10
        )
    )
    ax.text(x, y - (y1 - y0) * 0.012, "U", ha="center", va="top", fontsize=7, zorder=10)


def save(fig: Figure, name: str) -> None:
    """Simpan gambar ke folder FIGURES lalu tutup."""
    fig.savefig(FIGURES / name, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)


def figure_flow() -> None:
    """Buat Gambar 1, yaitu lima tahap penelitian dalam bentuk kotak berurutan."""
    steps = [
        ("1. Data", "Jaringan jalan\nOpenStreetMap,\n7 titik uji"),
        ("2. Pemodelan graf", "G = (V, E)\n14.115 simpul\n37.112 sisi"),
        ("3. Skenario uji", "Normal dan\nsimulasi banjir\n(645 ruas ditutup)"),
        ("4. Pencarian rute", "A* dan GBFS\npada 12 rute,\ncek ke Dijkstra"),
        ("5. Evaluasi", "Panjang rute,\nsimpul, waktu,\nkompleksitas"),
    ]
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 1.25))
    ax.set_xlim(-0.6, 100.6)
    ax.set_ylim(0, 22)
    ax.axis("off")

    gap = 2.6
    width = (100 - gap * (len(steps) - 1)) / len(steps)
    for i in range(len(steps)):
        title, body = steps[i]
        x = i * (width + gap)

        # kotak dengan bagian judul berwarna abu-abu di atas
        ax.add_patch(Rectangle((x, 1), width, 20, facecolor="white", edgecolor=C_INK, lw=0.7))
        ax.add_patch(Rectangle((x, 15.2), width, 5.8, facecolor="#ededed", edgecolor=C_INK, lw=0.7))
        ax.text(x + width / 2, 18.1, title, ha="center", va="center", fontsize=7.4, fontweight="bold")
        ax.text(x + width / 2, 8.2, body, ha="center", va="center", fontsize=7.2, linespacing=1.3)

        # panah ke kotak berikutnya
        if i < len(steps) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (x + width + 0.3, 11),
                    (x + width + gap - 0.3, 11),
                    arrowstyle="-|>",
                    mutation_scale=7,
                    color=C_INK,
                    lw=0.8,
                )
            )
    save(fig, "gambar1_alur_penelitian.png")


def figure_area(graph: nx.MultiDiGraph[Node], asal: list[TestPoint], tujuan: list[TestPoint]) -> None:
    """Buat Gambar 2, yaitu (a) wilayah studi dan titik uji serta (b) potongan graf berbobot di sekitar O2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.35))

    # panel (a): batas wilayah dan seluruh jaringan jalan
    poly = jebres_polygon()
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    pad = 350
    xmin = min(xs) - pad
    xmax = max(xs) + pad
    ymin = min(ys) - pad
    ymax = max(ys) + pad
    ax1.set_xlim(xmin, xmax)
    ax1.set_ylim(ymin, ymax)
    ax1.add_collection(LineCollection(segments(graph, all_edges(graph)), colors=C_ROAD, linewidths=0.25, zorder=1))

    # arsir zona banjir: bagian Jebres di selatan FLOOD_LAT_MAX
    y_cut = to_xy(LON0, FLOOD_LAT_MAX)[1]
    zone = Rectangle((xmin, ymin), xmax - xmin, y_cut - ymin, facecolor=C_FLOOD, edgecolor="none", zorder=0)
    ax1.add_patch(zone)
    zone.set_clip_path(Polygon(poly, closed=True, transform=ax1.transData))
    ax1.add_patch(Polygon(poly, closed=True, fill=False, edgecolor=C_INK, lw=0.9, zorder=3))

    # titik asal (bulat) dan tempat evakuasi (segitiga), posisi label diatur manual
    offsets = {
        "O1": (0, -6, "center", "top"),
        "O2": (-12, 0, "right", "center"),
        "O3": (0, -6, "center", "top"),
        "O4": (0, -6, "center", "top"),
        "T1": (-5, 3, "right", "bottom"),
        "T2": (5, 3, "left", "bottom"),
        "T3": (0, 6, "center", "bottom"),
    }
    label_box = {"boxstyle": "round,pad=0.08", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    for p in asal + tujuan:
        x, y = node_xy(graph, p["node_id"])
        if p["id"].startswith("T"):
            ax1.scatter([x], [y], s=26, marker="^", facecolor="white", edgecolor=C_INK, linewidths=0.9, zorder=5)
        else:
            ax1.scatter([x], [y], s=16, color=C_INK, zorder=5)
        dx, dy, ha, va = offsets[p["id"]]
        ax1.annotate(
            p["id"],
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=7,
            zorder=6,
            bbox=label_box,
        )

    # kotak putus-putus di sekitar O2 menandai area yang diperbesar di panel (b)
    cx, cy = node_xy(graph, find_point(asal, "O2")["node_id"])
    half = 210.0
    ax1.add_patch(
        Rectangle(
            (cx - half, cy - half),
            2 * half,
            2 * half,
            fill=False,
            edgecolor=C_INK,
            lw=0.7,
            linestyle=(0, (2, 1.5)),
            zorder=7,
        )
    )
    ax1.annotate("(b)", (cx + half, cy + half), xytext=(2, 2), textcoords="offset points", fontsize=7)
    map_axes(ax1, "(a) Kecamatan Jebres dan titik uji")
    scale_bar(ax1, 1000, "1 km")
    north_arrow(ax1)
    ax1.legend(
        handles=[
            Line2D([], [], marker="o", color=C_INK, lw=0, markersize=4, label="Titik asal"),
            Line2D(
                [],
                [],
                marker="^",
                markerfacecolor="white",
                markeredgecolor=C_INK,
                lw=0,
                markersize=5,
                label="Tempat evakuasi",
            ),
            Rectangle((0, 0), 1, 1, facecolor=C_FLOOD, edgecolor="none", label="Zona simulasi banjir"),
        ],
        loc="lower right",
        framealpha=0.95,
        edgecolor="#bdbdbd",
        handlelength=1.2,
        borderpad=0.4,
        labelspacing=0.3,
    )

    # panel (b): ambil ruas di sekitar O2, ruas dua arah dihitung sekali
    x0 = cx - half
    x1 = cx + half
    y0 = cy - half
    y1 = cy + half
    margin = 60
    local: dict[tuple[Node, Node], float] = {}
    for u, v, attrs in graph.edges(data=True):
        ux, uy = node_xy(graph, u)
        vx, vy = node_xy(graph, v)
        u_near = x0 - margin <= ux <= x1 + margin and y0 - margin <= uy <= y1 + margin
        v_near = x0 - margin <= vx <= x1 + margin and y0 - margin <= vy <= y1 + margin
        if u_near or v_near:
            key = (min(u, v), max(u, v))
            local[key] = min(local.get(key, math.inf), float(attrs["length"]))

    local_edges = list(local.keys())
    ax2.add_collection(LineCollection(segments(graph, local_edges), colors="#6b6b6b", linewidths=0.7, zorder=1))
    local_nodes: set[Node] = set()
    for u, v in local_edges:
        local_nodes.add(u)
        local_nodes.add(v)
    node_x = [node_xy(graph, n)[0] for n in local_nodes]
    node_y = [node_xy(graph, n)[1] for n in local_nodes]
    ax2.scatter(node_x, node_y, s=6, color=C_INK, zorder=2)

    # tulis bobot ruas, mulai dari yang terpanjang. ruas < 40 m dan label
    # yang terlalu dekat dengan label lain dilewati supaya tidak bertumpuk.
    by_length = sorted(local.items(), key=edge_length, reverse=True)
    placed: list[XY] = []
    for (u, v), length in by_length:
        ux, uy = node_xy(graph, u)
        vx, vy = node_xy(graph, v)
        mx = (ux + vx) / 2
        my = (uy + vy) / 2
        inside = x0 + 25 <= mx <= x1 - 25 and y0 + 15 <= my <= y1 - 15

        crowded = False
        for qx, qy in placed:
            if (mx - qx) ** 2 + (my - qy) ** 2 < 48**2:
                crowded = True

        if length < 40 or not inside or crowded:
            continue
        placed.append((mx, my))
        ax2.text(mx, my, id_num(length), fontsize=6.3, ha="center", va="center", bbox=WHITE_BOX, zorder=4)

    ax2.scatter([cx], [cy], s=30, color=C_INK, zorder=5)
    ax2.annotate(
        "O2",
        (cx, cy),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        fontweight="bold",
        zorder=6,
        bbox=WHITE_BOX,
    )
    ax2.set_xlim(x0, x1)
    ax2.set_ylim(y0, y1)
    map_axes(ax2, "(b) Simpul dan sisi berbobot (angka = meter)")
    scale_bar(ax2, 100, "100 m")

    fig.tight_layout(w_pad=1.2)
    save(fig, "gambar2_wilayah_dan_graf.png")


def edge_length(item: tuple[tuple[Node, Node], float]) -> float:
    """Kunci pengurutan untuk pasangan (ruas, panjang)."""
    return item[1]


def figure_results(rows: list[CsvRow]) -> None:
    """Buat Gambar 3, yaitu (a) selisih panjang rute GBFS dan (b) jumlah simpul yang diperluas per rute."""
    routes: list[str] = []
    for t in (1, 2, 3):
        for o in (1, 2, 3, 4):
            routes.append(f"O{o}->T{t}")
    x = list(range(len(routes)))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(TEXT_WIDTH_IN, 3.55), sharex=True, gridspec_kw={"hspace": 0.32})

    # panel (a): batang selisih panjang rute untuk kedua skenario
    w = 0.38
    gap_normal = [float(find_row(rows, "Normal", r)["selisih_pct"]) for r in routes]
    gap_flood = [float(find_row(rows, "Banjir_10pct", r)["selisih_pct"]) for r in routes]
    ax1.bar([i - w / 2 for i in x], gap_normal, width=w, color="#4d4d4d", label="Normal")
    ax1.bar(
        [i + w / 2 for i in x],
        gap_flood,
        width=w,
        color="#b8b8b8",
        edgecolor="#4d4d4d",
        lw=0.5,
        label="Simulasi banjir",
    )

    # beri angka hanya pada batang tertinggi tiap skenario
    top = gap_normal.index(max(gap_normal))
    ax1.text(top - w / 2, gap_normal[top] + 2, f"{id_num(gap_normal[top], 2)}%", ha="center", va="bottom", fontsize=6.8)
    top = gap_flood.index(max(gap_flood))
    ax1.text(top + w / 2, gap_flood[top] + 2, f"{id_num(gap_flood[top], 2)}%", ha="center", va="bottom", fontsize=6.8)

    # garis rata-rata
    mean_normal = sum(gap_normal) / len(gap_normal)
    mean_flood = sum(gap_flood) / len(gap_flood)
    ax1.axhline(
        mean_normal, color="#4d4d4d", lw=0.8, ls=(0, (4, 2)), label=f"Rata-rata normal ({id_num(mean_normal, 2)}%)"
    )
    ax1.axhline(
        mean_flood, color="#7a7a7a", lw=0.8, ls=(0, (1, 1.2)), label=f"Rata-rata banjir ({id_num(mean_flood, 2)}%)"
    )

    ax1.set_ylabel("Selisih panjang GBFS\nterhadap A* (%)")
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.legend(loc="upper center", frameon=False, ncol=4, handlelength=1.8, columnspacing=1.0, handletextpad=0.4)
    ax1.set_title("(a) Seberapa jauh rute GBFS lebih panjang dari rute optimal A*", loc="left")

    # panel (b): jumlah simpul yang diperluas, skala log.
    # penanda isi = normal, penanda kosong = simulasi banjir.
    scenarios = [("Normal", -0.12, "normal"), ("Banjir_10pct", 0.12, "banjir")]
    algorithms = [("astar_expanded", "o", C_ASTAR, "A*"), ("gbfs_expanded", "s", C_GBFS, "GBFS")]
    for scenario, offset, name in scenarios:
        xs = [i + offset for i in x]
        for column, marker, color, algo in algorithms:
            ys = [int(find_row(rows, scenario, r)[column]) for r in routes]
            if scenario == "Normal":
                fill = color
            else:
                fill = "white"
            ax2.scatter(
                xs,
                ys,
                s=16,
                marker=marker,
                color=fill,
                edgecolor=color,
                linewidths=0.9,
                zorder=3,
                label=f"{algo}, {name}",
            )

    ax2.set_yscale("log")
    ax2.set_ylim(40, 6500)
    ax2.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax2.yaxis.set_major_formatter(FuncFormatter(tick_label))
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_ylabel("Simpul dieksplorasi\n(skala log)")
    ax2.legend(loc="upper center", frameon=False, ncol=4, handletextpad=0.3, columnspacing=1.2)
    ax2.set_title("(b) Jumlah simpul yang diperiksa sebelum tujuan ditemukan", loc="left")
    ax2.set_xticks(x)
    ax2.set_xticklabels([route_label(r) for r in routes])

    # gaya sumbu yang sama untuk kedua panel
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", color="#e3e3e3", lw=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, 11.6)
        # garis pemisah kelompok tujuan T1 | T2 | T3
        ax.axvline(3.5, color="#d0d0d0", lw=0.6)
        ax.axvline(7.5, color="#d0d0d0", lw=0.6)
    save(fig, "gambar3_hasil_per_rute.png")


def route_panel(
    ax: Axes,
    graph: nx.MultiDiGraph[Node],
    origin: TestPoint,
    goal: TestPoint,
    title: str,
    closed: list[tuple[Node, Node]],
) -> tuple[SearchResult, SearchResult]:
    """Gambar rute A* dan GBFS dari origin ke goal pada satu panel peta."""
    # cari ulang kedua rute
    adj = build_adjacency(graph)
    h = build_heuristic(graph, goal["node_id"])
    astar_result = astar(adj, origin["node_id"], goal["node_id"], h)
    gbfs_result = gbfs(adj, origin["node_id"], goal["node_id"], h)

    # atur batas peta agar kedua rute muat dalam kotak persegi
    astar_path = [node_xy(graph, n) for n in astar_result.path]
    gbfs_path = [node_xy(graph, n) for n in gbfs_result.path]
    xs = [p[0] for p in astar_path + gbfs_path]
    ys = [p[1] for p in astar_path + gbfs_path]
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 220
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)

    # gambar jalan, ruas yang ditutup, lalu kedua rute
    ax.add_collection(LineCollection(segments(graph, all_edges(graph)), colors=C_ROAD, linewidths=0.35, zorder=1))
    if len(closed) > 0:
        ax.add_collection(LineCollection(segments(graph, closed), colors=C_INK, linewidths=1.0, zorder=2))
    ax.plot([p[0] for p in gbfs_path], [p[1] for p in gbfs_path], color=C_GBFS, lw=1.7, ls=(0, (3.5, 1.6)), zorder=3)
    ax.plot([p[0] for p in astar_path], [p[1] for p in astar_path], color=C_ASTAR, lw=1.7, zorder=4)

    # titik asal dan tujuan
    ox, oy = node_xy(graph, origin["node_id"])
    gx, gy = node_xy(graph, goal["node_id"])
    ax.scatter([ox], [oy], s=28, color=C_INK, zorder=6)
    ax.scatter([gx], [gy], s=40, marker="^", facecolor="white", edgecolor=C_INK, linewidths=1.0, zorder=6)
    ax.annotate(
        origin["id"],
        (ox, oy),
        xytext=(5, -4),
        textcoords="offset points",
        fontsize=7.5,
        fontweight="bold",
        va="top",
        zorder=7,
        bbox=WHITE_BOX,
    )
    ax.annotate(
        goal["id"],
        (gx, gy),
        xytext=(5, 3),
        textcoords="offset points",
        fontsize=7.5,
        fontweight="bold",
        zorder=7,
        bbox=WHITE_BOX,
    )

    map_axes(ax, title)
    scale_bar(ax, 500, "500 m", at=(0.70, 0.90))

    # kotak info panjang rute dan jumlah simpul
    astar_info = f"A*: {id_num(astar_result.cost_m)} m, {astar_result.expanded} simpul"
    gbfs_info = f"GBFS: {id_num(gbfs_result.cost_m)} m, {gbfs_result.expanded} simpul"
    info = astar_info + "\n" + gbfs_info
    ax.text(
        0.03,
        0.97,
        info,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7,
        zorder=8,
        bbox={"boxstyle": "square,pad=0.35", "facecolor": "white", "edgecolor": "#bdbdbd", "lw": 0.5},
    )
    return astar_result, gbfs_result


def check_route(result: SearchResult, row: CsvRow, column: str) -> None:
    """Pastikan panjang rute yang digambar sama dengan yang tercatat di CSV."""
    if abs(result.cost_m - float(row[column])) > 0.01:
        raise ValueError(f"rute {row['rute']} tidak cocok dengan results/hasil_eksperimen.csv")


def figure_routes(
    normal: nx.MultiDiGraph[Node],
    flooded: nx.MultiDiGraph[Node],
    closed: list[tuple[Node, Node]],
    asal: list[TestPoint],
    tujuan: list[TestPoint],
    rows: list[CsvRow],
) -> None:
    """Buat Gambar 4, yaitu contoh rute untuk tiap skenario."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.55))
    t2 = find_point(tujuan, "T2")

    # panel (a): O2 -> T2 pada skenario normal
    astar_result, gbfs_result = route_panel(ax1, normal, find_point(asal, "O2"), t2, "(a) O2→T2, skenario normal", [])
    row = find_row(rows, "Normal", "O2->T2")
    check_route(astar_result, row, "astar_m")
    check_route(gbfs_result, row, "gbfs_m")

    # panel (b): O4 -> T2 pada simulasi banjir, ruas yang ditutup ikut digambar
    astar_result, gbfs_result = route_panel(
        ax2, flooded, find_point(asal, "O4"), t2, "(b) O4→T2, simulasi banjir", closed
    )
    row = find_row(rows, "Banjir_10pct", "O4->T2")
    check_route(astar_result, row, "astar_m")
    check_route(gbfs_result, row, "gbfs_m")

    fig.legend(
        handles=[
            Line2D([], [], color=C_ASTAR, lw=1.7, label="Rute A*"),
            Line2D([], [], color=C_GBFS, lw=1.7, ls=(0, (3.5, 1.6)), label="Rute GBFS"),
            Line2D([], [], color=C_INK, lw=1.0, label="Ruas ditutup (simulasi)"),
            Line2D([], [], marker="o", color=C_INK, lw=0, markersize=4.5, label="Titik asal"),
            Line2D(
                [],
                [],
                marker="^",
                markerfacecolor="white",
                markeredgecolor=C_INK,
                lw=0,
                markersize=5.5,
                label="Tempat evakuasi",
            ),
        ],
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.8,
        columnspacing=1.3,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.2)
    save(fig, "gambar4_peta_rute.png")


def main() -> None:
    # load data titik uji, hasil eksperimen, graf jalan, dan graf simulasi banjir
    points = load_points(DATA / "titik-uji.json")
    rows = load_rows()
    normal = load_graph(DATA / "jebres-walk.graphml")
    flooded, closed = simulate_flood(normal)

    # buat keempat gambar
    FIGURES.mkdir(exist_ok=True)
    figure_flow()
    figure_area(normal, points["asal"], points["tujuan"])
    figure_results(rows)
    figure_routes(normal, flooded, closed, points["asal"], points["tujuan"], rows)
    print(f"Gambar tersimpan di {FIGURES}")


if __name__ == "__main__":
    main()

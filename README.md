# Rute evakuasi banjir Kecamatan Jebres: A* dan Greedy Best-First Search

Repo ini berisi source code dan dataset untuk makalah "Perbandingan Kinerja Algoritma A* dan Greedy Best-First Search dalam Penentuan Rute Evakuasi Banjir di Kecamatan Jebres, Kota Surakarta". Program menguji 12 rute dari 4 titik kumpul banjir menuju 3 tempat evakuasi pada kondisi normal dan simulasi banjir.

## Cara menjalankan

Install Python 3.13 dan [uv](https://docs.astral.sh/uv/), lalu jalankan perintah berikut:

```bash
uv run main.py      # jalankan eksperimen dan simpan CSV ke results/
uv run figures.py   # membuat gambar 1 sampai 4 di figures/
```

## Isi folder

| File atau folder | Keterangan |
|---|---|
| `algorithm.py` | Implementasi A*, GBFS, Haversine distance, dan adjacency list |
| `main.py` | Pengujian 12 rute pada dua skenario plus validasi A* terhadap Dijkstra |
| `figures.py` | Script pembuat empat gambar untuk makalah |
| `data/` | Road graph Jebres (14.115 node, 37.112 directed edge), boundary geojson, dan 7 titik uji |
| `results/` | Output CSV per rute dan ringkasan rata-rata |
| `figures/` | Gambar hasil siap pakai untuk makalah |

## Data dan skenario

Eksperimen memakai peta jalan pejalan kaki dari OpenStreetMap dan dua skenario uji:

- area graph mencakup Kecamatan Jebres dengan buffer 1.000 m dan bobot panjang jalan dalam meter.
- titik start dan tujuan mengacu pada Winata dkk. (2025) serta Peraturan Wali Kota Surakarta Nomor 33 Tahun 2023.
- skenario normal memakai graph utuh tanpa penutupan jalan.
- skenario simulasi banjir menutup 10% edge (645 pasang edge, seed 42) di zona selatan lintang -7,563.
- heuristic memakai jarak Haversine (garis lurus) menuju tujuan. Hasil A* di semua kasus uji divalidasi dengan Dijkstra.

## Hasil utama

| Skenario | Rata-rata A* (m) | Rata-rata GBFS (m) | Selisih rata-rata | Selisih maksimum | Node A* | Node GBFS |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 2.569,02 | 3.442,41 | 33,77% | 88,75% | 848,4 | 93,1 |
| Simulasi banjir 10% | 2.799,47 | 3.493,71 | 26,18% | 74,03% | 871,3 | 138,6 |

A* selalu menemukan rute terpendek yang sama dengan Dijkstra di semua 24 kasus uji. GBFS mengekspansi jauh lebih sedikit node, tetapi rutenya rata-rata 26% sampai 34% lebih panjang.

Kolom waktu di CSV (`astar_ms`, `gbfs_ms`, `rata_astar_ms`, `rata_gbfs_ms`) adalah rata-rata 10 kali pencarian, sehingga nilainya tergantung perangkat dan sedikit berubah setiap kali `main.py` dijalankan. Kolom lain selalu sama. CSV di `results/` adalah hasil yang dipakai di makalah:

| Skenario | Waktu A* (ms) | Waktu GBFS (ms) |
|---|---:|---:|
| Normal | 0,884 | 0,092 |
| Simulasi banjir 10% | 0,907 | 0,119 |

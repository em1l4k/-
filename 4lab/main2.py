"""ПР №4. Поиск кратчайшего пути в дорожной сети (алгоритм Дейкстры).

Граф берётся из файла tallinn_drive.graphml (сохранён в предыдущей работе).
Скрипт выводит в консоль все числа, нужные для отчёта:
количество вершин и рёбер, координаты точек, длину и время обоих маршрутов.
"""

import re

import networkx as nx
import numpy as np
import osmnx as ox
import matplotlib.pyplot as plt


# ============================================================
# НАСТРОЙКИ
# ============================================================

GRAPH_FILE = "../tallinn_drive.graphml"

START = (59.4400, 24.7370)   # (широта, долгота) — Балтийский вокзал
END = (59.4358, 24.7566)     # (широта, долгота) — Вируские ворота

DEFAULT_SPEED_KMH = 30       # скорость, если maxspeed не задан


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def parse_speed(value):
    """Скорость из атрибута maxspeed (км/ч).

    maxspeed в OSM бывает числом, строкой '50', строкой '50;30'
    или списком. Берём первое число, иначе скорость по умолчанию.
    """
    if value is None:
        return DEFAULT_SPEED_KMH

    match = re.search(r"\d+(?:\.\d+)?", str(value))

    if match is None:
        return DEFAULT_SPEED_KMH

    speed = float(match.group())

    return speed if speed > 0 else DEFAULT_SPEED_KMH


def haversine_m(lat1, lon1, lat2, lon2):
    """Расстояние между двумя точками на сфере, метры."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)

    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2

    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def best_edge(G, u, v, weight):
    """Ребро u->v с минимальным весом (среди параллельных рёбер).

    Именно его выбирает алгоритм Дейкстры в мультиграфе.
    """
    edges = G[u][v]
    key = min(edges, key=lambda k: edges[k][weight])

    return edges[key]


def route_totals(G, route, weight):
    """Длина (м) и время (с) маршрута по рёбрам, выбранным по weight."""
    total_length = 0.0
    total_time = 0.0

    for u, v in zip(route[:-1], route[1:]):
        edge = best_edge(G, u, v, weight)
        total_length += edge["length"]
        total_time += edge["travel_time"]

    return total_length, total_time


# ============================================================
# 1. ЗАГРУЗКА ГРАФА И ЕГО ХАРАКТЕРИСТИКИ
# ============================================================

print("\n========== ХАРАКТЕРИСТИКИ ГРАФА ==========\n")

G = ox.load_graphml(GRAPH_FILE)

print("Файл графа:", GRAPH_FILE)
print("Количество вершин:", G.number_of_nodes())
print("Количество рёбер:", G.number_of_edges())
print("Направленный граф:", G.is_directed())
print("Мультиграф:", G.is_multigraph())

edge_lengths = [
    data["length"] for _, _, data in G.edges(data=True)
]

print("Общая длина рёбер:", round(sum(edge_lengths) / 1000, 2), "км")
print("Средняя длина ребра:", round(float(np.mean(edge_lengths)), 2), "м")

n_scc = nx.number_strongly_connected_components(G)
print("Сильно связных компонент:", n_scc)


# ============================================================
# 2. ВЕС travel_time
# ============================================================

n_default = 0

for u, v, key, data in G.edges(keys=True, data=True):

    if data.get("maxspeed") is None:
        n_default += 1

    speed_kmh = parse_speed(data.get("maxspeed"))
    speed_ms = speed_kmh / 3.6

    data["speed_kph"] = speed_kmh
    data["travel_time"] = data["length"] / speed_ms

print(
    "Рёбер без maxspeed (скорость по умолчанию "
    f"{DEFAULT_SPEED_KMH} км/ч):",
    n_default
)


# ============================================================
# 3. НАЧАЛЬНАЯ И КОНЕЧНАЯ ТОЧКИ
# ============================================================

print("\n========== НАЧАЛЬНАЯ И КОНЕЧНАЯ ТОЧКИ ==========\n")

o = ox.nearest_nodes(G, X=START[1], Y=START[0])
d = ox.nearest_nodes(G, X=END[1], Y=END[0])

for name, point, node in [
    ("Начало (Балтийский вокзал)", START, o),
    ("Конец (Вируские ворота)", END, d),
]:
    node_lat = G.nodes[node]["y"]
    node_lon = G.nodes[node]["x"]
    shift = haversine_m(point[0], point[1], node_lat, node_lon)

    print(name)
    print(f"  заданные координаты: {point[0]:.4f}, {point[1]:.4f}")
    print(f"  ближайшая вершина: {node}")
    print(f"  координаты вершины: {node_lat:.5f}, {node_lon:.5f}")
    print(f"  смещение до вершины: {shift:.1f} м")

print(
    "Расстояние между точками по прямой:",
    round(haversine_m(START[0], START[1], END[0], END[1]), 1),
    "м"
)


# ============================================================
# 4. ПОИСК ПУТИ (АЛГОРИТМ ДЕЙКСТРЫ)
# ============================================================

try:
    route_len = nx.shortest_path(G, o, d, weight="length")
    route_time = nx.shortest_path(G, o, d, weight="travel_time")

    dist_len = nx.shortest_path_length(G, o, d, weight="length")
    time_time = nx.shortest_path_length(G, o, d, weight="travel_time")

except nx.NetworkXNoPath:
    raise SystemExit("Между выбранными точками нет пути.")

# Длина и время каждого маршрута (по рёбрам, выбранным Дейкстрой)
len_of_len, time_of_len = route_totals(G, route_len, "length")
len_of_time, time_of_time = route_totals(G, route_time, "travel_time")

print("\n========== ПОИСК ПО ДЛИНЕ ==========\n")
print("Алгоритм Дейкстры: вес length")
print("Количество вершин маршрута:", len(route_len))
print("Количество рёбер маршрута:", len(route_len) - 1)
print("Длина маршрута:", round(dist_len, 2), "м")
print("Длина маршрута:", round(dist_len / 1000, 2), "км")
print("Время проезда по этому маршруту:", round(time_of_len / 60, 2), "мин")
print(
    "Средняя скорость:",
    round(len_of_len / time_of_len * 3.6, 1),
    "км/ч"
)

print("\n========== ПОИСК ПО ВРЕМЕНИ ==========\n")
print("Алгоритм Дейкстры: вес travel_time")
print("Количество вершин маршрута:", len(route_time))
print("Количество рёбер маршрута:", len(route_time) - 1)
print("Расчётное время:", round(time_time / 60, 2), "мин")
print("Длина этого маршрута:", round(len_of_time, 2), "м")
print("Длина этого маршрута:", round(len_of_time / 1000, 2), "км")
print(
    "Средняя скорость:",
    round(len_of_time / time_of_time * 3.6, 1),
    "км/ч"
)


# ============================================================
# 5. СРАВНЕНИЕ МАРШРУТОВ
# ============================================================

print("\n========== СРАВНЕНИЕ МАРШРУТОВ ==========\n")

same = route_len == route_time

print("Маршруты совпадают:", "да" if same else "нет")

common = len(set(route_len) & set(route_time))

print("Общих вершин:", common)
print(
    "Разница по длине (по времени минус по длине):",
    round(len_of_time - len_of_len, 2),
    "м"
)
print(
    "Разница по времени (по длине минус по времени):",
    round((time_of_len - time_of_time) / 60, 2),
    "мин"
)


# ============================================================
# 6. ВИЗУАЛИЗАЦИЯ
# ============================================================

fig, ax = ox.plot_graph_route(
    G, route_len,
    route_color="r", route_linewidth=4,
    node_size=0, show=False, close=False
)
ax.set_title("Кратчайший маршрут по длине")
fig.savefig("route_length.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = ox.plot_graph_route(
    G, route_time,
    route_color="r", route_linewidth=4,
    node_size=0, show=False, close=False
)
ax.set_title("Оптимальный маршрут по времени")
fig.savefig("route_time.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, ax = ox.plot_graph_routes(
    G, [route_len, route_time],
    route_colors=["r", "b"], route_linewidth=4,
    node_size=0, show=False, close=False
)
ax.set_title("Сравнение: по длине (красный), по времени (синий)")
fig.savefig("routes_compare.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("\nСохранены файлы: route_length.png, route_time.png, routes_compare.png")
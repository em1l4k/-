
import os
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt


# ============================================================
# 1. НАСТРОЙКИ
# ============================================================

GRAPH_FILE = "../tallinn_drive.graphml"

# Координаты начальной точки — Балтийский вокзал
START = (59.4400, 24.7370)

# Координаты конечной точки — Вируские ворота
END = (59.4358, 24.7566)


# ============================================================
# 2. ЗАГРУЗКА ДОРОЖНОГО ГРАФА
# ============================================================

print("\n========== ЗАГРУЗКА ГРАФА ==========\n")

if not os.path.exists(GRAPH_FILE):
    raise FileNotFoundError(
        f"Файл {GRAPH_FILE} не найден. "
        "Помести его в папку с программой."
    )

G = ox.load_graphml(GRAPH_FILE)

print("Граф успешно загружен!")
print("Количество вершин:", G.number_of_nodes())
print("Количество рёбер:", G.number_of_edges())



# ============================================================
# 3. ДОБАВЛЕНИЕ ВРЕМЕНИ ПРОЕЗДА
# ============================================================

print("\n========== ПОДГОТОВКА ВЕСОВ ==========\n")

import math

# Добавляем скорости движения на дорогах
G = ox.add_edge_speeds(
    G,
    fallback=30
)

fixed_speeds = 0
fixed_lengths = 0

# Проверяем каждое ребро графа
for u, v, key, data in G.edges(keys=True, data=True):

    # Проверяем длину ребра
    length = data.get("length")

    if length is None or not math.isfinite(float(length)) or float(length) <= 0:

        # Получаем координаты начальной и конечной вершин
        lat1 = G.nodes[u]["y"]
        lon1 = G.nodes[u]["x"]

        lat2 = G.nodes[v]["y"]
        lon2 = G.nodes[v]["x"]

        # Рассчитываем расстояние по формуле гаверсинуса
        p1 = math.radians(lat1)
        p2 = math.radians(lat2)

        dlat = p2 - p1
        dlon = math.radians(lon2 - lon1)

        a = (
            math.sin(dlat / 2) ** 2 +
            math.cos(p1) * math.cos(p2) *
            math.sin(dlon / 2) ** 2
        )

        distance = 2 * 6371000 * math.asin(math.sqrt(a))

        data["length"] = distance
        fixed_lengths += 1

    # Проверяем скорость движения
    speed = data.get("speed_kph")

    if speed is None or not math.isfinite(float(speed)) or float(speed) <= 0:

        data["speed_kph"] = 30
        fixed_speeds += 1

    # Гарантируем числовой формат
    data["length"] = float(data["length"])
    data["speed_kph"] = float(data["speed_kph"])


# Рассчитываем время проезда каждого ребра
G = ox.add_edge_travel_times(G)

print("Подготовка весов завершена!")

print("Исправлено длин рёбер:", fixed_lengths)
print("Исправлено скоростей:", fixed_speeds)

print("Вес length:", "готов")
print("Вес travel_time:", "готов")

# Проверяем пример ребра
edge = next(iter(G.edges(data=True)))

print("\nПример атрибутов ребра:")
print(edge[2])


# ============================================================
# 4. ВЫБОР НАЧАЛЬНОЙ И КОНЕЧНОЙ ВЕРШИН
# ============================================================

print("\n========== ВЫБОР ТОЧЕК ==========\n")

# Находим ближайшие вершины дорожного графа
start_node = ox.nearest_nodes(
    G,
    X=START[1],
    Y=START[0]
)

end_node = ox.nearest_nodes(
    G,
    X=END[1],
    Y=END[0]
)

print("Начальная вершина:", start_node)
print("Конечная вершина:", end_node)


# ============================================================
# 5. АЛГОРИТМ ДЕЙКСТРЫ ПО ДЛИНЕ
# ============================================================

print("\n========== ПОИСК ПО ДЛИНЕ ==========\n")

# Ищем путь с минимальной суммарной длиной рёбер
route_length = nx.shortest_path(
    G,
    source=start_node,
    target=end_node,
    weight="length",
    method="dijkstra"
)

# Получаем длину найденного пути
distance_length = nx.shortest_path_length(
    G,
    source=start_node,
    target=end_node,
    weight="length",
    method="dijkstra"
)

print("Алгоритм Дейкстры: вес length")
print("Количество вершин маршрута:", len(route_length))
print("Длина маршрута:", round(distance_length, 2), "м")
print("Длина маршрута:", round(distance_length / 1000, 2), "км")


# ============================================================
# 6. АЛГОРИТМ ДЕЙКСТРЫ ПО ВРЕМЕНИ
# ============================================================

print("\n========== ПОИСК ПО ВРЕМЕНИ ==========\n")

# Ищем путь с минимальным временем проезда
route_time = nx.shortest_path(
    G,
    source=start_node,
    target=end_node,
    weight="travel_time",
    method="dijkstra"
)

# Получаем время проезда найденного пути
time_seconds = nx.shortest_path_length(
    G,
    source=start_node,
    target=end_node,
    weight="travel_time",
    method="dijkstra"
)

print("Алгоритм Дейкстры: вес travel_time")
print("Количество вершин маршрута:", len(route_time))
print("Расчётное время:", round(time_seconds / 60, 2), "мин")


# ============================================================
# 7. СРАВНЕНИЕ ДВУХ МАРШРУТОВ
# ============================================================

print("\n========== СРАВНЕНИЕ МАРШРУТОВ ==========\n")


def calculate_route_weight(G, route, weight):
    """
    Рассчитывает суммарный вес маршрута.
    Для параллельных рёбер выбирается ребро
    с минимальным значением нужного веса.
    """

    total = 0

    for i in range(len(route) - 1):

        u = route[i]
        v = route[i + 1]

        edges = G.get_edge_data(u, v)

        edge_weight = min(
            data[weight]
            for data in edges.values()
        )

        total += edge_weight

    return total


# Длина маршрута, найденного по времени
length_time_route = calculate_route_weight(
    G,
    route_time,
    "length"
)

# Время маршрута, найденного по длине
time_length_route = calculate_route_weight(
    G,
    route_length,
    "travel_time"
)

print("МАРШРУТ 1 — минимальная длина")
print("Длина:", round(distance_length / 1000, 2), "км")
print(
    "Время:",
    round(time_length_route / 60, 2),
    "мин"
)

print("\nМАРШРУТ 2 — минимальное время")
print("Длина:", round(length_time_route / 1000, 2), "км")
print(
    "Время:",
    round(time_seconds / 60, 2),
    "мин"
)


# ============================================================
# 8. ВИЗУАЛИЗАЦИЯ МАРШРУТА ПО ДЛИНЕ
# ============================================================

print("\n========== ВИЗУАЛИЗАЦИЯ ==========\n")

fig, ax = ox.plot_graph_route(
    G,
    route_length,
    route_color="blue",
    route_linewidth=4,
    node_size=0,
    bgcolor="white",
    show=False,
    close=False
)

ax.set_title("Кратчайший маршрут по длине")

fig.savefig(
    "route_by_length.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("Сохранён route_by_length.png")


# ============================================================
# 9. ВИЗУАЛИЗАЦИЯ МАРШРУТА ПО ВРЕМЕНИ
# ============================================================

fig, ax = ox.plot_graph_route(
    G,
    route_time,
    route_color="red",
    route_linewidth=4,
    node_size=0,
    bgcolor="white",
    show=False,
    close=False
)

ax.set_title("Оптимальный маршрут по времени")

fig.savefig(
    "route_by_time.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("Сохранён route_by_time.png")


# ============================================================
# 10. ИТОГОВЫЕ РЕЗУЛЬТАТЫ
# ============================================================

print("\n========== ИТОГИ РАБОТЫ ==========\n")

print("Начальная точка: Балтийский вокзал")
print("Конечная точка: Вируские ворота")

print("\nПо длине:")
print("Расстояние:", round(distance_length / 1000, 2), "км")
print("Время:", round(time_length_route / 60, 2), "мин")

print("\nПо времени:")
print("Расстояние:", round(length_time_route / 1000, 2), "км")
print("Время:", round(time_seconds / 60, 2), "мин")

if route_length == route_time:
    print("\nОба алгоритма нашли одинаковый маршрут.")
else:
    print("\nМаршруты по длине и времени отличаются.")

print("\nРабота программы завершена!")

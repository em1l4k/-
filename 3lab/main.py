
import io
import os
import time

import numpy as np
import pandas as pd
import requests
import networkx as nx
import osmnx as ox
import matplotlib.pyplot as plt


# ============================================================
# НАСТРОЙКИ
# ============================================================

OBS_MIN = 1               # Время наблюдения, минут
CENTER = (59.437, 24.7536)   # Центр Таллина

DRIVE_DIST = 3000             # Радиус дорожного графа, метры
TRAM_DIST = 4000              # Радиус трамвайного графа, метры
R_PASS = 60                   # Радиус прохождения контрольной точки

OVERPASS_SERVERS = [
    "https://overpass-api.de/api",
    "https://overpass.private.coffee/api",
    "https://overpass.kumi.systems/api",
]

URL = "https://transport.tallinn.ee/gps.txt"

COLS = [
    "type", "line", "lon", "lat", "empty",
    "heading", "vehicle_id", "status",
    "unknown", "destination"
]

TYPES = {
    1: "троллейбус",
    2: "автобус",
    3: "трамвай"
}


# ============================================================
# 1. ПОЛУЧЕНИЕ ДАННЫХ О ТРАНСПОРТЕ
# ============================================================

def snapshot():
    """Получение текущего положения общественного транспорта."""

    response = requests.get(URL, timeout=20)
    response.raise_for_status()

    df = pd.read_csv(
        io.StringIO(response.text),
        header=None,
        names=COLS,
        usecols=range(len(COLS)),
        on_bad_lines="skip",
        dtype={"line": str}
    )

    # Преобразуем необходимые столбцы в числа
    for column in ["type", "lon", "lat", "heading", "vehicle_id"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Удаляем некорректные координаты
    df = df.dropna(
        subset=["type", "lon", "lat", "vehicle_id"]
    )

    df = df[
        (df["lon"] != 0) &
        (df["lat"] != 0)
    ].copy()

    # Перевод координат из целых чисел в градусы
    df["lon"] = df["lon"] / 1_000_000
    df["lat"] = df["lat"] / 1_000_000

    df["type"] = df["type"].astype(int)
    df["vehicle_id"] = df["vehicle_id"].astype(int)

    # Название типа транспорта
    df["type_name"] = df["type"].map(TYPES)

    # Время получения данных
    df["ts"] = pd.Timestamp.now()

    return df


# ============================================================
# 2. РАСЧЁТ РАССТОЯНИЯ МЕЖДУ КООРДИНАТАМИ
# ============================================================

def dist_m(lat1, lon1, lat2, lon2):
    """Расстояние по формуле гаверсинуса в метрах."""

    p1 = np.radians(lat1)
    p2 = np.radians(lat2)

    dphi = p2 - p1
    dl = np.radians(lon2 - lon1)

    a = (
        np.sin(dphi / 2) ** 2 +
        np.cos(p1) * np.cos(p2) *
        np.sin(dl / 2) ** 2
    )

    return 2 * 6371000 * np.arcsin(np.sqrt(a))


# ============================================================
# 3. ЗАГРУЗКА ДОРОЖНОГО ГРАФА
# ============================================================

def graph_from_osm_api(half_side_m=1500):
    """
    Запасной способ получения карты через
    стандартный API OpenStreetMap.
    """

    lat0, lon0 = CENTER

    while half_side_m >= 300:

        dlat = half_side_m / 111320

        dlon = half_side_m / (
            111320 * np.cos(np.radians(lat0))
        )

        bbox = (
            f"{lon0 - dlon},{lat0 - dlat},"
            f"{lon0 + dlon},{lat0 + dlat}"
        )

        try:
            response = requests.get(
                "https://api.openstreetmap.org/api/0.6/map",
                params={"bbox": bbox},
                headers={"User-Agent": "student-lab"},
                timeout=60
            )

            if response.status_code == 200:

                with open("../tallinn.osm", "wb") as file:
                    file.write(response.content)

                G = ox.graph_from_xml(
                    "../tallinn.osm",
                    simplify=True,
                    retain_all=True
                )

                if G.number_of_nodes() > 0:
                    print("Карта успешно загружена через OSM API")
                    return G

        except Exception as e:
            print("Ошибка OSM API:", type(e).__name__)

        print(
            "OSM API:", response.status_code
            if "response" in locals() else "ошибка",
            "- уменьшаю область"
        )

        half_side_m //= 2

    raise RuntimeError(
        "Не удалось загрузить дорожную сеть"
    )


def get_graph(filename, use_osm_api_fallback=False, **kwargs):
    """
    Загрузка графа:
    1. Из сохранённого файла.
    2. Через серверы Overpass.
    3. Через резервный API OpenStreetMap.
    """

    # Проверяем наличие ранее сохранённого графа
    if os.path.exists(filename):

        try:
            G = ox.load_graphml(filename)

            if G.number_of_nodes() > 0:
                print("Граф загружен из:", filename)
                return G

        except Exception as e:
            print("Ошибка чтения графа:", type(e).__name__)

    # Пробуем разные серверы Overpass
    for url in OVERPASS_SERVERS:

        try:
            ox.settings.overpass_url = url
            ox.settings.overpass_rate_limit = False
            ox.settings.requests_timeout = 60

            print("Пробую сервер:", url)

            G = ox.graph_from_point(
                CENTER,
                **kwargs
            )

            if G.number_of_nodes() == 0:
                continue

            ox.save_graphml(G, filename)

            print("Граф успешно загружен!")
            return G

        except Exception as e:

            print("Не удалось:", type(e).__name__)

    # Резервный способ загрузки
    if use_osm_api_fallback:

        print(
            "Все серверы Overpass недоступны."
        )

        print(
            "Пробую резервный способ загрузки..."
        )

        G = graph_from_osm_api()

        ox.save_graphml(G, filename)

        return G

    return None


# ============================================================
# 4. ПОСТРОЕНИЕ ДОРОЖНОГО ГРАФА
# ============================================================

print("\n========== ДОРОЖНЫЙ ГРАФ ==========\n")

G = get_graph(
    "../tallinn_drive.graphml",
    use_osm_api_fallback=True,
    dist=DRIVE_DIST,
    network_type="drive",
    retain_all=True
)

print("\nХАРАКТЕРИСТИКИ ГРАФА")

print("Количество вершин:", G.number_of_nodes())
print("Количество рёбер:", G.number_of_edges())
print("Направленный граф:", G.is_directed())

# Рассчитываем степени вершин
degrees = [
    degree for node, degree in G.degree()
]

print(
    "Средняя степень вершины:",
    round(np.mean(degrees), 2)
)

# Получаем длины рёбер
edge_lengths = [
    data["length"]
    for u, v, key, data in G.edges(
        keys=True,
        data=True
    )
    if "length" in data
]

if edge_lengths:

    print(
        "Общая длина рёбер:",
        round(sum(edge_lengths) / 1000, 2),
        "км"
    )

    print(
        "Средняя длина ребра:",
        round(np.mean(edge_lengths), 2),
        "м"
    )

# Приблизительно считаем перекрёстки
undirected_G = nx.Graph(G)

intersections = sum(
    1 for node, degree in undirected_G.degree()
    if degree > 2
)

print(
    "Количество вершин со степенью больше 2:",
    intersections
)


# ============================================================
# 5. ВИЗУАЛИЗАЦИЯ ДОРОЖНОГО ГРАФА
# ============================================================

fig, ax = ox.plot_graph(
    G,
    node_size=0,
    edge_linewidth=0.4,
    bgcolor="white",
    edge_color="gray",
    show=False,
    close=False
)

fig.savefig(
    "graph_drive.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\nСохранён файл graph_drive.png")


# ============================================================
# 6. РАСПРЕДЕЛЕНИЕ СТЕПЕНЕЙ ВЕРШИН
# ============================================================

deg = pd.Series(
    dict(undirected_G.degree())
).value_counts().sort_index()

plt.figure(figsize=(9, 5))

deg.plot.bar(
    title="Распределение степеней вершин"
)

plt.xlabel("Степень вершины")
plt.ylabel("Количество вершин")
plt.tight_layout()

plt.savefig(
    "degree_hist.png",
    dpi=150
)

plt.show()
plt.close()


# ============================================================
# 7. ПОИСК КРАТЧАЙШЕГО ПУТИ
# ============================================================

print("\n========== КРАТЧАЙШИЙ ПУТЬ ==========\n")

# Балтийский вокзал
o = ox.nearest_nodes(
    G,
    X=24.7370,
    Y=59.4400
)

# Вируские ворота
d = ox.nearest_nodes(
    G,
    X=24.7566,
    Y=59.4358
)

try:

    route = nx.astar_path(
        G,
        o,
        d,
        weight="length",
        heuristic=heuristic
    )

    length = nx.shortest_path_length(
        G,
        o,
        d,
        weight="length"
    )

    print(
        "Количество вершин маршрута:",
        len(route)
    )

    print(
        "Длина кратчайшего пути:",
        round(length / 1000, 2),
        "км"
    )

    fig, ax = ox.plot_graph_route(
        G,
        route,
        node_size=0,
        route_linewidth=3,
        show=False,
        close=False
    )

    fig.savefig(
        "shortest_path.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

except nx.NetworkXNoPath:

    print("Между выбранными точками нет пути.")


# ============================================================
# 8. ПОСТРОЕНИЕ ТРАМВАЙНОГО ГРАФА
# ============================================================

print("\n========== ТРАМВАЙНЫЙ ГРАФ ==========\n")

Gt = get_graph(
    "../tallinn_tram.graphml",
    dist=TRAM_DIST,
    network_type="all",
    custom_filter='["railway"="tram"]',
    retain_all=True
)

if Gt is None or Gt.number_of_nodes() == 0:

    print(
        "Трамвайный граф не загружен."
    )

    print(
        "Используем дорожный граф вместо него."
    )

    Gt = G

print(
    "Вершин трамвайного графа:",
    Gt.number_of_nodes()
)

print(
    "Рёбер трамвайного графа:",
    Gt.number_of_edges()
)


# ============================================================
# 9. ПОЛУЧЕНИЕ ПОЛОЖЕНИЯ ТРАНСПОРТА
# ============================================================

print("\n========== ТЕКУЩИЙ ТРАНСПОРТ ==========\n")

df = snapshot()

print("Всего транспортных средств:", len(df))

print("\nКоличество по типам:")

print(
    df["type_name"].value_counts()
)

# Выбираем только трамваи
tram = df[df["type"] == 3].copy()

# Привязываем трамваи к ближайшим вершинам графа
if not tram.empty:

    tram["node"] = ox.nearest_nodes(
        Gt,
        X=tram["lon"].values,
        Y=tram["lat"].values
    )

    print("\nТрамваи и их ближайшие вершины:")

    print(
        tram[
            ["line", "vehicle_id", "node", "destination"]
        ].head()
    )



# ============================================================
# 10. ВИЗУАЛИЗАЦИЯ ТРАНСПОРТА НА КАРТЕ
# ============================================================

print("\n========== ВИЗУАЛИЗАЦИЯ ТРАНСПОРТА ==========\n")

# Получаем координаты всех вершин дорожного графа
nodes, edges = ox.graph_to_gdfs(G)

# Определяем границы дорожной сети
min_lon = nodes.geometry.x.min()
max_lon = nodes.geometry.x.max()

min_lat = nodes.geometry.y.min()
max_lat = nodes.geometry.y.max()

# Добавляем небольшой запас вокруг карты
margin_lon = (max_lon - min_lon) * 0.05
margin_lat = (max_lat - min_lat) * 0.05

min_lon -= margin_lon
max_lon += margin_lon

min_lat -= margin_lat
max_lat += margin_lat

# Оставляем только транспорт внутри области графа
df_map = df[
    (df["lon"] >= min_lon) &
    (df["lon"] <= max_lon) &
    (df["lat"] >= min_lat) &
    (df["lat"] <= max_lat)
].copy()

print("Всего транспортных средств:", len(df))
print("В пределах дорожного графа:", len(df_map))
print("За пределами графа:", len(df) - len(df_map))

# Рисуем дорожную сеть
fig, ax = ox.plot_graph(
    G,
    node_size=0,
    edge_linewidth=0.5,
    edge_color="gray",
    bgcolor="white",
    show=False,
    close=False
)

# Наносим транспортные средства
colors = {
    1: "green",
    2: "blue",
    3: "red"
}

for transport_type, color in colors.items():

    vehicles = df_map[
        df_map["type"] == transport_type
    ]

    ax.scatter(
        vehicles["lon"],
        vehicles["lat"],
        s=18,
        c=color,
        label=TYPES[transport_type],
        zorder=5
    )

# Ограничиваем карту границами дорожной сети
ax.set_xlim(min_lon, max_lon)
ax.set_ylim(min_lat, max_lat)

ax.legend()
ax.set_title("Общественный транспорт на дорожном графе Таллина")

fig.savefig(
    "vehicles_on_graph.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("Карта сохранена: vehicles_on_graph.png")



# ============================================================
# 11. ВЫБОР ЛИНИИ ДЛЯ АНАЛИЗА ИНТЕРВАЛОВ
# ============================================================

print("\n========== АНАЛИЗ ИНТЕРВАЛОВ ==========\n")

if tram.empty:

    print(
        "Сейчас нет доступных трамваев."
    )

    raise SystemExit

# Выбираем наиболее представленную трамвайную линию
LINE = tram["line"].value_counts().index[0]

sel = tram[
    tram["line"] == LINE
].copy()

# Находим трамвай, ближайший к центру города
sel["d_center"] = dist_m(
    sel["lat"],
    sel["lon"],
    CENTER[0],
    CENTER[1]
)

ref = sel.sort_values(
    "d_center"
).iloc[0]

REF_LAT = ref["lat"]
REF_LON = ref["lon"]

print("Выбранная линия:", LINE)

print(
    "Контрольная точка:",
    REF_LAT,
    REF_LON
)


# ============================================================
# 12. СБОР ИСТОРИИ ПЕРЕДВИЖЕНИЯ ТРАНСПОРТА
# ============================================================

print("\nНачинаем сбор данных...")

frames = []

# Один снимок каждые 10 секунд
n_shots = OBS_MIN * 6

for i in range(n_shots):

    try:

        s = snapshot()

        # Оставляем только нужную трамвайную линию
        s = s[
            (s["type"] == 3) &
            (s["line"] == LINE)
        ].copy()

        frames.append(s)

        print(
            f"Снимок {i + 1}/{n_shots}. "
            f"Машин: {len(s)}"
        )

    except Exception as e:

        print(
            f"Ошибка снимка {i + 1}:",
            type(e).__name__
        )

    if i < n_shots - 1:
        time.sleep(10)


if not frames:

    raise SystemExit(
        "Не удалось получить данные для анализа."
    )

# Объединяем все снимки
hist = pd.concat(
    frames,
    ignore_index=True
)

# Сохраняем историю
hist.to_csv(
    "headway_history.csv",
    index=False,
    encoding="utf-8-sig"
)

print(
    "\nВсего записей истории:",
    len(hist)
)


# ============================================================
# 13. ОПРЕДЕЛЕНИЕ ПРОХОЖДЕНИЯ КОНТРОЛЬНОЙ ТОЧКИ
# ============================================================

# Рассчитываем расстояние каждой машины
# до контрольной точки

hist["dist"] = dist_m(
    hist["lat"],
    hist["lon"],
    REF_LAT,
    REF_LON
)

# Оставляем машины в радиусе контрольной точки
hits = hist[
    hist["dist"] < R_PASS
].copy()

hits = hits.sort_values(
    ["vehicle_id", "ts"]
)

passes = []

# Обрабатываем каждую машину отдельно
for vid, g in hits.groupby("vehicle_id"):

    # Если между снимками больше 90 секунд,
    # считаем это новым прохождением
    grp = (
        g["ts"].diff().dt.total_seconds()
        .fillna(0) > 90
    ).cumsum()

    for _, gg in g.groupby(grp):

        # Выбираем снимок, где машина
        # находилась ближе всего к точке
        best = gg.loc[
            gg["dist"].idxmin()
        ]

        passes.append(best)


# ============================================================
# 14. РАСЧЁТ ИНТЕРВАЛОВ ДВИЖЕНИЯ
# ============================================================

if not passes:

    print(
        "Ни одна машина не прошла контрольную точку."
    )

    print(
        "Увеличь время наблюдения или радиус R_PASS."
    )

else:

    passes = pd.DataFrame(
        passes
    ).sort_values("ts")

    print("\nПРОХОЖДЕНИЯ КОНТРОЛЬНОЙ ТОЧКИ")

    print(
        passes[
            ["ts", "vehicle_id", "destination", "dist"]
        ]
    )

    results = []

    # Рассчитываем интервалы отдельно
    # для каждого направления движения
    for dest, g in passes.groupby(
        "destination",
        dropna=False
    ):

        g = g.sort_values("ts")

        intervals = (
            g["ts"]
            .diff()
            .dt.total_seconds()
            .dropna() / 60
        )

        print("\nНаправление:", dest)

        print(
            "Количество проходов:",
            len(g)
        )

        print(
            "Количество интервалов:",
            len(intervals)
        )

        if len(intervals) > 0:

            print(
                "Средний интервал:",
                round(intervals.mean(), 2),
                "мин"
            )

            print(
                "Минимальный интервал:",
                round(intervals.min(), 2),
                "мин"
            )

            print(
                "Максимальный интервал:",
                round(intervals.max(), 2),
                "мин"
            )

            print(
                "Стандартное отклонение:",
                round(intervals.std(), 2),
                "мин"
            )

            results.append(
                pd.DataFrame({
                    "destination": dest,
                    "interval_min": intervals.values
                })
            )


    # ========================================================
    # 15. ПОСТРОЕНИЕ ГРАФИКА ИНТЕРВАЛОВ
    # ========================================================

    if results:

        results = pd.concat(
            results,
            ignore_index=True
        )

        plt.figure(figsize=(10, 6))

        for dest, g in results.groupby(
            "destination",
            dropna=False
        ):

            plt.hist(
                g["interval_min"],
                bins=10,
                alpha=0.6,
                label=str(dest)
            )

        plt.title(
            f"Интервалы движения трамваев, линия {LINE}"
        )

        plt.xlabel("Интервал движения, минуты")
        plt.ylabel("Количество интервалов")

        plt.legend()
        plt.tight_layout()

        plt.savefig(
            "headways.png",
            dpi=150
        )

        plt.show()
        plt.close()

        print(
            "\nГрафик интервалов сохранён: headways.png"
        )

    else:

        print(
            "\nНедостаточно данных для построения графика."
        )


# ============================================================
# ЗАВЕРШЕНИЕ РАБОТЫ
# ============================================================

print("\n========== РАБОТА ЗАВЕРШЕНА ==========")

print("Созданы следующие файлы:")

files = [
    "tallinn_drive.graphml",
    "tallinn_tram.graphml",
    "graph_drive.png",
    "degree_hist.png",
    "shortest_path.png",
    "vehicles_on_graph.png",
    "headway_history.csv",
    "headways.png"
]

for filename in files:

    if os.path.exists(filename):
        print("[OK]", filename)

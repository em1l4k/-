# -*- coding: utf-8 -*-
"""Практическая работа №6. Построение OD-матрицы для Таллина.

Важно: zones_tallinn.csv содержит демонстрационные (условные) социально-экономические
значения, а не официальную перепись. Замените их реальными данными, если они есть.
Скрипт загружает границу Таллина и дорожный граф OpenStreetMap при первом запуске.
"""
from pathlib import Path
import math
import warnings
import scipy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "results"
DATA.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
ZONES_FILE = DATA / "zones_tallinn.csv"
BETA = 0.8                 # затухание поездок на 1 км; можно менять для эксперимента
TOLERANCE = 1e-5           # критерий сходимости Фернесса
MAX_ITERATIONS = 1000


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def create_demo_zones():
    """12 условных зон Таллина. Координаты центров заданы вручную."""
    rows = [
        (1, "Kesklinn", 59.4360, 24.7536, 42000, 52000, 9000, 0.42),
        (2, "Lasnamae", 59.4400, 24.8350, 118000, 25000, 15000, 0.48),
        (3, "Mustamae", 59.3980, 24.6680, 66000, 21000, 10000, 0.45),
        (4, "Haabersti", 59.4260, 24.6250, 47000, 14000, 7000, 0.52),
        (5, "Nomme", 59.3890, 24.6820, 39000, 11000, 6000, 0.58),
        (6, "Kristiine", 59.4140, 24.7120, 32000, 19000, 5000, 0.46),
        (7, "Pohja-Tallinn", 59.4550, 24.7250, 60000, 23000, 8000, 0.40),
        (8, "Pirita", 59.4670, 24.8340, 19000, 6000, 3000, 0.63),
        (9, "Pae", 59.4260, 24.8050, 24000, 9000, 3500, 0.47),
        (10, "Ulemiste", 59.4160, 24.7990, 9000, 31000, 1500, 0.38),
        (11, "Kopli", 59.4630, 24.6900, 25000, 7000, 3500, 0.43),
        (12, "Tondi", 59.4010, 24.7250, 18000, 12000, 2500, 0.50),
    ]
    df = pd.DataFrame(rows, columns=["zone_id", "zone_name", "lat", "lon", "population", "employed", "students", "car_owners_share"])
    df.to_csv(ZONES_FILE, index=False, encoding="utf-8-sig")
    print(f"Создан файл с 12 демонстрационными зонами: {ZONES_FILE}")
    print("ВНИМАНИЕ: значения населения/занятости/студентов условные, не данные переписи!\n")
    return df


def load_zones():
    if not ZONES_FILE.exists():
        return create_demo_zones()
    df = pd.read_csv(ZONES_FILE)
    required = {"zone_id", "zone_name", "lat", "lon", "population", "employed", "students", "car_owners_share"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"В {ZONES_FILE.name} отсутствуют столбцы: {', '.join(sorted(missing))}")
    if len(df) < 2:
        raise ValueError("Для OD-матрицы необходимо минимум две зоны")
    return df


def calculate_trip_totals(zones):
    # Генерация: жители + студенты (учебные поездки); привлечение: рабочие места + учебные места.
    # Коэффициенты условные и должны быть откалиброваны по фактическим обследованиям.
    z = zones.copy()
    z["generation"] = z["population"] * 0.65 + z["students"] * 0.35
    z["attraction"] = z["employed"] * 0.85 + z["students"] * 0.15
    # Балансируем суммарное привлечение к суммарной генерации, сохраняя относительные доли A_j.
    attraction_sum = z["attraction"].sum()
    if attraction_sum <= 0 or z["generation"].sum() <= 0:
        raise ValueError("Генерация и привлечение должны быть положительными")
    z["attraction"] *= z["generation"].sum() / attraction_sum
    return z


def build_distance_matrix(zones):
    n = len(zones)
    distances = np.zeros((n, n), dtype=float)
    # Пытаемся получить автомобильные расстояния по улично-дорожной сети OSM.
    try:
        import osmnx as ox
        import networkx as nx
        print("Загружаю дорожный граф Таллина из OpenStreetMap (при первом запуске нужен интернет)...")
        graph = ox.load_graphml(DATA / "tallinn_drive.graphml")
        graph = ox.project_graph(graph)
        nodes, edges = ox.graph_to_gdfs(graph, nodes=True, edges=True)
        projected = zones.copy()
        projected["geometry"] = ox.projection.project_gdf(
            __import__("geopandas").GeoDataFrame(
                projected, geometry=__import__("geopandas").points_from_xy(projected.lon, projected.lat), crs="EPSG:4326"
            ), to_crs=nodes.crs
        ).geometry
        node_ids = [ox.distance.nearest_nodes(graph, p.x, p.y) for p in projected.geometry]
        for i in range(n):
            lengths = nx.single_source_dijkstra_path_length(graph, node_ids[i], weight="length")
            for j in range(n):
                distances[i, j] = lengths.get(node_ids[j], np.nan) / 1000.0
        if np.isnan(distances).any():
            raise RuntimeError("В графе есть недостижимые пары зон")
        print("Матрица расстояний построена по автомобильному графу OSM.")
        return distances, "автомобильные расстояния по OpenStreetMap"
    except Exception as exc:
        warnings.warn(f"Не удалось построить дорожные расстояния ({exc}). Использую расстояния по прямой.")
        for i in range(n):
            for j in range(n):
                distances[i, j] = haversine_km(zones.iloc[i].lat, zones.iloc[i].lon,
                                                zones.iloc[j].lat, zones.iloc[j].lon)
        # Простая поправка, чтобы приблизить расстояние по прямой к городской сети.
        distances *= 1.25
        np.fill_diagonal(distances, 0.0)
        return distances, "оценка расстояния по прямой × 1.25 (резервный вариант)"


def gravity_seed(generation, attraction, distances, beta):
    # Tij = K * Gi * Aj * exp(-beta * dij); K — начальный нормировочный коэффициент.
    friction = np.exp(-beta * distances)
    np.fill_diagonal(friction, 0.0)  # внутризонные поездки в этой работе не учитываем
    seed = np.outer(generation, attraction) * friction
    total = seed.sum()
    if total <= 0:
        raise ValueError("Гравитационная модель дала нулевую сумму. Проверьте зоны и beta.")
    k = generation.sum() / total
    return seed * k, k


def furness(matrix, row_targets, col_targets, tolerance=TOLERANCE, max_iterations=MAX_ITERATIONS):
    """Двухсторонняя балансировка: строки -> генерация, столбцы -> привлечение."""
    t = matrix.astype(float).copy()
    t[t < 0] = 0
    for _ in range(100):
        zero_rows = np.where((t.sum(axis=1) == 0) & (row_targets > 0))[0]
        zero_cols = np.where((t.sum(axis=0) == 0) & (col_targets > 0))[0]
        if len(zero_rows) == 0 and len(zero_cols) == 0:
            break
        t += 1e-12
        np.fill_diagonal(t, 0.0)
    total = float(row_targets.sum())
    if not np.isclose(total, col_targets.sum(), rtol=1e-8, atol=1e-6):
        raise ValueError("Суммы генерации и привлечения должны совпадать")
    for iteration in range(1, max_iterations + 1):
        row_sums = t.sum(axis=1)
        row_factors = np.divide(row_targets, row_sums, out=np.ones_like(row_targets, dtype=float), where=row_sums > 0)
        t *= row_factors[:, None]
        col_sums = t.sum(axis=0)
        col_factors = np.divide(col_targets, col_sums, out=np.ones_like(col_targets, dtype=float), where=col_sums > 0)
        t *= col_factors[None, :]
        row_error = np.max(np.abs(t.sum(axis=1) - row_targets) / np.maximum(row_targets, 1))
        col_error = np.max(np.abs(t.sum(axis=0) - col_targets) / np.maximum(col_targets, 1))
        error = max(row_error, col_error)
        if error < tolerance:
            return t, iteration, error
    return t, max_iterations, error


def save_outputs(zones, distances, model, balanced, distance_method, k, iterations, error):
    ids = zones["zone_id"].astype(str).tolist()
    pd.DataFrame(distances, index=ids, columns=ids).to_csv(OUT / "distance_matrix_km.csv", encoding="utf-8-sig")
    pd.DataFrame(model, index=ids, columns=ids).to_csv(OUT / "od_before_furness.csv", encoding="utf-8-sig")
    pd.DataFrame(balanced, index=ids, columns=ids).to_csv(OUT / "od_matrix.csv", encoding="utf-8-sig")
    zones.to_csv(OUT / "zone_indicators.csv", index=False, encoding="utf-8-sig")

    # Таблица потоков для QGIS: линия между центроидами, trips — количество поездок.
    rows = []
    for i, zi in zones.iterrows():
        for j, zj in zones.iterrows():
            if i == j:
                continue
            rows.append({"from_id": int(zi.zone_id), "from_name": zi.zone_name,
                         "to_id": int(zj.zone_id), "to_name": zj.zone_name,
                         "trips": float(balanced[i, j]), "distance_km": float(distances[i, j]),
                         "from_lon": float(zi.lon), "from_lat": float(zi.lat),
                         "to_lon": float(zj.lon), "to_lat": float(zj.lat)})
    flows = pd.DataFrame(rows)
    flows.to_csv(OUT / "flows_for_qgis.csv", index=False, encoding="utf-8-sig")
    try:
        import geopandas as gpd
        from shapely.geometry import LineString, Point
        line_gdf = gpd.GeoDataFrame(flows, geometry=[LineString([(r.from_lon, r.from_lat), (r.to_lon, r.to_lat)]) for r in flows.itertuples()], crs="EPSG:4326")
        line_gdf.to_file(OUT / "od_flows.geojson", driver="GeoJSON")
        zone_gdf = gpd.GeoDataFrame(zones.copy(), geometry=[Point(xy) for xy in zip(zones.lon, zones.lat)], crs="EPSG:4326")
        zone_gdf.to_file(OUT / "zone_centroids.geojson", driver="GeoJSON")
    except Exception as exc:
        print(f"GeoJSON не создан ({exc}); CSV для QGIS сохранены.")

    # Рисунок потоков. Для читаемости показываем самые крупные связи.
    fig, ax = plt.subplots(figsize=(11, 9))
    max_flow = flows.trips.max() if len(flows) else 1
    for r in flows.nlargest(min(70, len(flows)), "trips").itertuples():
        width = 0.3 + 3.2 * (r.trips / max_flow)
        ax.annotate("", xy=(r.to_lon, r.to_lat), xytext=(r.from_lon, r.from_lat),
                    arrowprops=dict(arrowstyle="->", lw=width, alpha=0.45, color="tab:blue"))
    ax.scatter(zones.lon, zones.lat, s=35, color="darkred", zorder=3)
    for r in zones.itertuples():
        ax.text(r.lon, r.lat, str(r.zone_id), fontsize=9, ha="left", va="bottom")
    ax.set_title("Модельные корреспонденции между зонами Таллина\nТолщина стрелки пропорциональна числу поездок")
    ax.set_xlabel("Долгота"); ax.set_ylabel("Широта"); ax.grid(alpha=0.25)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(OUT / "od_flows_map.png", dpi=200); plt.close(fig)

    report = [
        "ПРАКТИЧЕСКАЯ РАБОТА №6 — МАТРИЦА КОРРЕСПОНДЕНЦИЙ ТАЛЛИНА",
        "",
        "Метод: гравитационная модель Tij = K * Gi * Aj * exp(-beta * dij), затем балансировка Фернесса.",
        f"Количество зон: {len(zones)}",
        f"Способ расчёта расстояний: {distance_method}",
        f"Параметр beta: {BETA}", f"Начальный коэффициент K: {k:.10g}",
        f"Итераций Фернесса: {iterations}", f"Максимальная относительная невязка: {error:.8g}",
        f"Сумма генерации: {zones.generation.sum():.2f}", f"Сумма привлечения: {zones.attraction.sum():.2f}",
        "",
        "ОГРАНИЧЕНИЯ:",
        "1. Значения population/employed/students в исходном CSV являются демонстрационными, не официальной переписью.",
        "2. Коэффициенты генерации и привлечения условные и не откалиброваны по обследованиям поездок.",
        "3. Если дорожный граф OSM не загрузился, применено приближение расстояния по прямой × 1.25.",
        "4. Полученная OD-матрица является учебной модельной оценкой, а не фактической матрицей пассажиропотоков.",
        "",
        "Основные доноры — зоны с наибольшей суммой по строке OD-матрицы; реципиенты — с наибольшей суммой по столбцу.",
    ]
    row_totals = balanced.sum(axis=1); col_totals = balanced.sum(axis=0)
    donors = zones.assign(outflow=row_totals).nlargest(5, "outflow")[["zone_name", "outflow"]]
    receivers = zones.assign(inflow=col_totals).nlargest(5, "inflow")[["zone_name", "inflow"]]
    report += ["", "ТОП-5 ДОНОРОВ:"] + [f"{r.zone_name}: {r.outflow:.1f}" for r in donors.itertuples()]
    report += ["", "ТОП-5 РЕЦИПИЕНТОВ:"] + [f"{r.zone_name}: {r.inflow:.1f}" for r in receivers.itertuples()]
    (OUT / "calculation_summary.txt").write_text("\n".join(report), encoding="utf-8")


def main():
    print("=" * 64)
    print("ПРАКТИЧЕСКАЯ РАБОТА №6. OD-МАТРИЦА ДЛЯ ТАЛЛИНА")
    print("=" * 64)
    zones = calculate_trip_totals(load_zones())
    print(f"Зон: {len(zones)}")
    distances, distance_method = build_distance_matrix(zones)
    generation = zones.generation.to_numpy(dtype=float)
    attraction = zones.attraction.to_numpy(dtype=float)
    model, k = gravity_seed(generation, attraction, distances, BETA)
    balanced, iterations, error = furness(model, generation, attraction)
    save_outputs(zones, distances, model, balanced, distance_method, k, iterations, error)
    print("\nПроверка баланса:")
    print(f"Сумма строк: {balanced.sum(axis=1).sum():.2f}; генерация: {generation.sum():.2f}")
    print(f"Сумма столбцов: {balanced.sum(axis=0).sum():.2f}; привлечение: {attraction.sum():.2f}")
    print(f"Метод Фернесса: {iterations} итераций, невязка {error:.3g}")
    print(f"\nГотово! Результаты находятся в папке: {OUT}")
    print("Главные файлы: od_matrix.csv, flows_for_qgis.csv, od_flows_map.png, calculation_summary.txt")


if __name__ == "__main__":
    main()

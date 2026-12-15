"""Однополосная кольцевая дорога. Координата и скорость целочисленные."""
import numpy as np
import pandas as pd

L = 100
VMAX = 5
STEP_SECONDS = 3


def step(x, v, p, rng):
    # Номера машин сохраняют циклический порядок даже при переходе через ноль.
    gap = (np.roll(x, -1) - x - 1) % L
    v = np.minimum(v + 1, VMAX)              # 1. Разгон
    v = np.minimum(v, gap)                   # 2. Безопасная дистанция
    v = np.maximum(0, v - (rng.random(len(x)) < p))  # 3. Случайное торможение
    return (x + v) % L, v                    # 4. Одновременное движение


def simulate(n, p, seed, steps):
    if not 1 <= n <= L or not 0 <= p <= 1:
        raise ValueError("Нужно от 1 до 100 машин и p от 0 до 1")
    rng = np.random.default_rng(seed)
    x = np.arange(n) * L // n
    v = np.zeros(n, dtype=int)
    positions = np.empty((steps + 1, n), dtype=int)
    speeds = np.empty_like(positions)
    positions[0], speeds[0] = x, v
    for t in range(1, steps + 1):
        x, v = step(x, v, p, rng)
        positions[t], speeds[t] = x, v
    return positions, speeds


def speed_unit(km):
    return km / L * 3600 / STEP_SECONDS


def experiment(km, p, seed):
    # Более частые точки в области перехода от свободного потока к затору.
    rows = []
    for n in [*range(1, 31), *range(35, L + 1, 5)]:
        k = n / km
        means = []
        for run in range(3):
            _, speeds = simulate(n, p, [seed, n, run], 400)
            means.append(speeds[101:].mean() * speed_unit(km))
        v = np.mean(means)
        rows.append((n, k, v, k * v))
    return pd.DataFrame(rows, columns=["cars", "k", "v", "q"])

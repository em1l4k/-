"""ПР №7. Моделирование транспортного потока в Таллине."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.widgets import Slider, Button

from model import L, VMAX, STEP_SECONDS, simulate, experiment, speed_unit

BASE = Path(__file__).resolve().parent
OUT = BASE / "results"
BLUE, GREEN, RED = "#28549b", "#007e72", "#ce3635"
COLORS = ListedColormap([RED, "#f18c32", "#e7bb46", "#72b89d", GREEN, "#184979"])
NORM = BoundaryNorm(np.arange(-0.5, VMAX + 1), COLORS.N)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlepad": 14,
                     "font.size": 11, "axes.labelcolor": "#334660",
                     "text.color": "#172e49", "axes.edgecolor": "#9caec0"})


def curves(data, model):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    for ax, col, title, unit in zip(axes, ["q", "v"],
            ["Фундаментальная диаграмма", "Средняя скорость потока"],
            ["Интенсивность q, авт/ч", "Скорость v, км/ч"]):
        for frame, color, label in [(data, BLUE, "Условные данные"),
                                    (model, GREEN, "Модель Нагеля — Шрекенберга")]:
            line, = ax.plot(frame.k, frame[col], "o-", color=color, ms=4, lw=2, label=label)
            if col == "q":
                peak = frame.loc[frame.q.idxmax()]
                ax.scatter(peak.k, peak.q, color=color, marker="*", s=230,
                           edgecolor="white", zorder=4)
                print(f"{label} • максимум {peak.q:.1f} авт/ч при {peak.k:.2f} авт/км")
                line.set_label(f"{label}  •  максимум {peak.q:.0f} авт/ч при k = {peak.k:.1f}")
        ax.set(title=title, ylabel=unit, xlabel="Плотность k, авт/км", xlim=(0, 130))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
        ax.grid(alpha=.22)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(OUT / "curves.png", dpi=160)


def dynamics(x, v, p):
    road = np.full((len(x), L), np.nan)
    road[np.arange(len(x))[:, None], x] = v
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[1, 2],
                               layout="constrained")
    a.set_title(f"Состояние полосы каждые 10 шагов   •   {x.shape[1]} машин, p = {p}")
    for ax, matrix in [(a, road[:61:10]), (b, road)]:
        ax.set_facecolor("#edf1f6")
        im = ax.imshow(matrix, cmap=COLORS, norm=NORM, aspect="auto", interpolation="nearest")
        ax.set(xlabel="Номер клетки   →   направление движения", ylabel="Шаг")
    a.set_yticks(range(7), range(0, 61, 10))
    b.set_title("Движение во времени   •   красные клетки — остановки")
    fig.colorbar(im, ax=[a, b], ticks=range(VMAX + 1), label="Скорость, клеток за шаг")
    fig.savefig(OUT / "dynamics.png", dpi=160)


def route_view(route, x, v, km, interactive):
    # Локальные координаты в метрах и положение каждой клетки вдоль ломаной.
    east = (route.lon - route.lon.min()).to_numpy() * 111320 * np.cos(np.radians(route.lat.mean()))
    north = (route.lat - route.lat.min()).to_numpy() * 111320
    distance = np.r_[0, np.cumsum(np.hypot(np.diff(east), np.diff(north)))]
    cells = np.arange(L) * distance[-1] / L
    xy = np.column_stack([np.interp(cells, distance, axis) for axis in (east, north)])
    fig, (ax, chart) = plt.subplots(1, 2, figsize=(11, 6), width_ratios=[.72, 1])
    fig.subplots_adjust(bottom=.24, top=.8, left=.045, right=.97, wspace=.24)
    fig.suptitle(f"Таллин   /   {km*1000:.0f} м   /   {x.shape[1]} машин", fontsize=17, weight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot(east, north, lw=12, color="#dce4ee")
    ax.plot(east, north, "--", lw=1, color="white")
    for name, dx, dy, angle in [("Kanuti", 0, 18, 0), ("Aia", -22, 0, 90),
                                ("Inseneri", 0, -22, 0), ("Mere pst", 25, 0, -69)]:
        idx = route.index[route.street == name]
        ax.text(east[idx].mean()+dx, north[idx].mean()+dy, name,
                rotation=angle, ha="center", va="center")
    ax.margins(.18)
    dots = ax.scatter([], [], c=[], cmap=COLORS, norm=NORM, s=52, edgecolors="white", zorder=3)
    info = ax.text(.5, .5, "", transform=ax.transAxes, ha="center", va="center", linespacing=1.6)
    mean = v.mean(axis=1) * speed_unit(km)
    chart.plot(mean, color=GREEN)
    chart.set(title="Средняя скорость", ylabel="км/ч", xlabel=f"Шаг ({STEP_SECONDS} с)",
              xlim=(0, len(v)-1), ylim=(0, VMAX*speed_unit(km)*1.05))
    chart.grid(alpha=.2)
    cursor = chart.axvline(0, color=RED, linestyle="--")
    fig.text(.5, .879, "Красный — остановка    /    оранжевый — 1 клетка за шаг    /    синий — 5", ha="center")

    def draw(t):
        t = int(t)
        dots.set_offsets(xy[x[t]])
        dots.set_array(v[t])
        cursor.set_xdata([t, t])
        info.set_text(f"Шаг {t}\n{mean[t]:.1f} км/ч\nСтоят: {(v[t] == 0).sum()}")
        fig.canvas.draw_idle()

    draw(10 + np.argmax((v[10:] == 0).sum(axis=1)))
    fig.savefig(OUT / "route.png", dpi=160, bbox_inches="tight")
    if interactive:
        slider = Slider(fig.add_axes([.23, .065, .66, .04]), "Шаг", 0, len(v)-1, valstep=1, valinit=0)
        slider.on_changed(draw)
        button = Button(fig.add_axes([.04, .05, .11, .07]), "Пуск")
        timer = fig.canvas.new_timer(interval=180)
        timer.add_callback(lambda: slider.set_val((slider.val + 1) % len(v)))

        def toggle(event):
            if button.label.get_text() == "Пуск":
                timer.start()
                button.label.set_text("Пауза")
            else:
                timer.stop()
                button.label.set_text("Пуск")
            fig.canvas.draw_idle()

        button.on_clicked(toggle)
        fig.canvas.mpl_connect("close_event", lambda event: timer.stop())
        draw(0)
        plt.show()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cars", type=int, default=20)
    parser.add_argument("--p", type=float, default=.3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-show", action="store_true", help="Сохранить без открытия окон")
    args = parser.parse_args()
    if not (1 <= args.cars <= L and 0 <= args.p <= 1 and args.seed >= 0):
        parser.error("Нужно 1–100 машин, p от 0 до 1 и неотрицательный seed")
    OUT.mkdir(exist_ok=True)
    route = pd.read_csv(BASE / "route.csv")
    km = route.edge_m.sum() / 1000
    data = pd.read_csv(BASE / "data.csv")
    data["q"] = data.k * data.v
    x, v = simulate(args.cars, args.p, args.seed, 150)
    model = experiment(km, args.p, args.seed)
    history = pd.DataFrame({"step": np.arange(len(v)), "seconds": np.arange(len(v))*STEP_SECONDS,
                            "speed_kmh": v.mean(axis=1)*speed_unit(km), "stopped": (v == 0).sum(axis=1)})
    for name, frame in [("reference", data), ("model", model), ("history", history)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.6f")
    print(f"Длина {km*1000:.2f} м • клетка {km*1000/L:.2f} м • плотность {args.cars/km:.2f} авт/км")
    curves(data, model)
    dynamics(x, v, args.p)
    print(f"Файлы сохранены в {OUT}")
    route_view(route, x, v, km, not args.no_show)


if __name__ == "__main__":
    main()

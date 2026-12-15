"""Повторная выгрузка контура из графа ПР №4. Для запуска main.py не нужна."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET

BASE = Path(__file__).resolve().parent
NODES = """309822797 310230383 278373226 278373231 310230386 3134416070
2708942666 2708942668 10581174 4923636375 11358676904 631207205 599737898
4611592105 825151924 3683563561 11784002 825151973 11784007 10271778783 309822797""".split()


def main():
    root = ET.parse(BASE.parent / "tallinn_drive.graphml")
    keys = {k.get("id"): k.get("attr.name") for k in root.findall("{*}key")}

    def attrs(element):
        return {keys[d.get("key")]: d.text for d in element}

    nodes = {n.get("id"): attrs(n) for n in root.findall(".//{*}node")}
    edges = {(e.get("source"), e.get("target")): attrs(e)
             for e in root.findall(".//{*}edge")}
    with (BASE / "route.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["lon", "lat", "street", "edge_m"])
        for a, b in zip(NODES, NODES[1:]):
            edge = edges[a, b]
            points = [(nodes[a]["x"], nodes[a]["y"])]
            if "geometry" in edge:
                coords = edge["geometry"].split("(")[1].rstrip(")")
                points = [xy.split() for xy in coords.split(",")][:-1]
            for i, (x, y) in enumerate(points):
                writer.writerow([x, y, edge["name"], edge["length"] if i == 0 else 0])
        start = nodes[NODES[0]]
        writer.writerow([start["x"], start["y"], "Kanuti", 0])


if __name__ == "__main__":
    main()

"""Training curves on a common axis of real simulator transitions."""

from pathlib import Path


def plot_history(history, trace, evaluations, path: Path):
    episodes = []
    total = 0
    for episode in history:
        total += episode.steps
        episodes.append((total, episode.npv))
    best = [(0, 0.0)]
    for counters, value in trace:
        step = counters["transitions"]
        best.extend([(step, best[-1][1]), (step, value)])
    best.append((total, best[-1][1]))
    policy = [(entry["transitions"], entry["npv_mean"]) for entry in evaluations]
    values = [value for _, value in episodes + best + policy]
    low, high = min(values), max(values)

    def points(series):
        return " ".join(f"{40 + step * 720 / total:.2f},{245 - (value - low) * 190 / (high - low or 1):.2f}"
                        for step, value in series)

    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="300" viewBox="0 0 800 300">'
        '<rect width="800" height="300" fill="white"/>'
        '<text x="40" y="24">VAN por episodio (gris), mejor plan observado (azul), media de la política (verde)</text>'
        f'<text x="40" y="282">Transiciones: {total} · Mín: {low:g} · Máx: {high:g} · Mejor plan: {best[-1][1]:g}</text>'
        f'<polyline points="{points(episodes)}" fill="none" stroke="#bbb"/>'
        f'<polyline points="{points(best)}" fill="none" stroke="#2452ac" stroke-width="2"/>'
        f'<polyline points="{points(policy)}" fill="none" stroke="#087552" stroke-width="2"/>'
        '</svg>\n', encoding="utf-8")

#!/usr/bin/env python3
"""Render two static T41 panels from the verified aggregate JSON only.

No networking, inference, aggregation changes, fabricated values or example
charts. PNG/SVG plus a JSON mapping R1...R7 to source recordings are written.

Usage:
  python plot_t41_results.py --input T41_RESULTADOS_AGREGADOS.json \
      --out-prefix T41_comparacion_temporal
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

COMPARISON = "physical16_minus_fixed48_visual"
VIEWS = ("fixed48", "physical16")
COLORS = {"fixed48": "#315F9B", "physical16": "#19766E"}
SEED_COLORS = ("#6E8AA6", "#987B68", "#779D87", "#8A7AA5")
SEED_MARKERS = ("o", "s", "^", "v")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, "duplicate JSON key: " + str(key))
            value[key] = item
        return value

    def bad_number(value):
        raise ValueError("non-finite JSON constant: " + value)

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=pairs, parse_constant=bad_number)


def number(value, name):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), "invalid number: " + name)
    return float(value)


def close(left, right):
    return math.isclose(float(left), float(right), abs_tol=2e-12, rel_tol=2e-12)


def prepare(data):
    """Validate and select recorded values; do not derive a new interval."""
    require(data.get("status") == "aggregated_verified_artifacts", "input is not a verified T41 aggregate")
    require(data.get("pairs_per_seed") == 119 and data.get("clips_per_seed") == 238,
            "expected the fixed 119-pair / 238-clip DEV panel")
    require(data.get("recording_clusters") == 7, "expected seven recording clusters")
    require(bool(data.get("cross_run_identity")), "aggregate has no common artifact identity")
    seeds = data["seeds"]
    require(isinstance(seeds, list) and seeds and len(seeds) == len(set(seeds))
            and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds), "invalid seed list")
    require(len(seeds) <= len(SEED_COLORS), "this layout supports up to four observed seeds")
    seeds = sorted(seeds)
    bars = {}
    for seed in seeds:
        bars[seed] = {}
        for view in VIEWS:
            for arm, kind in (("visual", "original"), ("nuisance", "zero")):
                report = data["per_seed_reports"][str(seed)][f"{view}:{arm}:{kind}"]
                count = report["counts"]["strict"]
                require(isinstance(count, int) and not isinstance(count, bool) and 0 <= count <= 119,
                        "strict count is not an integer in [0,119]")
                require(report["denominators"]["strict"] == report["pairs"] == 119,
                        "a bar uses another denominator")
                bars[seed][view + ":" + arm] = count

    comparison = data["comparisons"][COMPARISON]
    require(sorted(comparison["seeds"]) == seeds and comparison["recording_clusters"] == 7,
            "comparison seed/recording set differs")
    rows = comparison["by_recording"]
    require(len(rows) == 7, "comparison must contain seven recording rows")
    by_episode = {row["episode"]: row for row in rows}
    require(len(by_episode) == 7 and set(by_episode) == set(data["recordings"]), "recording identities differ")
    recordings = []
    for index, episode in enumerate(sorted(by_episode), 1):
        row = by_episode[episode]
        pairs = row["pairs"]
        require(isinstance(pairs, int) and not isinstance(pairs, bool) and pairs > 0, "invalid recording pair count")
        per_seed = {
            str(seed): number(row["per_seed_rate_differences"][str(seed)]["strict"], "recording seed effect")
            for seed in seeds
        }
        mean = number(row["mean_seed_rate_differences"]["strict"], "mean recording effect")
        require(close(mean, np.mean(list(per_seed.values()))), "recording mean differs from seed effects")
        recordings.append({"alias": f"R{index}", "episode": episode, "pairs": pairs,
                           "mean_rate_difference": mean, "per_seed_rate_differences": per_seed})
    require(sum(r["pairs"] for r in recordings) == 119, "recording pair counts do not sum to 119")
    metric = comparison["joint_metrics"]["strict"]
    macro = number(metric["mean_macro_recording_rate_difference"], "macro effect")
    require(close(macro, np.mean([r["mean_rate_difference"] for r in recordings])),
            "macro effect differs from equal-weight recording mean")
    interval = metric["recording_bootstrap_95"]
    require(isinstance(interval, list) and len(interval) == 2, "missing two-endpoint macro bootstrap interval")
    interval = [number(v, "bootstrap endpoint") for v in interval]
    require(interval[0] <= interval[1], "bootstrap endpoints are reversed")
    macro_by_seed = {}
    for seed in seeds:
        ss = comparison["per_seed"][str(seed)]["metrics"]["strict"]
        recorded = number(ss["macro_recording_rate_difference"], "seed macro effect")
        require(close(recorded, np.mean([r["per_seed_rate_differences"][str(seed)] for r in recordings])),
                "seed macro effect differs from recording effects")
        count_delta = bars[seed]["physical16:visual"] - bars[seed]["fixed48:visual"]
        require(ss["count_difference"] == count_delta, "comparison count difference differs from bar counts")
        weighted = sum(r["pairs"] * r["per_seed_rate_differences"][str(seed)] for r in recordings)
        require(close(weighted, count_delta), "recording effects differ from observed count change")
        macro_by_seed[str(seed)] = recorded
    return {"seeds": seeds, "bars": bars, "recordings": recordings,
            "macro": macro, "macro_by_seed": macro_by_seed, "macro_interval": interval,
            "bootstrap_draws": comparison["bootstrap_draws"], "bootstrap_seed": comparison["bootstrap_seed"]}


def render(input_path, out_prefix, dpi=220):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    input_path, out_prefix = Path(input_path).resolve(), Path(out_prefix).resolve()
    data = load(input_path)
    values = prepare(data)
    png = Path(str(out_prefix) + ".png")
    svg = Path(str(out_prefix) + ".svg")
    mapping_path = Path(str(out_prefix) + "_grabaciones.json")
    require(input_path not in (png, svg, mapping_path), "output would overwrite the source aggregate")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 12,
        "axes.labelsize": 10, "axes.edgecolor": "#B9C1C9", "axes.linewidth": .8,
        "xtick.color": "#364152", "ytick.color": "#364152", "text.color": "#202B3A",
        "axes.labelcolor": "#364152", "figure.facecolor": "white", "axes.facecolor": "white",
        "svg.fonttype": "none", "svg.hashsalt": "T41_verified_temporal_comparison_v1",
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(14.8, 8.1))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15), left=.065, right=.975,
                           top=.79, bottom=.275, wspace=.32)
    ax1, ax2 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    fig.suptitle("T41 · 48 cuadros frente a 16 Hz", x=.065, y=.955, ha="left",
                 fontsize=19, fontweight="semibold")
    fig.text(.065, .91, "Comparación temporal sobre los mismos clips y condiciones de ajuste",
             fontsize=11, color="#596574")

    positions = np.arange(len(values["seeds"]))
    width = .18
    conditions = [
        ("fixed48", "visual", "48 cuadros · visual"),
        ("physical16", "visual", "16 Hz · visual"),
        ("fixed48", "nuisance", "48 cuadros · control entrenado"),
        ("physical16", "nuisance", "16 Hz · control entrenado"),
    ]
    highest = 0
    for ci, (view, arm, label) in enumerate(conditions):
        counts = [values["bars"][seed][view + ":" + arm] for seed in values["seeds"]]
        highest = max(highest, max(counts))
        nuisance = arm == "nuisance"
        bars = ax1.bar(positions + (ci - 1.5) * width, counts, width=width * .91,
                       color="white" if nuisance else COLORS[view], edgecolor=COLORS[view],
                       linewidth=1.2, hatch="///" if nuisance else None, label=label, zorder=3)
        for bar, count in zip(bars, counts):
            ax1.annotate(f"{count}/119", (bar.get_x() + bar.get_width() / 2, count),
                         xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                         fontsize=8.2, color="#263242")
    ax1.set_xticks(positions, [f"Semilla {seed}" for seed in values["seeds"]])
    ax1.tick_params(axis="x", length=0, pad=10)
    ax1.set_ylim(0, max(15, math.ceil((highest + 8) / 10) * 10))
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax1.set_ylabel("Pares con acierto estricto")
    ax1.set_title("A. Aciertos estrictos por semilla", loc="left", pad=30, fontweight="semibold")
    ax1.text(0, 1.035, "119 pares por condición", transform=ax1.transAxes,
             fontsize=9.5, color="#596574")
    ax1.grid(axis="y", color="#E4E8EC", linewidth=.8, zorder=0)
    ax1.legend(loc="upper left", bbox_to_anchor=(-.02, -.155), ncol=2, frameon=False,
               fontsize=8.4, handlelength=1.5, columnspacing=1.1, labelspacing=.8)

    rows = values["recordings"]
    y = np.arange(len(rows), dtype=float)
    macro_y = len(rows) + 1.05
    offsets = np.linspace(-.14, .14, len(values["seeds"])) if len(values["seeds"]) > 1 else [0]
    seed_handles = []
    extrema = [0, *[100 * v for v in values["macro_interval"]]]
    for si, (seed, offset) in enumerate(zip(values["seeds"], offsets)):
        xx = np.array([100 * r["per_seed_rate_differences"][str(seed)] for r in rows])
        extrema.extend(xx.tolist())
        color, marker = SEED_COLORS[si], SEED_MARKERS[si]
        ax2.scatter(xx, y + offset, s=38, marker=marker, facecolors="white",
                    edgecolors=color, linewidths=1.4, zorder=4)
        seed_macro = 100 * values["macro_by_seed"][str(seed)]
        extrema.append(seed_macro)
        ax2.scatter([seed_macro], [macro_y + offset], s=38, marker=marker,
                    facecolors="white", edgecolors=color, linewidths=1.4, zorder=4)
        seed_handles.append(Line2D([], [], marker=marker, color=color, markerfacecolor="white",
                                   markersize=5.5, linewidth=0, label=f"Semilla {seed}"))
    means = np.array([100 * r["mean_rate_difference"] for r in rows])
    ax2.scatter(means, y, s=30, marker="D", color="#253243", zorder=5)
    macro, lo, hi = 100 * values["macro"], *[100 * v for v in values["macro_interval"]]
    extrema.append(macro)
    ax2.hlines(macro_y, lo, hi, color="#253243", linewidth=2.1, zorder=3)
    ax2.vlines([lo, hi], macro_y - .12, macro_y + .12, color="#253243", linewidth=1.4, zorder=3)
    ax2.scatter([macro], [macro_y], s=51, marker="D", color="#253243", zorder=6)
    bound = max(5.0, max(abs(v) for v in extrema) * 1.19)
    ax2.set_xlim(-bound, bound)
    ax2.axvline(0, color="#A8B1BB", linestyle=(0, (4, 3)), linewidth=.9, zorder=1)
    ax2.axhline(len(rows) - .28, color="#D9DFE5", linewidth=.8, zorder=0)
    ax2.set_yticks([*y, macro_y],
                  [f"{r['alias']} · {r['pairs']} pares" for r in rows] + ["Media macro\n7 grabaciones"])
    ax2.set_ylim(macro_y + .72, -.65)
    ax2.tick_params(axis="y", length=0, pad=8, labelsize=9)
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax2.set_xlabel("16 Hz − 48 cuadros (puntos porcentuales)", labelpad=10)
    ax2.set_title("B. Cambio por grabación", loc="left", pad=30, fontweight="semibold")
    ax2.text(0, 1.035, "Acierto estricto · media de semillas en rombos", transform=ax2.transAxes,
             fontsize=9.5, color="#596574")
    ax2.grid(axis="x", color="#ECEDF0", linewidth=.7, zorder=0)
    mean_handle = Line2D([], [], marker="D", color="#253243", markersize=5.5,
                         linewidth=0, label="Media de semillas")
    ax2.legend(handles=seed_handles + [mean_handle], loc="upper left", bbox_to_anchor=(-.02, -.16),
               ncol=min(3, len(seed_handles) + 1), frameon=False, fontsize=8.5,
               handlelength=1.0, columnspacing=1.2)
    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(.065, .155, "Control entrenado: conserva duración y visibilidad, con coordenadas anuladas.",
             fontsize=9.2, color="#4C596A")
    fig.text(.065, .116,
             "Media macro: mismo peso por grabación. La barra muestra su intervalo descriptivo del 95% por bootstrap de grabaciones.",
             fontsize=9.2, color="#4C596A")
    fig.text(.065, .068,
             "DEV reutilizado: 119 pares (238 clips) de 7 grabaciones. Estos resultados no validan traducción ni comprensión semántica.",
             fontsize=9.2, color="#303D4F")

    description = ("T41: conteos estrictos y diferencias por grabación, desde el agregado verificado. "
                   "Intervalo descriptivo del 95% de la media macro, condicionado a las semillas observadas. "
                   "DEV reutilizado; no es una validación de traducción.")
    fig.savefig(png, dpi=dpi, metadata={"Title": "T41 · comparación temporal", "Description": description},
                facecolor="white")
    fig.savefig(svg, metadata={"Title": "T41 · comparación temporal", "Description": description,
                              "Creator": "plot_t41_results.py", "Date": None}, facecolor="white")
    plt.close(fig)
    mapping = {
        "schema_version": 1, "source_aggregate": str(input_path), "source_sha256": digest(input_path),
        "plot_script_sha256": digest(__file__), "comparison": COMPARISON,
        "scope": "Visualización de resultados agregados verificados; no nueva adquisición, inferencia ni prueba lingüística.",
        "seeds": values["seeds"], "recording_mapping": [
            {"alias": r["alias"], "recording_id": r["episode"], "pairs": r["pairs"], "clips": 2 * r["pairs"],
             "mean_seed_strict_difference_pp": 100 * r["mean_rate_difference"],
             "per_seed_strict_difference_pp": {seed: 100 * v for seed, v in r["per_seed_rate_differences"].items()}}
            for r in rows],
        "macro": {
            "estimand": "Promedio de diferencias de tasas estrictas por grabación, primero promediando las semillas dentro de cada grabación.",
            "mean_difference_pp": macro, "descriptive_recording_bootstrap_95_pp": [lo, hi],
            "bootstrap_draws": values["bootstrap_draws"], "bootstrap_seed": values["bootstrap_seed"],
            "interval_is_for": "media macro por grabación; no para la tasa micro",
        },
        "outputs": {"png": str(png), "svg": str(svg)},
        "limitations": [
            "Los siete grupos son las grabaciones DEV reutilizadas; las semillas no añaden ejemplos lingüísticos independientes.",
            "El intervalo es descriptivo y condicionado a las semillas observadas; no se dibujan intervalos individuales inventados para cada grabación.",
            "Los controles son modelos entrenados sin coordenadas, no la intervención cero sobre el mismo modelo visual.",
            "Los conteos y el contraste no acreditan traducción ni comprensión semántica.",
        ],
    }
    mapping_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"png": str(png), "svg": str(svg), "recording_mapping": str(mapping_path),
            "source_sha256": digest(input_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="T41_RESULTADOS_AGREGADOS.json verified aggregate")
    parser.add_argument("--out-prefix", required=True, type=Path, help="Prefix for .png, .svg and _grabaciones.json")
    parser.add_argument("--dpi", type=int, default=220, help="PNG resolution, default 220 dpi")
    args = parser.parse_args()
    require(72 <= args.dpi <= 600, "PNG dpi must be between 72 and 600")
    print(json.dumps(render(args.input, args.out_prefix, args.dpi), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"status": "failed", "error": type(exc).__name__ + ": " + str(exc)}), file=sys.stderr)
        sys.exit(1)

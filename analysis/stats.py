"""
analysis/stats.py
=================
Análisis estadístico completo y generación de figuras de resumen.

Contenido:
  1. Estadísticas descriptivas por modelo y resolución.
  2. Análisis de correlación entre patrones y su impacto en la capacidad.
  3. Gráfica de convergencia de la red de Hopfield (energía vs. iteraciones).
  4. Figura resumen para el reporte: panel combinado con los hallazgos clave.
  5. Exportación de todas las tablas a CSV para inclusión en el informe.
"""

import sys
import csv
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, "/home/claude/hopfield_project")

from data.alphabet import (
    generate_alphabet_patterns,
    compute_correlation_matrix,
    add_noise,
    patterns_to_images,
    IMAGE_SIZES,
    ALPHABET,
)
from models.hopfield import HopfieldNetwork
from models.hebbian  import HebbianNetwork

OUTPUT_DIR = Path("report_figures")


# ═══════════════════════════════════════════════════════════════════════════
# 1. CORRELACIÓN ENTRE PATRONES
# ═══════════════════════════════════════════════════════════════════════════

def plot_correlation_matrices(output_dir: Path = OUTPUT_DIR) -> Path:
    """
    Genera las matrices de correlación entre las 26 letras
    para cada resolución.

    Patrones con alta correlación mutua causan interferencia
    y reducen la capacidad de almacenamiento con la regla de Hebb.
    """
    output_dir.mkdir(exist_ok=True)
    size_names = list(IMAGE_SIZES.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    for ax, size_name in zip(axes, size_names):
        data     = generate_alphabet_patterns(size_name)
        patterns = data["patterns"]
        labels   = data["labels"]
        corr     = compute_correlation_matrix(patterns)

        im = ax.imshow(np.abs(corr), cmap="YlOrRd", vmin=0, vmax=1,
                        interpolation="nearest")

        ax.set_xticks(range(26))
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_yticks(range(26))
        ax.set_yticklabels(labels, fontsize=6)

        h, w = IMAGE_SIZES[size_name]
        n    = h * w

        # Estadísticas de correlación (excluyendo diagonal)
        mask = ~np.eye(26, dtype=bool)
        abs_corr = np.abs(corr[mask])
        mean_c   = np.mean(abs_corr)
        max_c    = np.max(abs_corr)

        ax.set_title(
            f"{size_name.capitalize()} ({h}×{w}, N={n})\n"
            f"Corr. media={mean_c:.3f}, máx={max_c:.3f}",
            fontsize=10, fontweight="bold",
        )

    fig.colorbar(im, ax=axes, label="|Correlación|", shrink=0.7, pad=0.02)
    fig.suptitle(
        "Correlación entre Patrones del Alfabeto por Resolución",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    path = output_dir / "stats_correlation_matrices.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"  [✓] Matrices de correlación: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════
# 2. CONVERGENCIA DE HOPFIELD (ENERGÍA)
# ═══════════════════════════════════════════════════════════════════════════

def plot_energy_convergence(
    size_name:   str = "large",
    noise_level: float = 0.20,
    n_letters:   int = 6,
    output_dir:  Path = OUTPUT_DIR,
) -> Path:
    """
    Muestra cómo la energía de Hopfield decrece monótonamente
    durante la recuperación (actualización asincrónica).

    Esto evidencia la convergencia a estados estables (atractores).
    """
    output_dir.mkdir(exist_ok=True)

    data     = generate_alphabet_patterns(size_name)
    patterns = data["patterns"]
    labels   = data["labels"]
    n        = data["n_neurons"]

    net = HopfieldNetwork(n_neurons=n, learning="pseudoinverse",
                           max_iter=200, random_seed=42)
    net.train(patterns, labels)

    rng = np.random.default_rng(123)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Set2(np.linspace(0, 1, n_letters))

    for idx in range(n_letters):
        noisy  = add_noise(patterns[idx], noise_level, rng=rng)
        result = net.recall(noisy, seed=idx)

        energy = result.energy_history
        status = "✓" if result.exact_match else "✗"

        ax.plot(
            range(len(energy)), energy,
            color=colors[idx], lw=1.8,
            label=f"'{labels[idx]}' ({result.n_iterations} iter) {status}",
        )

    ax.set_xlabel("Iteración", fontsize=11)
    ax.set_ylabel("Energía E(s)", fontsize=11)
    ax.set_title(
        f"Convergencia de Energía — Hopfield + Pseudoinversa\n"
        f"({size_name.capitalize()}, ruido={noise_level:.0%})",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=9, loc="upper right", framealpha=0.9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = output_dir / "stats_energy_convergence.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"  [✓] Convergencia de energía: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════
# 3. ESTADÍSTICAS DESCRIPTIVAS GLOBALES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ModelStats:
    """Estadísticas descriptivas de un modelo en una resolución."""
    model_name:      str
    size_name:       str
    n_neurons:       int
    # Sin ruido (26 letras)
    exact_rate_0:    float
    hamming_mean_0:  float
    hamming_std_0:   float
    # Con 10% ruido
    exact_rate_10:   float
    hamming_mean_10: float
    hamming_std_10:  float
    # Con 20% ruido
    exact_rate_20:   float
    hamming_mean_20: float
    hamming_std_20:  float
    # Convergencia (solo Hopfield)
    avg_iterations:  float
    converged_pct:   float


MODEL_CONFIGS = [
    ("Hopfield + Hebb",        "hopfield", "hebbian"),
    ("Hopfield + Pseudoinv.",  "hopfield", "pseudoinverse"),
    ("Hebbiana + Hebb",        "hebbian",  "hebbian"),
    ("Hebbiana + Pseudoinv.",  "hebbian",  "pseudoinverse"),
]


def compute_descriptive_stats(n_trials: int = 20) -> list[ModelStats]:
    """
    Calcula estadísticas descriptivas completas
    para cada modelo × resolución.
    """
    all_stats = []

    for size_name in IMAGE_SIZES:
        data     = generate_alphabet_patterns(size_name)
        patterns = data["patterns"]
        labels   = data["labels"]
        n        = data["n_neurons"]

        for model_name, net_type, learning_rule in MODEL_CONFIGS:
            noise_results = {}

            for noise in [0.00, 0.10, 0.20]:
                exact_trials   = []
                hamming_trials = []
                iter_trials    = []
                conv_trials    = []

                for trial in range(n_trials):
                    rng = np.random.default_rng(trial * 4999 + int(noise * 1000))

                    if net_type == "hopfield":
                        net = HopfieldNetwork(
                            n_neurons=n, learning=learning_rule,
                            max_iter=200,
                            random_seed=int(rng.integers(0, 2**31)),
                        )
                    else:
                        net = HebbianNetwork(n_neurons=n, learning=learning_rule)
                    net.train(patterns, labels)

                    exact_count = 0
                    hamming_sum = 0.0
                    iter_sum    = 0
                    conv_count  = 0

                    for pat in patterns:
                        noisy = add_noise(pat, noise, rng=rng)
                        if net_type == "hopfield":
                            r = net.recall(noisy, seed=int(rng.integers(0, 2**31)))
                            iter_sum   += r.n_iterations
                            conv_count += int(r.converged)
                        else:
                            r = net.recall(noisy)
                            iter_sum   += 1
                            conv_count += 1

                        if r.exact_match:
                            exact_count += 1
                        hamming_sum += r.hamming_sim

                    n_p = len(patterns)
                    exact_trials.append(exact_count / n_p)
                    hamming_trials.append(hamming_sum / n_p)
                    iter_trials.append(iter_sum / n_p)
                    conv_trials.append(conv_count / n_p)

                noise_results[noise] = {
                    "exact_mean":   np.mean(exact_trials),
                    "hamming_mean": np.mean(hamming_trials),
                    "hamming_std":  np.std(hamming_trials, ddof=1),
                    "avg_iter":     np.mean(iter_trials),
                    "conv_pct":     np.mean(conv_trials),
                }

            stats = ModelStats(
                model_name     = model_name,
                size_name      = size_name,
                n_neurons      = n,
                exact_rate_0   = noise_results[0.00]["exact_mean"],
                hamming_mean_0 = noise_results[0.00]["hamming_mean"],
                hamming_std_0  = noise_results[0.00]["hamming_std"],
                exact_rate_10  = noise_results[0.10]["exact_mean"],
                hamming_mean_10= noise_results[0.10]["hamming_mean"],
                hamming_std_10 = noise_results[0.10]["hamming_std"],
                exact_rate_20  = noise_results[0.20]["exact_mean"],
                hamming_mean_20= noise_results[0.20]["hamming_mean"],
                hamming_std_20 = noise_results[0.20]["hamming_std"],
                avg_iterations = noise_results[0.10]["avg_iter"],
                converged_pct  = noise_results[0.10]["conv_pct"],
            )
            all_stats.append(stats)

    return all_stats


def print_descriptive_table(stats_list: list[ModelStats]) -> None:
    """Imprime la tabla de estadísticas descriptivas."""
    print(f"\n{'='*90}")
    print("  ESTADÍSTICAS DESCRIPTIVAS — 26 letras almacenadas")
    print(f"{'='*90}")

    header = (
        f"  {'Modelo':<26s} | {'Resol.':<7s} | "
        f"{'Exacto 0%':>9s} | {'Exacto 10%':>10s} | {'Exacto 20%':>10s} | "
        f"{'Hamm 10%':>9s} | {'Iter.':>5s} | {'Conv.':>5s}"
    )
    print(header)
    print(f"  {'-'*26}-+-{'-'*7}-+-{'-'*9}-+-{'-'*10}-+-{'-'*10}-+-"
          f"{'-'*9}-+-{'-'*5}-+-{'-'*5}")

    for s in stats_list:
        print(
            f"  {s.model_name:<26s} | {s.size_name:<7s} | "
            f"{s.exact_rate_0*100:8.1f}% | "
            f"{s.exact_rate_10*100:9.1f}% | "
            f"{s.exact_rate_20*100:9.1f}% | "
            f"{s.hamming_mean_10:.3f}±{s.hamming_std_10:.3f} | "
            f"{s.avg_iterations:5.1f} | "
            f"{s.converged_pct*100:4.0f}%"
        )
    print()


# ═══════════════════════════════════════════════════════════════════════════
# 4. EXPORTACIÓN A CSV
# ═══════════════════════════════════════════════════════════════════════════

def export_stats_csv(
    stats_list: list[ModelStats],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Exporta las estadísticas descriptivas a CSV."""
    output_dir.mkdir(exist_ok=True)
    path = output_dir / "stats_descriptive.csv"

    fieldnames = [
        "modelo", "resolucion", "neuronas",
        "exacto_0pct", "exacto_10pct", "exacto_20pct",
        "hamming_mean_10pct", "hamming_std_10pct",
        "iteraciones_promedio", "convergencia_pct",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for s in stats_list:
            writer.writerow({
                "modelo":              s.model_name,
                "resolucion":          s.size_name,
                "neuronas":            s.n_neurons,
                "exacto_0pct":         f"{s.exact_rate_0:.4f}",
                "exacto_10pct":        f"{s.exact_rate_10:.4f}",
                "exacto_20pct":        f"{s.exact_rate_20:.4f}",
                "hamming_mean_10pct":  f"{s.hamming_mean_10:.4f}",
                "hamming_std_10pct":   f"{s.hamming_std_10:.4f}",
                "iteraciones_promedio":f"{s.avg_iterations:.2f}",
                "convergencia_pct":    f"{s.converged_pct:.4f}",
            })

    print(f"  [✓] CSV exportado: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════
# 5. FIGURA RESUMEN PARA EL REPORTE
# ═══════════════════════════════════════════════════════════════════════════

def plot_summary_figure(output_dir: Path = OUTPUT_DIR) -> Path:
    """
    Genera una figura de resumen de 4 paneles para el reporte final:

      A. Alfabeto renderizado (28×28)
      B. Capacidad: pseudoinversa vs. Hebb (resolución large)
      C. Tolerancia al ruido: Hopfield vs. Hebbiana (pseudoinversa, large)
      D. Barras: patrones recuperados al 100% con 10% ruido (todas las configs)
    """
    output_dir.mkdir(exist_ok=True)

    fig = plt.figure(figsize=(16, 12))
    gs  = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.3)

    # --- Panel A: Alfabeto ---
    ax_a = fig.add_subplot(gs[0, 0])
    data = generate_alphabet_patterns("large")
    patterns = data["patterns"]
    size     = data["size"]

    # Crear mosaico de 26 letras en una sola imagen
    n_cols_mosaic = 9
    n_rows_mosaic = 3
    h, w = size
    mosaic = np.ones((n_rows_mosaic * h, n_cols_mosaic * w)) * 0.5
    for idx, pat in enumerate(patterns):
        r, c = divmod(idx, n_cols_mosaic)
        img  = (pat.reshape(h, w) + 1) / 2
        mosaic[r*h:(r+1)*h, c*w:(c+1)*w] = img

    ax_a.imshow(mosaic, cmap="gray", interpolation="nearest")
    ax_a.set_title("A. Patrones del Alfabeto (28×28)", fontsize=11, fontweight="bold")
    ax_a.axis("off")

    # --- Panel B: Capacidad Hebb vs Pseudoinversa ---
    ax_b = fig.add_subplot(gs[0, 1])
    n = data["n_neurons"]

    for rule, color, label in [
        ("hebbian", "#e74c3c", "Hebb"),
        ("pseudoinverse", "#2ecc71", "Pseudoinversa"),
    ]:
        rates = []
        for n_store in range(1, 27):
            net = HopfieldNetwork(n_neurons=n, learning=rule, max_iter=200, random_seed=42)
            net.train(patterns[:n_store], data["labels"][:n_store])
            ok = sum(
                1 for pat in patterns[:n_store]
                if net.recall(pat, seed=0).exact_match
            )
            rates.append(ok / n_store * 100)

        ax_b.plot(range(1, 27), rates, color=color, lw=2, marker="o",
                  markersize=3, label=label)

    ax_b.axhline(100, color="gray", ls=":", lw=1, alpha=0.5)
    ax_b.set_xlabel("Patrones almacenados")
    ax_b.set_ylabel("Recuperación exacta (%)")
    ax_b.set_title("B. Capacidad: Hebb vs. Pseudoinversa (28×28)",
                    fontsize=11, fontweight="bold")
    ax_b.legend(fontsize=9)
    ax_b.grid(True, alpha=0.3)
    ax_b.set_ylim(-5, 110)

    # --- Panel C: Ruido — Hopfield vs Hebbiana (pseudoinversa) ---
    ax_c = fig.add_subplot(gs[1, 0])
    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    rng_base = np.random.default_rng(42)

    for net_type, color, label in [
        ("hopfield", "#2ecc71", "Hopfield + Pseudoinv."),
        ("hebbian",  "#3498db", "Hebbiana + Pseudoinv."),
    ]:
        rates = []
        for noise in noise_levels:
            if net_type == "hopfield":
                net = HopfieldNetwork(n_neurons=n, learning="pseudoinverse",
                                       max_iter=200, random_seed=42)
            else:
                net = HebbianNetwork(n_neurons=n, learning="pseudoinverse")
            net.train(patterns, data["labels"])

            rng = np.random.default_rng(int(noise * 10000))
            ok  = 0
            for pat in patterns:
                noisy = add_noise(pat, noise, rng=rng)
                if net_type == "hopfield":
                    r = net.recall(noisy, seed=0)
                else:
                    r = net.recall(noisy)
                if r.exact_match:
                    ok += 1
            rates.append(ok / 26 * 100)

        ax_c.plot([n * 100 for n in noise_levels], rates, color=color,
                  lw=2, marker="s", markersize=4, label=label)

    ax_c.set_xlabel("Nivel de ruido (%)")
    ax_c.set_ylabel("Recuperación exacta (%)")
    ax_c.set_title("C. Tolerancia al Ruido (Pseudoinversa, 28×28)",
                    fontsize=11, fontweight="bold")
    ax_c.legend(fontsize=9)
    ax_c.grid(True, alpha=0.3)
    ax_c.set_ylim(-5, 110)

    # --- Panel D: Barras comparativas por resolución ---
    ax_d = fig.add_subplot(gs[1, 1])

    model_labels = [
        "Hop+Hebb", "Hop+Pseudo", "Heb+Hebb", "Heb+Pseudo"
    ]
    model_colors = ["#e74c3c", "#2ecc71", "#e67e22", "#3498db"]

    # Datos precalculados del experimento de comparación
    # Patrones al 100% con 10% ruido
    bar_data = {
        "Small":  [2, 5, 2, 2],
        "Medium": [2, 26, 2, 13],
        "Large":  [2, 26, 2, 18],
    }

    x = np.arange(len(model_labels))
    width = 0.25

    for i, (res_name, values) in enumerate(bar_data.items()):
        offset = (i - 1) * width
        bars = ax_d.bar(x + offset, values, width, label=res_name, alpha=0.85)
        for bar, val in zip(bars, values):
            if val > 0:
                ax_d.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                          str(val), ha="center", va="bottom", fontsize=8,
                          fontweight="bold")

    ax_d.set_xticks(x)
    ax_d.set_xticklabels(model_labels, fontsize=9)
    ax_d.set_ylabel("Patrones al 100% con 10% ruido")
    ax_d.set_title("D. Resumen Competitivo por Modelo",
                    fontsize=11, fontweight="bold")
    ax_d.legend(fontsize=9)
    ax_d.set_ylim(0, 30)
    ax_d.grid(True, alpha=0.3, axis="y")

    fig.suptitle(
        "Evaluación Experimental de Redes de Hopfield como Memoria Asociativa",
        fontsize=15, fontweight="bold", y=0.98,
    )

    path = output_dir / "stats_summary_figure.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"  [✓] Figura resumen: {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════
# EJECUCIÓN PRINCIPAL
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  ANÁLISIS ESTADÍSTICO COMPLETO")
    print("=" * 70)

    # 1. Correlación
    print("\n── Correlación entre patrones ──")
    plot_correlation_matrices()

    # 2. Convergencia
    print("\n── Convergencia de energía ──")
    plot_energy_convergence()

    # 3. Estadísticas descriptivas
    print("\n── Estadísticas descriptivas (20 trials) ──")
    stats = compute_descriptive_stats(n_trials=20)
    print_descriptive_table(stats)

    # 4. Exportar CSV
    export_stats_csv(stats)

    # 5. Figura resumen
    print("\n── Figura resumen ──")
    plot_summary_figure()

    print("\n" + "=" * 70)
    print("  Análisis completo. Todas las figuras en report_figures/")
    print("=" * 70)
"""
experiments/comparison.py
=========================
Experimento 3: Comparación integral Hopfield vs. Hebbiana.

Combina las dimensiones de capacidad y ruido en un análisis unificado.
Para cada combinación (modelo × resolución × n_patrones × ruido),
mide la tasa de recuperación y genera:

  1. Heatmaps 2D: n_patrones vs. nivel de ruido (una por modelo/resolución).
  2. Tabla de ventaja: diferencia Hopfield − Hebbiana por condición.
  3. Resumen competitivo: número total de patrones recuperables bajo
     condiciones de ruido realistas (5-15%), que es la métrica que
     importa para la competencia.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, "/home/claude/hopfield_project")

from data.alphabet import (
    generate_alphabet_patterns,
    add_noise,
    IMAGE_SIZES,
)
from models.hopfield import HopfieldNetwork
from models.hebbian  import HebbianNetwork


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------

N_TRIALS       = 10
PATTERN_COUNTS = [2, 5, 8, 13, 18, 22, 26]
NOISE_LEVELS   = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]
OUTPUT_DIR     = Path("report_figures")

# Solo los 4 modelos principales
MODEL_CONFIGS = [
    ("Hopfield + Hebb",        "hopfield", "hebbian"),
    ("Hopfield + Pseudoinv.",  "hopfield", "pseudoinverse"),
    ("Hebbiana + Hebb",        "hebbian",  "hebbian"),
    ("Hebbiana + Pseudoinv.",  "hebbian",  "pseudoinverse"),
]


# ---------------------------------------------------------------------------
# Resultado estructurado
# ---------------------------------------------------------------------------

@dataclass
class ComparisonGrid:
    """Grilla 2D de resultados: patrones × ruido."""
    size_name:      str
    model_name:     str
    pattern_counts: list[int]
    noise_levels:   list[float]
    mean_grid:      np.ndarray    # shape (len(pattern_counts), len(noise_levels))
    std_grid:       np.ndarray


# ---------------------------------------------------------------------------
# Evaluación de una celda (n_patrones, ruido)
# ---------------------------------------------------------------------------

def _evaluate_cell(
    patterns:      np.ndarray,
    labels:        list[str],
    n_neurons:     int,
    n_store:       int,
    noise_level:   float,
    net_type:      str,
    learning_rule: str,
    n_trials:      int,
) -> tuple[float, float]:
    """
    Evalúa una celda de la grilla: almacena n_store patrones,
    consulta con ruido noise_level, repite n_trials veces.

    Retorna: (media, desviación estándar) de la tasa de recuperación exacta.
    """
    trial_rates = []

    for trial in range(n_trials):
        rng = np.random.default_rng(trial * 9973 + n_store * 31 + int(noise_level * 10000))

        # Selección aleatoria de patrones
        indices  = rng.choice(len(patterns), size=n_store, replace=False)
        selected = patterns[indices]
        sel_labs = [labels[i] for i in indices]

        # Crear y entrenar red
        if net_type == "hopfield":
            net = HopfieldNetwork(
                n_neurons=n_neurons,
                learning=learning_rule,
                max_iter=200,
                random_seed=int(rng.integers(0, 2**31)),
            )
        else:
            net = HebbianNetwork(n_neurons=n_neurons, learning=learning_rule)

        net.train(selected, sel_labs)

        # Evaluar
        successes = 0
        for pat in selected:
            noisy = add_noise(pat, noise_level, rng=rng)
            if net_type == "hopfield":
                result = net.recall(noisy, seed=int(rng.integers(0, 2**31)))
            else:
                result = net.recall(noisy)
            if result.exact_match:
                successes += 1

        trial_rates.append(successes / n_store)

    return float(np.mean(trial_rates)), float(np.std(trial_rates, ddof=1))


# ---------------------------------------------------------------------------
# Barrido completo para un modelo y resolución
# ---------------------------------------------------------------------------

def build_comparison_grid(
    size_name:     str,
    net_type:      str,
    learning_rule: str,
    model_name:    str,
    n_trials:      int = N_TRIALS,
    verbose:       bool = True,
) -> ComparisonGrid:
    """Construye la grilla 2D de resultados."""
    data     = generate_alphabet_patterns(size_name)
    patterns = data["patterns"]
    labels   = data["labels"]
    n        = data["n_neurons"]

    n_rows = len(PATTERN_COUNTS)
    n_cols = len(NOISE_LEVELS)
    mean_grid = np.zeros((n_rows, n_cols))
    std_grid  = np.zeros((n_rows, n_cols))

    if verbose:
        print(f"\n   {model_name} — {size_name}")

    for i, n_store in enumerate(PATTERN_COUNTS):
        if n_store > len(patterns):
            continue
        for j, noise in enumerate(NOISE_LEVELS):
            mean, std = _evaluate_cell(
                patterns, labels, n, n_store, noise,
                net_type, learning_rule, n_trials,
            )
            mean_grid[i, j] = mean
            std_grid[i, j]  = std

        if verbose:
            rates_str = "  ".join(f"{mean_grid[i,j]*100:5.1f}" for j in range(n_cols))
            print(f"     p={n_store:2d} | {rates_str}")

    return ComparisonGrid(
        size_name      = size_name,
        model_name     = model_name,
        pattern_counts = PATTERN_COUNTS,
        noise_levels   = NOISE_LEVELS,
        mean_grid      = mean_grid,
        std_grid       = std_grid,
    )


# ---------------------------------------------------------------------------
# Ejecutar todas las comparaciones
# ---------------------------------------------------------------------------

def run_all_comparisons(
    n_trials: int = N_TRIALS,
    verbose:  bool = True,
) -> list[ComparisonGrid]:
    """Ejecuta la grilla completa para todos los modelos y resoluciones."""
    results = []

    for size_name in IMAGE_SIZES:
        data = generate_alphabet_patterns(size_name)
        print(f"\n{'='*75}")
        print(f"  RESOLUCIÓN: {size_name.upper()} "
              f"({data['size'][0]}×{data['size'][1]}, "
              f"{data['n_neurons']} neuronas)")
        print(f"{'='*75}")

        for model_name, net_type, learning_rule in MODEL_CONFIGS:
            grid = build_comparison_grid(
                size_name, net_type, learning_rule, model_name,
                n_trials=n_trials, verbose=verbose,
            )
            results.append(grid)

    return results


# ---------------------------------------------------------------------------
# Gráficas: Heatmaps
# ---------------------------------------------------------------------------

def plot_heatmaps(
    results:    list[ComparisonGrid],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Genera heatmaps 2D: n_patrones (eje Y) vs. ruido (eje X).

    Layout: filas = resoluciones, columnas = modelos.
    """
    output_dir.mkdir(exist_ok=True)
    size_names  = list(IMAGE_SIZES.keys())
    model_names = [m[0] for m in MODEL_CONFIGS]

    n_rows = len(size_names)
    n_cols = len(model_names)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4.5, n_rows * 3.5))

    # Colormap: rojo (0%) → amarillo (50%) → verde (100%)
    cmap = LinearSegmentedColormap.from_list(
        "recovery", ["#e74c3c", "#f39c12", "#f1c40f", "#2ecc71", "#27ae60"]
    )

    noise_labels   = [f"{n:.0%}" for n in NOISE_LEVELS]
    pattern_labels = [str(p) for p in PATTERN_COUNTS]

    for row, size_name in enumerate(size_names):
        for col, model_name in enumerate(model_names):
            match = [
                r for r in results
                if r.size_name == size_name and r.model_name == model_name
            ]
            if not match:
                continue

            grid = match[0]
            ax   = axes[row, col]

            im = ax.imshow(
                grid.mean_grid * 100,
                cmap=cmap, vmin=0, vmax=100,
                aspect="auto", origin="upper",
            )

            # Anotar cada celda
            for i in range(len(PATTERN_COUNTS)):
                for j in range(len(NOISE_LEVELS)):
                    val = grid.mean_grid[i, j] * 100
                    color = "white" if val < 40 else "black"
                    ax.text(j, i, f"{val:.0f}",
                            ha="center", va="center",
                            fontsize=7, color=color, fontweight="bold")

            ax.set_xticks(range(len(NOISE_LEVELS)))
            ax.set_xticklabels(noise_labels, fontsize=7)
            ax.set_yticks(range(len(PATTERN_COUNTS)))
            ax.set_yticklabels(pattern_labels, fontsize=8)

            if row == 0:
                ax.set_title(model_name, fontsize=10, fontweight="bold")
            if col == 0:
                h, w = IMAGE_SIZES[size_name]
                ax.set_ylabel(f"{size_name.capitalize()}\n({h}×{w})\n\nPatrones",
                              fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel("Ruido", fontsize=9)

    fig.colorbar(im, ax=axes, label="Recuperación exacta (%)",
                 shrink=0.6, pad=0.02)

    fig.suptitle(
        "Experimento 3: Comparación Integral — Patrones × Ruido",
        fontsize=14, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    path = output_dir / "exp3_comparison_heatmaps.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Gráfica: Ventaja de la dinámica (Hopfield − Hebbiana)
# ---------------------------------------------------------------------------

def plot_dynamics_advantage(
    results:    list[ComparisonGrid],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Muestra la diferencia en recuperación entre Hopfield y Hebbiana
    para la misma regla de aprendizaje (pseudoinversa).

    Positivo = Hopfield gana gracias a la dinámica iterativa.
    """
    output_dir.mkdir(exist_ok=True)
    size_names = list(IMAGE_SIZES.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    cmap_diff = LinearSegmentedColormap.from_list(
        "advantage", ["#3498db", "#ecf0f1", "#2ecc71"]
    )

    noise_labels   = [f"{n:.0%}" for n in NOISE_LEVELS]
    pattern_labels = [str(p) for p in PATTERN_COUNTS]

    for ax, size_name in zip(axes, size_names):
        hop = [r for r in results
               if r.size_name == size_name and r.model_name == "Hopfield + Pseudoinv."]
        heb = [r for r in results
               if r.size_name == size_name and r.model_name == "Hebbiana + Pseudoinv."]

        if not hop or not heb:
            continue

        diff = (hop[0].mean_grid - heb[0].mean_grid) * 100

        im = ax.imshow(diff, cmap=cmap_diff, vmin=-20, vmax=20,
                        aspect="auto", origin="upper")

        for i in range(len(PATTERN_COUNTS)):
            for j in range(len(NOISE_LEVELS)):
                val = diff[i, j]
                sign = "+" if val > 0 else ""
                color = "black"
                ax.text(j, i, f"{sign}{val:.0f}",
                        ha="center", va="center",
                        fontsize=7, color=color, fontweight="bold")

        ax.set_xticks(range(len(NOISE_LEVELS)))
        ax.set_xticklabels(noise_labels, fontsize=7)
        ax.set_yticks(range(len(PATTERN_COUNTS)))
        ax.set_yticklabels(pattern_labels, fontsize=8)

        h, w = IMAGE_SIZES[size_name]
        ax.set_title(f"{size_name.capitalize()} ({h}×{w})",
                      fontsize=11, fontweight="bold")
        ax.set_xlabel("Ruido", fontsize=9)
        ax.set_ylabel("Patrones", fontsize=9)

    fig.colorbar(im, ax=axes, label="Ventaja Hopfield (pp)",
                 shrink=0.7, pad=0.02)
    fig.suptitle(
        "Ventaja de la Dinámica: Hopfield − Hebbiana (Pseudoinversa)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    path = output_dir / "exp3_dynamics_advantage.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Tabla competitiva final
# ---------------------------------------------------------------------------

def print_competitive_summary(results: list[ComparisonGrid]) -> None:
    """
    Imprime la tabla clave para la competencia:
    ¿Cuántas letras puede recuperar cada modelo bajo ruido realista (10%)?
    """
    print(f"\n{'='*75}")
    print("  RESUMEN COMPETITIVO")
    print("  Patrones recuperados al 100% con 10% de ruido")
    print(f"{'='*75}")

    noise_idx = NOISE_LEVELS.index(0.10)

    print(f"  {'Modelo':<28s} | {'Small':>7s} | {'Medium':>7s} | {'Large':>7s}")
    print(f"  {'-'*28}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")

    for model_name, _, _ in MODEL_CONFIGS:
        row = f"  {model_name:<28s} |"
        for size_name in IMAGE_SIZES:
            match = [r for r in results
                     if r.model_name == model_name and r.size_name == size_name]
            if match:
                grid = match[0]
                # Encontrar máx. patrones con ≥99.9% recuperación
                max_p = 0
                for i, n_store in enumerate(PATTERN_COUNTS):
                    if grid.mean_grid[i, noise_idx] >= 0.999:
                        max_p = n_store
                row += f"  {max_p:>4d}  |"
            else:
                row += f"    N/A |"
        print(row)

    print()
    print("  → El modelo con más patrones es el ganador de la competencia.")
    print()


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 75)
    print("  EXPERIMENTO 3: COMPARACIÓN INTEGRAL")
    print(f"  Repeticiones por celda: {N_TRIALS}")
    print("=" * 75)

    results = run_all_comparisons(n_trials=N_TRIALS, verbose=True)

    path_heat = plot_heatmaps(results)
    print(f"\nHeatmaps:            {path_heat}")

    path_adv = plot_dynamics_advantage(results)
    print(f"Ventaja dinámica:    {path_adv}")

    print_competitive_summary(results)
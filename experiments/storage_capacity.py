"""
experiments/storage_capacity.py
===============================
Experimento 1: Capacidad de almacenamiento.

Para cada resolución y cada regla de aprendizaje, almacena un número
creciente de letras (de 1 a 26) y mide la tasa de recuperación exacta.

Se repite cada condición N_TRIALS veces con distintas selecciones de
patrones para obtener media ± desviación estándar.

Genera dos tipos de gráficas:
  1. Curvas de capacidad: tasa de recuperación vs. número de patrones
     almacenados (una subfigura por resolución, con las 4 variantes
     de modelo superpuestas).
  2. Tabla resumen: máximo número de patrones con 100% de recuperación
     por modelo y resolución.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, "/home/claude/hopfield_project")

from data.alphabet import (
    generate_alphabet_patterns,
    IMAGE_SIZES,
    select_most_orthogonal,
)
from models.hopfield import HopfieldNetwork
from models.hebbian  import HebbianNetwork


# ---------------------------------------------------------------------------
# Configuración del experimento
# ---------------------------------------------------------------------------

N_TRIALS          = 20     # Repeticiones por condición (> 10 requerido)
PATTERN_COUNTS    = list(range(1, 27))   # De 1 a 26 letras
OUTPUT_DIR        = Path("report_figures")

# Modelos a evaluar: (nombre legible, tipo de red, regla de aprendizaje)
MODEL_CONFIGS = [
    ("Hopfield + Hebb",        "hopfield", "hebbian"),
    ("Hopfield + Pseudoinv.",  "hopfield", "pseudoinverse"),
    ("Hebbiana + Hebb",        "hebbian",  "hebbian"),
    ("Hebbiana + Pseudoinv.",  "hebbian",  "pseudoinverse"),
]

# Colores y estilos consistentes para las gráficas
STYLES = {
    "Hopfield + Hebb":        {"color": "#e74c3c", "ls": "--",  "marker": "o"},
    "Hopfield + Pseudoinv.":  {"color": "#2ecc71", "ls": "-",   "marker": "s"},
    "Hebbiana + Hebb":        {"color": "#e67e22", "ls": "--",  "marker": "^"},
    "Hebbiana + Pseudoinv.":  {"color": "#3498db", "ls": "-",   "marker": "D"},
}


# ---------------------------------------------------------------------------
# Resultado estructurado
# ---------------------------------------------------------------------------

@dataclass
class CapacityResult:
    """Resultados de un barrido completo de capacidad."""
    size_name:      str
    model_name:     str
    pattern_counts: list[int]
    mean_recovery:  np.ndarray   # shape (len(pattern_counts),)
    std_recovery:   np.ndarray
    max_perfect:    int          # Máx. patrones con 100% recuperación


# ---------------------------------------------------------------------------
# Función de un solo trial
# ---------------------------------------------------------------------------

def _run_single_trial(
    patterns:      np.ndarray,
    labels:        list[str],
    n_neurons:     int,
    n_store:       int,
    net_type:      str,
    learning_rule: str,
    rng:           np.random.Generator,
) -> float:
    """
    Almacena n_store patrones (elegidos aleatoriamente) y evalúa
    la tasa de recuperación exacta sin ruido.

    Retorna: fracción de patrones recuperados correctamente.
    """
    # Selección aleatoria de n_store patrones
    indices  = rng.choice(len(patterns), size=n_store, replace=False)
    selected = patterns[indices]
    sel_labs = [labels[i] for i in indices]

    # Crear y entrenar la red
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

    # Evaluar recuperación SIN ruido (prueba directa de almacenamiento)
    successes = 0
    for pat in selected:
        if net_type == "hopfield":
            result = net.recall(pat, seed=int(rng.integers(0, 2**31)))
        else:
            result = net.recall(pat)

        if result.exact_match:
            successes += 1

    return successes / n_store


# ---------------------------------------------------------------------------
# Barrido completo de capacidad para un modelo y resolución
# ---------------------------------------------------------------------------

def evaluate_capacity(
    size_name:     str,
    net_type:      str,
    learning_rule: str,
    model_name:    str,
    n_trials:      int = N_TRIALS,
    verbose:       bool = True,
) -> CapacityResult:
    """
    Ejecuta el barrido de capacidad para una configuración.

    Para cada número de patrones (1..26), repite n_trials veces
    y registra media ± desviación estándar de la tasa de recuperación.
    """
    data     = generate_alphabet_patterns(size_name)
    patterns = data["patterns"]
    labels   = data["labels"]
    n        = data["n_neurons"]

    means = []
    stds  = []

    for n_store in PATTERN_COUNTS:
        if n_store > len(patterns):
            means.append(0.0)
            stds.append(0.0)
            continue

        trial_results = []
        for trial in range(n_trials):
            rng  = np.random.default_rng(trial * 1000 + n_store)
            rate = _run_single_trial(
                patterns, labels, n, n_store,
                net_type, learning_rule, rng,
            )
            trial_results.append(rate)

        mean_rate = np.mean(trial_results)
        std_rate  = np.std(trial_results, ddof=1) if n_trials > 1 else 0.0
        means.append(mean_rate)
        stds.append(std_rate)

        if verbose:
            bar = "█" * int(mean_rate * 30) + "░" * (30 - int(mean_rate * 30))
            print(f"   {model_name:26s} | {size_name:6s} | "
                  f"p={n_store:2d} | {bar} {mean_rate*100:5.1f}% ± {std_rate*100:4.1f}%")

    mean_arr = np.array(means)
    std_arr  = np.array(stds)

    # Máximo de patrones con recuperación perfecta (media == 1.0)
    perfect_mask = mean_arr >= 0.999
    max_perfect  = 0
    for i, is_perfect in enumerate(perfect_mask):
        if is_perfect:
            max_perfect = PATTERN_COUNTS[i]

    return CapacityResult(
        size_name      = size_name,
        model_name     = model_name,
        pattern_counts = PATTERN_COUNTS,
        mean_recovery  = mean_arr,
        std_recovery   = std_arr,
        max_perfect    = max_perfect,
    )


# ---------------------------------------------------------------------------
# Ejecutar todos los experimentos de capacidad
# ---------------------------------------------------------------------------

def run_all_capacity_experiments(
    n_trials: int = N_TRIALS,
    verbose:  bool = True,
) -> list[CapacityResult]:
    """Ejecuta el barrido completo para todos los modelos y resoluciones."""
    results = []

    for size_name in IMAGE_SIZES:
        data = generate_alphabet_patterns(size_name)
        cap  = int(0.138 * data["n_neurons"])
        print(f"\n{'='*70}")
        print(f"  RESOLUCIÓN: {size_name.upper()} "
              f"({data['size'][0]}×{data['size'][1]}, "
              f"{data['n_neurons']} neuronas, "
              f"capacidad teórica ≈ {cap})")
        print(f"{'='*70}")

        for model_name, net_type, learning_rule in MODEL_CONFIGS:
            result = evaluate_capacity(
                size_name, net_type, learning_rule, model_name,
                n_trials=n_trials, verbose=verbose,
            )
            results.append(result)

    return results


# ---------------------------------------------------------------------------
# Generación de gráficas
# ---------------------------------------------------------------------------

def plot_capacity_results(
    results:    list[CapacityResult],
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Genera la gráfica principal del experimento de capacidad.

    Layout: una subfigura por resolución, con las 4 variantes superpuestas.
    """
    output_dir.mkdir(exist_ok=True)
    size_names = list(IMAGE_SIZES.keys())

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)

    for ax, size_name in zip(axes, size_names):
        size_results = [r for r in results if r.size_name == size_name]
        n_neurons    = IMAGE_SIZES[size_name][0] * IMAGE_SIZES[size_name][1]
        cap_theory   = 0.138 * n_neurons

        for r in size_results:
            style = STYLES[r.model_name]
            ax.plot(
                r.pattern_counts, r.mean_recovery * 100,
                label=r.model_name,
                color=style["color"],
                linestyle=style["ls"],
                marker=style["marker"],
                markersize=4,
                linewidth=1.8,
            )
            ax.fill_between(
                r.pattern_counts,
                (r.mean_recovery - r.std_recovery) * 100,
                (r.mean_recovery + r.std_recovery) * 100,
                alpha=0.12,
                color=style["color"],
            )

        # Línea vertical: capacidad teórica de Hebb
        ax.axvline(
            cap_theory, color="gray", ls=":", lw=1.2, alpha=0.7,
            label=f"Capacidad teórica ≈ {int(cap_theory)}",
        )

        h, w = IMAGE_SIZES[size_name]
        ax.set_title(f"{size_name.capitalize()} ({h}×{w}, N={n_neurons})",
                      fontsize=12, fontweight="bold")
        ax.set_xlabel("Patrones almacenados", fontsize=10)
        ax.set_ylim(-2, 105)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Tasa de recuperación exacta (%)", fontsize=10)
    axes[0].legend(loc="lower left", fontsize=8, framealpha=0.9)

    fig.suptitle(
        "Experimento 1: Capacidad de Almacenamiento por Modelo y Resolución",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    path = output_dir / "exp1_storage_capacity.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def print_summary_table(results: list[CapacityResult]) -> None:
    """Imprime tabla resumen: máx. patrones con 100% recuperación."""
    print(f"\n{'='*70}")
    print("  RESUMEN: Máx. patrones con recuperación perfecta (media ≥ 99.9%)")
    print(f"{'='*70}")
    print(f"  {'Modelo':<28s} | {'Small':>6s} | {'Medium':>6s} | {'Large':>6s}")
    print(f"  {'-'*28}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")

    model_names = [m[0] for m in MODEL_CONFIGS]
    for model_name in model_names:
        row = f"  {model_name:<28s} |"
        for size_name in IMAGE_SIZES:
            match = [
                r for r in results
                if r.model_name == model_name and r.size_name == size_name
            ]
            if match:
                row += f" {match[0].max_perfect:>5d} |"
            else:
                row += f"   N/A |"
        print(row)
    print()


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  EXPERIMENTO 1: CAPACIDAD DE ALMACENAMIENTO")
    print("  Repeticiones por condición:", N_TRIALS)
    print("=" * 70)

    results = run_all_capacity_experiments(n_trials=N_TRIALS, verbose=True)

    fig_path = plot_capacity_results(results)
    print(f"\nGráfica guardada en: {fig_path}")

    print_summary_table(results)
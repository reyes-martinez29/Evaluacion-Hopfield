"""
experiments/noise_tolerance.py
==============================
Experimento 2: Tolerancia al ruido.

Evalúa la capacidad de recuperación de cada modelo cuando los patrones
de consulta están corrompidos con distintos niveles de ruido (bits invertidos).

Diseño experimental:
  - Se almacenan las 26 letras del alfabeto.
  - Se consulta cada letra con ruido del 0% al 50% (en pasos de 5%).
  - Se repite cada condición N_TRIALS veces con semillas aleatorias distintas.
  - Se mide tanto la recuperación exacta como la similitud de Hamming promedio.

Genera gráficas de:
  1. Tasa de recuperación exacta vs. nivel de ruido (por modelo y resolución).
  2. Similitud de Hamming promedio vs. nivel de ruido (métrica más suave).
  3. Mosaico visual: letras originales → ruidosas → recuperadas.
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from dataclasses import dataclass, field

sys.path.insert(0, "/home/claude/hopfield_project")

from data.alphabet import (
    generate_alphabet_patterns,
    add_noise,
    patterns_to_images,
    IMAGE_SIZES,
)
from models.hopfield import HopfieldNetwork
from models.hebbian  import HebbianNetwork


# ---------------------------------------------------------------------------
# Configuración del experimento
# ---------------------------------------------------------------------------

N_TRIALS     = 20
NOISE_LEVELS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
OUTPUT_DIR   = Path("report_figures")

MODEL_CONFIGS = [
    ("Hopfield + Hebb",        "hopfield", "hebbian"),
    ("Hopfield + Pseudoinv.",  "hopfield", "pseudoinverse"),
    ("Hebbiana + Hebb",        "hebbian",  "hebbian"),
    ("Hebbiana + Pseudoinv.",  "hebbian",  "pseudoinverse"),
]

STYLES = {
    "Hopfield + Hebb":        {"color": "#e74c3c", "ls": "--", "marker": "o"},
    "Hopfield + Pseudoinv.":  {"color": "#2ecc71", "ls": "-",  "marker": "s"},
    "Hebbiana + Hebb":        {"color": "#e67e22", "ls": "--", "marker": "^"},
    "Hebbiana + Pseudoinv.":  {"color": "#3498db", "ls": "-",  "marker": "D"},
}


# ---------------------------------------------------------------------------
# Resultado estructurado
# ---------------------------------------------------------------------------

@dataclass
class NoiseResult:
    """Resultados del barrido de ruido para un modelo y resolución."""
    size_name:       str
    model_name:      str
    noise_levels:    list[float]
    mean_exact:      np.ndarray    # Tasa de recuperación exacta
    std_exact:       np.ndarray
    mean_hamming:    np.ndarray    # Similitud de Hamming promedio
    std_hamming:     np.ndarray
    max_noise_100:   float         # Máx. ruido con 100% recuperación


# ---------------------------------------------------------------------------
# Ejecución de un trial individual
# ---------------------------------------------------------------------------

def _run_noise_trial(
    patterns:      np.ndarray,
    labels:        list[str],
    n_neurons:     int,
    noise_level:   float,
    net_type:      str,
    learning_rule: str,
    rng:           np.random.Generator,
) -> tuple[float, float]:
    """
    Almacena todas las letras, las consulta con ruido y mide recuperación.

    Retorna: (tasa_exacta, similitud_hamming_promedio)
    """
    # Entrenar con todos los patrones
    if net_type == "hopfield":
        net = HopfieldNetwork(
            n_neurons=n_neurons,
            learning=learning_rule,
            max_iter=200,
            random_seed=int(rng.integers(0, 2**31)),
        )
    else:
        net = HebbianNetwork(n_neurons=n_neurons, learning=learning_rule)

    net.train(patterns, labels)

    # Evaluar cada patrón con ruido
    exact_count  = 0
    hamming_sum  = 0.0

    for pat in patterns:
        noisy = add_noise(pat, noise_level, rng=rng)

        if net_type == "hopfield":
            result = net.recall(noisy, seed=int(rng.integers(0, 2**31)))
        else:
            result = net.recall(noisy)

        if result.exact_match:
            exact_count += 1
        hamming_sum += result.hamming_sim

    n = len(patterns)
    return exact_count / n, hamming_sum / n


# ---------------------------------------------------------------------------
# Barrido completo de ruido para un modelo y resolución
# ---------------------------------------------------------------------------

def evaluate_noise_tolerance(
    size_name:     str,
    net_type:      str,
    learning_rule: str,
    model_name:    str,
    n_trials:      int = N_TRIALS,
    verbose:       bool = True,
) -> NoiseResult:
    """Ejecuta el barrido de ruido para una configuración."""
    data     = generate_alphabet_patterns(size_name)
    patterns = data["patterns"]
    labels   = data["labels"]
    n        = data["n_neurons"]

    mean_exact_list   = []
    std_exact_list    = []
    mean_hamming_list = []
    std_hamming_list  = []

    for noise in NOISE_LEVELS:
        exact_trials   = []
        hamming_trials = []

        for trial in range(n_trials):
            rng = np.random.default_rng(trial * 7919 + int(noise * 10000))
            exact_rate, hamming_avg = _run_noise_trial(
                patterns, labels, n, noise,
                net_type, learning_rule, rng,
            )
            exact_trials.append(exact_rate)
            hamming_trials.append(hamming_avg)

        me = np.mean(exact_trials)
        se = np.std(exact_trials, ddof=1) if n_trials > 1 else 0.0
        mh = np.mean(hamming_trials)
        sh = np.std(hamming_trials, ddof=1) if n_trials > 1 else 0.0

        mean_exact_list.append(me)
        std_exact_list.append(se)
        mean_hamming_list.append(mh)
        std_hamming_list.append(sh)

        if verbose:
            bar = "█" * int(me * 30) + "░" * (30 - int(me * 30))
            print(f"   {model_name:26s} | {size_name:6s} | "
                  f"ruido={noise:4.0%} | {bar} {me*100:5.1f}% exacto | "
                  f"Hamming={mh:.3f}")

    mean_exact   = np.array(mean_exact_list)
    std_exact    = np.array(std_exact_list)
    mean_hamming = np.array(mean_hamming_list)
    std_hamming  = np.array(std_hamming_list)

    # Máx. ruido con recuperación perfecta
    max_noise_100 = 0.0
    for i, me in enumerate(mean_exact):
        if me >= 0.999:
            max_noise_100 = NOISE_LEVELS[i]

    return NoiseResult(
        size_name     = size_name,
        model_name    = model_name,
        noise_levels  = NOISE_LEVELS,
        mean_exact    = mean_exact,
        std_exact     = std_exact,
        mean_hamming  = mean_hamming,
        std_hamming   = std_hamming,
        max_noise_100 = max_noise_100,
    )


# ---------------------------------------------------------------------------
# Ejecutar todos los experimentos de ruido
# ---------------------------------------------------------------------------

def run_all_noise_experiments(
    n_trials: int = N_TRIALS,
    verbose:  bool = True,
) -> list[NoiseResult]:
    """Ejecuta el barrido de ruido para todos los modelos y resoluciones."""
    results = []

    for size_name in IMAGE_SIZES:
        data = generate_alphabet_patterns(size_name)
        print(f"\n{'='*75}")
        print(f"  RESOLUCIÓN: {size_name.upper()} "
              f"({data['size'][0]}×{data['size'][1]}, "
              f"{data['n_neurons']} neuronas)")
        print(f"  Patrones almacenados: 26 letras del alfabeto")
        print(f"{'='*75}")

        for model_name, net_type, learning_rule in MODEL_CONFIGS:
            result = evaluate_noise_tolerance(
                size_name, net_type, learning_rule, model_name,
                n_trials=n_trials, verbose=verbose,
            )
            results.append(result)
            if verbose:
                print()

    return results


# ---------------------------------------------------------------------------
# Gráficas
# ---------------------------------------------------------------------------

def plot_noise_results(
    results:    list[NoiseResult],
    output_dir: Path = OUTPUT_DIR,
) -> tuple[Path, Path]:
    """
    Genera dos gráficas:
      1. Tasa de recuperación exacta vs. nivel de ruido.
      2. Similitud de Hamming vs. nivel de ruido.
    """
    output_dir.mkdir(exist_ok=True)
    size_names  = list(IMAGE_SIZES.keys())
    noise_pct   = [n * 100 for n in NOISE_LEVELS]

    # --- Gráfica 1: Recuperación exacta ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    for ax, size_name in zip(axes1, size_names):
        size_results = [r for r in results if r.size_name == size_name]
        for r in size_results:
            s = STYLES[r.model_name]
            ax.plot(noise_pct, r.mean_exact * 100,
                    label=r.model_name, color=s["color"],
                    ls=s["ls"], marker=s["marker"], markersize=4, lw=1.8)
            ax.fill_between(noise_pct,
                            (r.mean_exact - r.std_exact) * 100,
                            (r.mean_exact + r.std_exact) * 100,
                            alpha=0.12, color=s["color"])

        h, w = IMAGE_SIZES[size_name]
        n = h * w
        ax.set_title(f"{size_name.capitalize()} ({h}×{w}, N={n})",
                      fontsize=12, fontweight="bold")
        ax.set_xlabel("Nivel de ruido (%)", fontsize=10)
        ax.set_ylim(-2, 105)
        ax.set_xlim(-1, 52)
        ax.grid(True, alpha=0.3)

    axes1[0].set_ylabel("Tasa de recuperación exacta (%)", fontsize=10)
    axes1[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig1.suptitle(
        "Experimento 2: Tolerancia al Ruido — Recuperación Exacta",
        fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path1 = output_dir / "exp2_noise_exact.png"
    fig1.savefig(path1, dpi=200, bbox_inches="tight")
    plt.close(fig1)

    # --- Gráfica 2: Similitud de Hamming ---
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    for ax, size_name in zip(axes2, size_names):
        size_results = [r for r in results if r.size_name == size_name]
        for r in size_results:
            s = STYLES[r.model_name]
            ax.plot(noise_pct, r.mean_hamming * 100,
                    label=r.model_name, color=s["color"],
                    ls=s["ls"], marker=s["marker"], markersize=4, lw=1.8)
            ax.fill_between(noise_pct,
                            (r.mean_hamming - r.std_hamming) * 100,
                            (r.mean_hamming + r.std_hamming) * 100,
                            alpha=0.12, color=s["color"])

        h, w = IMAGE_SIZES[size_name]
        n = h * w
        ax.set_title(f"{size_name.capitalize()} ({h}×{w}, N={n})",
                      fontsize=12, fontweight="bold")
        ax.set_xlabel("Nivel de ruido (%)", fontsize=10)
        ax.set_ylim(45, 102)
        ax.set_xlim(-1, 52)
        ax.grid(True, alpha=0.3)

    axes2[0].set_ylabel("Similitud de Hamming promedio (%)", fontsize=10)
    axes2[0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    fig2.suptitle(
        "Experimento 2: Tolerancia al Ruido — Similitud de Hamming",
        fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path2 = output_dir / "exp2_noise_hamming.png"
    fig2.savefig(path2, dpi=200, bbox_inches="tight")
    plt.close(fig2)

    return path1, path2


# ---------------------------------------------------------------------------
# Mosaico visual: original → ruidoso → recuperado
# ---------------------------------------------------------------------------

def plot_recovery_mosaic(
    size_name:  str = "large",
    noise_level: float = 0.25,
    n_letters:  int = 10,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """
    Genera un mosaico que muestra visualmente la recuperación.

    Filas:
      1. Patrón original
      2. Patrón con ruido
      3. Recuperado por Hopfield + Pseudoinversa
      4. Recuperado por Hebbiana + Pseudoinversa

    Solo muestra las primeras n_letters letras para legibilidad.
    """
    output_dir.mkdir(exist_ok=True)

    data     = generate_alphabet_patterns(size_name)
    patterns = data["patterns"][:n_letters]
    labels   = data["labels"][:n_letters]
    size     = data["size"]
    n        = data["n_neurons"]

    rng = np.random.default_rng(42)

    # Generar versiones ruidosas
    noisy_patterns = [add_noise(p, noise_level, rng=rng) for p in patterns]

    # Entrenar ambos modelos con las 26 letras completas
    all_data = generate_alphabet_patterns(size_name)

    hop_net = HopfieldNetwork(n_neurons=n, learning="pseudoinverse",
                               max_iter=200, random_seed=42)
    hop_net.train(all_data["patterns"], all_data["labels"])

    heb_net = HebbianNetwork(n_neurons=n, learning="pseudoinverse")
    heb_net.train(all_data["patterns"], all_data["labels"])

    # Recuperar
    hop_recovered = [hop_net.recall(p, seed=i).recovered for i, p in enumerate(noisy_patterns)]
    heb_recovered = [heb_net.recall(p).recovered for p in noisy_patterns]

    # Dibujar mosaico
    row_labels = [
        "Original",
        f"Ruido {noise_level:.0%}",
        "Hopfield + Pseudoinv.",
        "Hebbiana + Pseudoinv.",
    ]
    all_rows = [patterns, noisy_patterns, hop_recovered, heb_recovered]

    fig, axes = plt.subplots(4, n_letters, figsize=(n_letters * 1.4, 6))

    for row_idx, (row_data, row_label) in enumerate(zip(all_rows, row_labels)):
        for col_idx, (pat, label) in enumerate(zip(row_data, labels)):
            ax = axes[row_idx, col_idx]
            img = (pat.reshape(size) + 1) / 2
            ax.imshow(img, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
            ax.axis("off")

            if row_idx == 0:
                ax.set_title(label, fontsize=10, fontweight="bold")

        # Etiqueta de fila
        axes[row_idx, 0].text(
            -0.3, 0.5, row_label,
            transform=axes[row_idx, 0].transAxes,
            fontsize=9, va="center", ha="right", fontweight="bold",
        )

    fig.suptitle(
        f"Mosaico de Recuperación — {size_name.capitalize()} "
        f"({size[0]}×{size[1]}), Ruido={noise_level:.0%}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    path = output_dir / "exp2_recovery_mosaic.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Tabla resumen
# ---------------------------------------------------------------------------

def print_noise_summary(results: list[NoiseResult]) -> None:
    """Imprime tabla: máximo nivel de ruido con 100% recuperación."""
    print(f"\n{'='*75}")
    print("  RESUMEN: Máx. nivel de ruido con recuperación perfecta (media ≥ 99.9%)")
    print(f"{'='*75}")
    print(f"  {'Modelo':<28s} | {'Small':>7s} | {'Medium':>7s} | {'Large':>7s}")
    print(f"  {'-'*28}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")

    model_names = [m[0] for m in MODEL_CONFIGS]
    for model_name in model_names:
        row = f"  {model_name:<28s} |"
        for size_name in IMAGE_SIZES:
            match = [
                r for r in results
                if r.model_name == model_name and r.size_name == size_name
            ]
            if match:
                row += f"  {match[0].max_noise_100:5.0%} |"
            else:
                row += f"    N/A |"
        print(row)
    print()


# ---------------------------------------------------------------------------
# Ejecución principal
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 75)
    print("  EXPERIMENTO 2: TOLERANCIA AL RUIDO")
    print(f"  Repeticiones por condición: {N_TRIALS}")
    print(f"  Niveles de ruido: {[f'{n:.0%}' for n in NOISE_LEVELS]}")
    print("=" * 75)

    results = run_all_noise_experiments(n_trials=N_TRIALS, verbose=True)

    path_exact, path_hamming = plot_noise_results(results)
    print(f"\nGráfica (exacta):  {path_exact}")
    print(f"Gráfica (Hamming): {path_hamming}")

    path_mosaic = plot_recovery_mosaic()
    print(f"Mosaico visual:    {path_mosaic}")

    print_noise_summary(results)
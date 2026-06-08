"""
data/alphabet.py
================
Genera patrones binarios de letras del alfabeto renderizadas desde fuente real.

Estrategia competitiva:
  - Tres resoluciones: 10×10, 20×20, 28×28
    → La red 28×28 (784 neuronas) soporta teóricamente ~108 patrones,
      muy por encima del alfabeto completo (26 letras).
  - Codificación en {-1, +1} (requerida para la regla de Hebb en Hopfield).
  - Se mide y reporta la correlación entre pares de patrones para
    seleccionar los subconjuntos más ortogonales cuando sea necesario.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Configuración global
# ---------------------------------------------------------------------------

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# Resoluciones usadas en los experimentos
# Nomenclatura: "small", "medium", "large"
IMAGE_SIZES = {
    "small":  (10, 10),
    "medium": (20, 20),
    "large":  (28, 28),
}

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ---------------------------------------------------------------------------
# Renderizado de letras
# ---------------------------------------------------------------------------

def render_letter(
    letter: str,
    size: tuple[int, int],
    font_path: str = FONT_PATH,
    threshold: int = 128,
) -> np.ndarray:
    """
    Renderiza una letra como imagen binaria y la convierte a {-1, +1}.

    Parámetros
    ----------
    letter    : Carácter a renderizar (debe ser 1 solo carácter).
    size      : Tupla (height, width) en píxeles.
    font_path : Ruta al archivo .ttf de la fuente.
    threshold : Umbral de binarización (0-255).

    Retorna
    -------
    np.ndarray de shape (height*width,) con valores en {-1, +1}.
    """
    h, w = size
    img = Image.new("L", (w, h), color=0)          # fondo negro
    draw = ImageDraw.Draw(img)

    # Ajusta el tamaño de la fuente para que llene bien el bitmap
    font_size = int(min(h, w) * 1.1)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except OSError:
        font = ImageFont.load_default()

    # Centra la letra en el bitmap
    bbox = draw.textbbox((0, 0), letter, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (w - text_w) // 2 - bbox[0]
    y = (h - text_h) // 2 - bbox[1]
    draw.text((x, y), letter, fill=255, font=font)

    # Binarización y codificación {-1, +1}
    pixels = np.array(img, dtype=np.float32)
    binary = np.where(pixels >= threshold, 1.0, -1.0)
    return binary.flatten()


def generate_alphabet_patterns(
    size_name: str = "large",
    letters: Optional[list[str]] = None,
) -> dict:
    """
    Genera todos los patrones del alfabeto para una resolución dada.

    Parámetros
    ----------
    size_name : Clave de IMAGE_SIZES ("small", "medium", "large").
    letters   : Subconjunto de letras (por defecto, las 26 mayúsculas).

    Retorna
    -------
    Diccionario con:
        "patterns" : np.ndarray de shape (n_letters, n_neurons)
        "labels"   : Lista de caracteres correspondientes
        "size"     : Tupla (h, w)
        "n_neurons": Número de neuronas (h*w)
    """
    if letters is None:
        letters = ALPHABET

    size = IMAGE_SIZES[size_name]
    patterns = np.array([render_letter(l, size) for l in letters])

    return {
        "patterns":  patterns,
        "labels":    letters,
        "size":      size,
        "n_neurons": size[0] * size[1],
        "size_name": size_name,
    }


# ---------------------------------------------------------------------------
# Análisis de calidad de los patrones
# ---------------------------------------------------------------------------

def compute_correlation_matrix(patterns: np.ndarray) -> np.ndarray:
    """
    Calcula la matriz de correlación normalizada entre pares de patrones.

    Un valor cercano a 0 indica patrones casi ortogonales (ideal para Hopfield).
    Un valor cercano a ±1 indica patrones muy similares o invertidos.

    Parámetros
    ----------
    patterns : np.ndarray de shape (n_patterns, n_neurons)

    Retorna
    -------
    np.ndarray de shape (n_patterns, n_patterns) con correlaciones en [-1, 1].
    """
    n = patterns.shape[1]
    # Correlación normalizada: <ξᵘ, ξᵛ> / N
    corr = (patterns @ patterns.T) / n
    return corr


def select_most_orthogonal(
    patterns: np.ndarray,
    labels: list[str],
    k: int,
) -> tuple[np.ndarray, list[str]]:
    """
    Selecciona los k patrones con menor correlación media entre sí.

    Estrategia greedy: comienza con el par más ortogonal y añade
    sucesivamente el patrón que minimiza la correlación máxima
    con los ya seleccionados.

    Parámetros
    ----------
    patterns : np.ndarray de shape (n_patterns, n_neurons)
    labels   : Lista de etiquetas correspondientes
    k        : Número de patrones a seleccionar

    Retorna
    -------
    (sub_patterns, sub_labels) — los k patrones seleccionados.
    """
    corr = np.abs(compute_correlation_matrix(patterns))
    np.fill_diagonal(corr, 0.0)  # ignorar auto-correlación

    n = len(patterns)
    selected = []

    # Empezar con el par de menor correlación absoluta
    i, j = np.unravel_index(np.argmin(corr), corr.shape)
    selected.extend([int(i), int(j)])

    while len(selected) < k:
        remaining = [idx for idx in range(n) if idx not in selected]
        # Para cada candidato, su "costo" es la correlación máxima con los seleccionados
        max_corrs = [
            corr[np.ix_([c], selected)].max()
            for c in remaining
        ]
        best_candidate = remaining[int(np.argmin(max_corrs))]
        selected.append(best_candidate)

    sub_patterns = patterns[selected]
    sub_labels   = [labels[i] for i in selected]
    return sub_patterns, sub_labels


# ---------------------------------------------------------------------------
# Perturbación de patrones (para experimentos de ruido)
# ---------------------------------------------------------------------------

def add_noise(
    pattern: np.ndarray,
    noise_level: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Invierte aleatoriamente una fracción de bits en el patrón.

    Parámetros
    ----------
    pattern     : np.ndarray de shape (n_neurons,) con valores en {-1, +1}.
    noise_level : Fracción de bits a invertir (0.0 – 1.0).
    rng         : Generador NumPy para reproducibilidad.

    Retorna
    -------
    np.ndarray perturbado de la misma shape.
    """
    if rng is None:
        rng = np.random.default_rng()

    noisy = pattern.copy()
    n = len(pattern)
    n_flip = int(np.round(noise_level * n))
    flip_indices = rng.choice(n, size=n_flip, replace=False)
    noisy[flip_indices] *= -1
    return noisy


# ---------------------------------------------------------------------------
# Visualización rápida (útil en notebooks / diagnóstico)
# ---------------------------------------------------------------------------

def patterns_to_images(
    patterns: np.ndarray,
    size: tuple[int, int],
) -> list[np.ndarray]:
    """Convierte un array de patrones a lista de matrices 2D visualizables."""
    h, w = size
    return [(p.reshape(h, w) + 1) / 2 for p in patterns]  # mapea a [0, 1]


# ---------------------------------------------------------------------------
# Demo / prueba rápida al ejecutar directamente
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print("=" * 60)
    print("  Generación de Patrones del Alfabeto")
    print("=" * 60)

    for size_name in IMAGE_SIZES:
        data = generate_alphabet_patterns(size_name)
        print(f"\n[{size_name.upper()}]  "
              f"Tamaño: {data['size']}  |  "
              f"Neuronas: {data['n_neurons']}  |  "
              f"Capacidad teórica Hopfield: ~{int(0.138 * data['n_neurons'])} patrones")

    # Mostrar las 26 letras en resolución grande
    data = generate_alphabet_patterns("large")
    patterns = data["patterns"]
    size     = data["size"]
    labels   = data["labels"]

    corr = compute_correlation_matrix(patterns)
    np.fill_diagonal(corr, np.nan)
    print(f"\nCorrelación media entre pares (large): "
          f"{np.nanmean(np.abs(corr)):.4f}  "
          f"(ideal → 0.0, máximo tolerable → ~0.3)")

    # Visualización de las 26 letras
    fig, axes = plt.subplots(3, 9, figsize=(14, 5))
    axes = axes.flatten()
    images = patterns_to_images(patterns, size)
    for ax, img, label in zip(axes, images, labels):
        ax.imshow(img, cmap="gray", interpolation="nearest")
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    for ax in axes[len(labels):]:
        ax.axis("off")

    plt.suptitle("Patrones del Alfabeto — Resolución 28×28", fontsize=13, y=1.01)
    plt.tight_layout()

    out = Path("report_figures/alphabet_patterns.png")
    out.parent.mkdir(exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nFigura guardada en: {out}")
    plt.show()
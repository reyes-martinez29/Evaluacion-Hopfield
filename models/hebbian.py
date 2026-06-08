"""
models/hebbian.py
=================
Red hebbiana autoasociativa SIN dinámica (respuesta directa).

Esta red sirve como baseline de comparación frente a Hopfield.
La diferencia clave es que no hay actualización iterativa:
se aplica una sola multiplicación W·x y se toma el signo.

Al no iterar, la red no puede "corregir" patrones parcialmente
recuperados, lo que la hace significativamente más débil
ante el ruido y con menor capacidad efectiva.

Soporta las mismas dos reglas de aprendizaje que Hopfield
(hebbian y pseudoinverse) para que la comparación sea justa
y aísle el efecto de la dinámica.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Resultado de recuperación
# ---------------------------------------------------------------------------

@dataclass
class HebbianResult:
    """Resultado de un intento de recuperación en la red hebbiana."""
    recovered:     np.ndarray           # Salida directa de sign(W·x)
    exact_match:   bool   = False       # ¿Recuperó exactamente el patrón?
    closest_label: Optional[str] = None # Etiqueta del patrón más cercano
    hamming_sim:   float  = 0.0         # Similitud de Hamming (0–1)


# ---------------------------------------------------------------------------
# Red Hebbiana sin dinámica
# ---------------------------------------------------------------------------

class HebbianNetwork:
    """
    Red hebbiana autoasociativa de respuesta directa.

    Parámetros
    ----------
    n_neurons   : Dimensión del espacio de patrones.
    learning    : "hebbian"       → Regla de Hebb clásica
                  "pseudoinverse" → Pseudoinversa (para comparación justa)
    """

    def __init__(
        self,
        n_neurons: int,
        learning:  str = "hebbian",
    ):
        if learning not in ("hebbian", "pseudoinverse"):
            raise ValueError("learning debe ser 'hebbian' o 'pseudoinverse'")

        self.n_neurons       = n_neurons
        self.learning        = learning
        self.W: np.ndarray   = np.zeros((n_neurons, n_neurons))
        self.stored_patterns = []
        self.stored_labels   = []
        self._is_trained     = False

    # -----------------------------------------------------------------------
    # Entrenamiento (idéntico a Hopfield — solo cambia la recuperación)
    # -----------------------------------------------------------------------

    def train(
        self,
        patterns: np.ndarray,
        labels:   Optional[list[str]] = None,
    ) -> None:
        """
        Almacena patrones usando la regla de aprendizaje seleccionada.

        Parámetros
        ----------
        patterns : np.ndarray de shape (n_patterns, n_neurons), valores {-1, +1}.
        labels   : Etiquetas opcionales para cada patrón.
        """
        n_patterns, n = patterns.shape
        if n != self.n_neurons:
            raise ValueError(
                f"Los patrones tienen {n} neuronas, se esperaban {self.n_neurons}."
            )

        self.stored_patterns = list(patterns)
        self.stored_labels   = labels if labels else [str(i) for i in range(n_patterns)]

        if self.learning == "hebbian":
            self.W = self._hebbian_weights(patterns)
        else:
            self.W = self._pseudoinverse_weights(patterns)

        np.fill_diagonal(self.W, 0.0)
        self._is_trained = True

    def _hebbian_weights(self, patterns: np.ndarray) -> np.ndarray:
        """W = (1/N) Σ ξᵘ (ξᵘ)ᵀ"""
        n = self.n_neurons
        W = np.zeros((n, n))
        for xi in patterns:
            W += np.outer(xi, xi)
        return W / n

    def _pseudoinverse_weights(self, patterns: np.ndarray) -> np.ndarray:
        """W = Ξ (ΞᵀΞ)⁻¹ Ξᵀ"""
        Xi  = patterns.T
        XtX = Xi.T @ Xi
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            XtX_inv = np.linalg.pinv(XtX)
        return Xi @ XtX_inv @ Xi.T

    # -----------------------------------------------------------------------
    # Recuperación: UNA SOLA PASADA, sin iteración
    # -----------------------------------------------------------------------

    def recall(self, probe: np.ndarray) -> HebbianResult:
        """
        Recupera un patrón mediante respuesta directa: sign(W · x).

        A diferencia de Hopfield, NO hay bucle de actualización.
        Esta es la limitación fundamental del modelo hebbiano clásico.

        Parámetros
        ----------
        probe : np.ndarray de shape (n_neurons,) — patrón de consulta.

        Retorna
        -------
        HebbianResult con el estado recuperado y métricas.
        """
        if not self._is_trained:
            raise RuntimeError("La red no ha sido entrenada. Llama a train() primero.")

        activation = self.W @ probe
        recovered  = np.sign(activation).astype(float)
        recovered[recovered == 0] = 1.0

        exact_match, closest_label, hamming_sim = self._evaluate_recovery(recovered)

        return HebbianResult(
            recovered     = recovered,
            exact_match   = exact_match,
            closest_label = closest_label,
            hamming_sim   = hamming_sim,
        )

    def _evaluate_recovery(
        self,
        state: np.ndarray,
    ) -> tuple[bool, str, float]:
        """Compara el estado recuperado con los patrones almacenados."""
        if not self.stored_patterns:
            return False, "", 0.0

        similarities = [
            float(np.mean(state == pat))
            for pat in self.stored_patterns
        ]
        best_idx      = int(np.argmax(similarities))
        best_sim      = similarities[best_idx]
        exact_match   = (best_sim == 1.0)
        closest_label = self.stored_labels[best_idx]

        return exact_match, closest_label, best_sim

    # -----------------------------------------------------------------------
    # Utilidades
    # -----------------------------------------------------------------------

    def theoretical_capacity(self) -> int:
        """Capacidad teórica con Hebb: ~0.138 × N."""
        return int(0.138 * self.n_neurons)

    def load_ratio(self) -> float:
        """α = p / N"""
        return len(self.stored_patterns) / self.n_neurons

    def __repr__(self) -> str:
        status = f"{len(self.stored_patterns)} patrones" if self._is_trained else "sin entrenar"
        return (
            f"HebbianNetwork("
            f"n_neurons={self.n_neurons}, "
            f"learning='{self.learning}', "
            f"estado={status})"
        )


# ---------------------------------------------------------------------------
# Demo / prueba rápida
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/hopfield_project")
    from data.alphabet import generate_alphabet_patterns, add_noise

    print("=" * 60)
    print("  Prueba Rápida: Red Hebbiana sin Dinámica")
    print("=" * 60)

    for size_name in ("small", "medium", "large"):
        data     = generate_alphabet_patterns(size_name)
        patterns = data["patterns"]
        labels   = data["labels"]
        n        = data["n_neurons"]

        print(f"\n── Resolución {size_name.upper()} "
              f"({data['size'][0]}×{data['size'][1]}, {n} neuronas) ──")

        for rule in ("hebbian", "pseudoinverse"):
            net = HebbianNetwork(n_neurons=n, learning=rule)
            net.train(patterns, labels)

            rng       = np.random.default_rng(0)
            successes = 0
            for pat, lbl in zip(patterns, labels):
                noisy  = add_noise(pat, noise_level=0.15, rng=rng)
                result = net.recall(noisy)
                if result.exact_match:
                    successes += 1

            print(f"   [{rule:>15s}]  Recuperados con 15% ruido: "
                  f"{successes}/{len(patterns)}  "
                  f"({100 * successes / len(patterns):.1f}%)")
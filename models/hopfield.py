"""
models/hopfield.py
==================
Red de Hopfield con dos reglas de aprendizaje:

  1. Regla de Hebb clásica  — referencia del enunciado.
  2. Regla de la Pseudoinversa — maximiza la capacidad de almacenamiento,
     puede duplicar o triplicar los patrones recuperables frente a Hebb.

Ventaja competitiva clave:
  La pseudoinversa proyecta los patrones sobre subespacios ortogonales,
  eliminando la interferencia entre memorias. Con 28×28 = 784 neuronas y
  patrones razonablemente ortogonales, puede almacenar las 26 letras
  con alta tasa de recuperación incluso en la red grande.

Dinámica de actualización:
  Asincrónica aleatoria (más estable que sincrónica), con detección
  automática de convergencia por energía de Hopfield.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Tipos de resultado
# ---------------------------------------------------------------------------

@dataclass
class RecoveryResult:
    """Resultado de un intento de recuperación de patrón."""
    recovered:       np.ndarray          # Estado final de la red
    converged:       bool                 # ¿Alcanzó estado estable?
    n_iterations:    int                  # Iteraciones hasta convergencia
    energy_history:  list[float]          # Energía por iteración
    exact_match:     bool  = False        # ¿Recuperó exactamente el patrón?
    closest_label:   Optional[str] = None # Etiqueta del patrón más cercano
    hamming_sim:     float = 0.0          # Similitud de Hamming (0–1)


# ---------------------------------------------------------------------------
# Red de Hopfield
# ---------------------------------------------------------------------------

class HopfieldNetwork:
    """
    Red de Hopfield para memoria asociativa.

    Parámetros
    ----------
    n_neurons   : Dimensión del espacio de patrones (h × w aplanado).
    learning    : "hebbian"      → Regla de Hebb clásica (baseline)
                  "pseudoinverse"→ Regla de la pseudoinversa (máxima capacidad)
    max_iter    : Límite de iteraciones en la dinámica asincrónica.
    random_seed : Semilla para la actualización asincrónica reproducible.
    """

    def __init__(
        self,
        n_neurons:   int,
        learning:    str = "pseudoinverse",
        max_iter:    int = 200,
        random_seed: Optional[int] = None,
    ):
        if learning not in ("hebbian", "pseudoinverse"):
            raise ValueError("learning debe ser 'hebbian' o 'pseudoinverse'")

        self.n_neurons   = n_neurons
        self.learning    = learning
        self.max_iter    = max_iter
        self.rng         = np.random.default_rng(random_seed)

        # Matriz de pesos (n × n), sin autoconexiones (diagonal = 0)
        self.W: np.ndarray           = np.zeros((n_neurons, n_neurons))
        self.stored_patterns: list   = []
        self.stored_labels:   list   = []
        self._is_trained: bool       = False

    # -----------------------------------------------------------------------
    # Entrenamiento
    # -----------------------------------------------------------------------

    def train(
        self,
        patterns: np.ndarray,
        labels:   Optional[list[str]] = None,
    ) -> None:
        """
        Almacena un conjunto de patrones en la red.

        Parámetros
        ----------
        patterns : np.ndarray de shape (n_patterns, n_neurons), valores en {-1,+1}.
        labels   : Etiquetas opcionales para diagnóstico.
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

        # Eliminar autoconexiones (condición del enunciado)
        np.fill_diagonal(self.W, 0.0)
        self._is_trained = True

    def _hebbian_weights(self, patterns: np.ndarray) -> np.ndarray:
        """
        Regla de Hebb: W = (1/N) * Σ ξᵘ (ξᵘ)ᵀ

        Complejidad: O(n_patterns × N²)
        """
        n = self.n_neurons
        W = np.zeros((n, n))
        for xi in patterns:
            W += np.outer(xi, xi)
        return W / n

    def _pseudoinverse_weights(self, patterns: np.ndarray) -> np.ndarray:
        """
        Regla de la pseudoinversa: W = Ξ (ΞᵀΞ)⁻¹ Ξᵀ

        Elimina la interferencia entre patrones no ortogonales.
        Garantiza que cada patrón almacenado sea un punto fijo exacto,
        mientras los patrones sean linealmente independientes.

        Complejidad: O(n_patterns³ + n_patterns × N²)
        """
        Xi  = patterns.T                      # shape: (N, p)
        XtX = Xi.T @ Xi                       # shape: (p, p)

        # Pseudoinversa robusta (tolerante a patrones casi colineales)
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            XtX_inv = np.linalg.pinv(XtX)

        W = Xi @ XtX_inv @ Xi.T              # shape: (N, N)
        return W

    # -----------------------------------------------------------------------
    # Dinámica de actualización asincrónica
    # -----------------------------------------------------------------------

    def energy(self, state: np.ndarray) -> float:
        """
        Función de energía de Hopfield: E = -½ sᵀ W s

        La energía nunca aumenta en la dinámica asincrónica,
        lo que garantiza convergencia.
        """
        return -0.5 * float(state @ self.W @ state)

    def _update_async(self, state: np.ndarray) -> tuple[np.ndarray, bool]:
        """
        Una pasada asincrónica: actualiza todas las neuronas en orden aleatorio.

        Retorna el nuevo estado y si hubo algún cambio.
        """
        new_state = state.copy()
        order     = self.rng.permutation(self.n_neurons)
        changed   = False

        for i in order:
            activation = self.W[i] @ new_state
            new_val    = 1.0 if activation >= 0 else -1.0
            if new_val != new_state[i]:
                new_state[i] = new_val
                changed      = True

        return new_state, changed

    def recall(
        self,
        probe:  np.ndarray,
        seed:   Optional[int] = None,
    ) -> RecoveryResult:
        """
        Recupera un patrón dado un estímulo inicial (posiblemente ruidoso).

        Parámetros
        ----------
        probe : np.ndarray de shape (n_neurons,) — patrón de consulta.
        seed  : Semilla para la secuencia de actualización asincrónica.

        Retorna
        -------
        RecoveryResult con el estado final y métricas de convergencia.
        """
        if not self._is_trained:
            raise RuntimeError("La red no ha sido entrenada aún. Llama a train() primero.")

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        state          = np.sign(probe).astype(float)
        state[state == 0] = 1.0               # desambiguar ceros
        energy_history = [self.energy(state)]

        converged   = False
        n_iter      = 0

        for n_iter in range(1, self.max_iter + 1):
            state, changed = self._update_async(state)
            energy_history.append(self.energy(state))

            if not changed:
                converged = True
                break

        # Evaluar calidad de la recuperación
        exact_match, closest_label, hamming_sim = self._evaluate_recovery(state)

        return RecoveryResult(
            recovered      = state,
            converged      = converged,
            n_iterations   = n_iter,
            energy_history = energy_history,
            exact_match    = exact_match,
            closest_label  = closest_label,
            hamming_sim    = hamming_sim,
        )

    def _evaluate_recovery(
        self,
        state: np.ndarray,
    ) -> tuple[bool, str, float]:
        """
        Compara el estado final con los patrones almacenados.

        Retorna
        -------
        (exact_match, closest_label, hamming_similarity)
        """
        if not self.stored_patterns:
            return False, "", 0.0

        similarities = []
        for pattern in self.stored_patterns:
            # Similitud de Hamming normalizada ∈ [0, 1]
            sim = float(np.mean(state == pattern))
            similarities.append(sim)

        best_idx     = int(np.argmax(similarities))
        best_sim     = similarities[best_idx]
        exact_match  = (best_sim == 1.0)
        closest_label = self.stored_labels[best_idx]

        return exact_match, closest_label, best_sim

    # -----------------------------------------------------------------------
    # Utilidades de diagnóstico
    # -----------------------------------------------------------------------

    def theoretical_capacity(self) -> int:
        """Capacidad teórica de Hopfield: ~0.138 × N neuronas."""
        return int(0.138 * self.n_neurons)

    def load_ratio(self) -> float:
        """α = p / N  (debe ser << 0.138 para recuperación perfecta con Hebb)."""
        return len(self.stored_patterns) / self.n_neurons

    def __repr__(self) -> str:
        status = f"{len(self.stored_patterns)} patrones" if self._is_trained else "sin entrenar"
        return (
            f"HopfieldNetwork("
            f"n_neurons={self.n_neurons}, "
            f"learning='{self.learning}', "
            f"estado={status})"
        )


# ---------------------------------------------------------------------------
# Demo / prueba rápida al ejecutar directamente
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    sys.path.insert(0, "/home/claude/hopfield_project")
    from data.alphabet import generate_alphabet_patterns, add_noise

    print("=" * 60)
    print("  Prueba Rápida: Red de Hopfield")
    print("=" * 60)

    for size_name in ("small", "medium", "large"):
        data     = generate_alphabet_patterns(size_name)
        patterns = data["patterns"]
        labels   = data["labels"]
        n        = data["n_neurons"]

        print(f"\n── Resolución {size_name.upper()} "
              f"({data['size'][0]}×{data['size'][1]}, {n} neuronas) ──")
        print(f"   Capacidad teórica (Hebb):   ~{int(0.138 * n)} patrones")
        print(f"   Letras disponibles:          {len(patterns)}")

        for rule in ("hebbian", "pseudoinverse"):
            net = HopfieldNetwork(n_neurons=n, learning=rule, random_seed=42)
            net.train(patterns, labels)

            # Test: recuperar las 26 letras con 15% de ruido
            rng        = np.random.default_rng(0)
            successes  = 0
            for pat, lbl in zip(patterns, labels):
                noisy  = add_noise(pat, noise_level=0.15, rng=rng)
                result = net.recall(noisy, seed=1)
                if result.exact_match:
                    successes += 1

            print(f"   [{rule:>15s}]  Recuperados con 15% ruido: "
                  f"{successes}/{len(patterns)}  "
                  f"({100*successes/len(patterns):.1f}%)")
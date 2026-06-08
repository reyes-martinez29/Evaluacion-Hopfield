# Evaluación experimental de redes de Hopfield

Este proyecto académico tiene el objetivo de compara el rendimiento de las redes neuronales de Hopfield con redes autoasociativas hebbianas simples, aplicando dos reglas de aprendizaje distintas para reconocer y recuperar patrones del alfabeto sometidos a ruido.

## Descripción general

El objetivo fundamental es analizar cómo la dinámica iterativa y las reglas de proyección afectan la capacidad de almacenamiento y tolerancia al ruido en memorias asociativas. 

Implementamos dos enfoques:
1. **Red de Hopfield**: Emplea una dinámica de actualización asincrónica basada en energía, lo que le permite corregir errores iterativamente.
2. **Red hebbiana**: Utiliza una respuesta directa (un solo paso $W \cdot x$), sirviendo como "baseline" o punto de referencia.

Ambas redes pueden entrenarse con:
- **Regla de Hebb clásica**: El enfoque tradicional pero con límite de capacidad estricto.
- **Regla de la pseudoinversa**: Un esquema avanzado que proyecta los patrones de forma que se elimina la interferencia, maximizando la capacidad de recuperación (ideal para redes con correlación alta entre características).

## Estructura del proyecto

El código está organizado de la siguiente manera, promoviendo la modularidad:

```text
Evaluacion hopfield/
│
├── main.py                     # Orquestador principal. Ejecuta el pipeline completo.
├── README.md                   # Documentación del proyecto (este archivo).
│
├── data/                       # Generación de patrones (dataset)
│   ├── __init__.py
│   └── alphabet.py             # Genera representaciones pixeladas del alfabeto en distintos tamaños.
│
├── models/                     # Arquitecturas de las redes
│   ├── __init__.py
│   ├── hopfield.py             # Red de Hopfield con dinámica asincrónica minimizadora de energía.
│   └── hebbian.py              # Red hebbiana simple (un solo paso, sin actualización iterativa).
│
├── experiments/                # Lógicas de evaluación
│   ├── __init__.py
│   ├── storage_capacity.py     # Analiza el límite de almacenamiento antes del colapso (olvido catastrófico).
│   ├── noise_tolerance.py      # Evalúa la recuperación frente a corrupción y ruido en la entrada.
│   └── comparison.py           # Compara Hopfield vs. Hebbian mediante mapas de calor y ventajas dinámicas.
│
├── analysis/                   # Herramientas de procesamiento
│   ├── __init__.py
│   └── stats.py                # Cálculos estadísticos y matrices de correlación.
│
└── report_figures/             # Directorio de salida (generado automáticamente)
    └── stats_descriptive.csv   # Resultados tabulados de los experimentos.
```

## Instalación y uso

Este proyecto requiere Python 3.8+ y librerías comunes de cálculo científico (como `numpy`, `matplotlib` y `pandas`).

### Ejecución
Puedes ejecutar los experimentos desde la raíz del proyecto usando:

```bash
# Ejecución completa (evaluando todas las condiciones estipuladas)
python main.py

# Ejecución rápida (útil para verificar que el código corra sin esperar horas)
python main.py --quick
```

## Salidas esperadas

Al correr `main.py`, la carpeta `report_figures/` será poblada con gráficos listos, abarcando visualizaciones como:

- Visualización del dataset original (`alphabet_patterns.png`).
- Gráficos de límite de capacidad teórica vs. práctica (`exp1_storage_capacity.png`).
- Tolerancia a la corrupción o ruido (`exp2_noise...png`).
- Mapas de calor y paneles comparativos mostrando superioridad o diferencias asintóticas entre reglas.
- Una tabla de resumen con estadísticas descriptivas completas (`stats_descriptive.csv`).

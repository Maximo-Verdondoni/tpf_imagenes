# TP N°3 - Cinco dados

**Procesamiento de Imágenes** - Licenciatura en Ciencia de Datos, Universidad Austral (2026)

**Integrantes:** Facundo Rubiolo, Juan Martín Leoni, Máximo Verdondoni

## Descripción

Algoritmo que procesa videos de tiradas de 5 dados rojos sobre un papel verde y resuelve de forma automática:

- **A.** Detecta los frames en los que los dados están detenidos.
- **B.** Informa por consola el valor de cada dado en cada tirada.
- **C.** Genera un video de salida por cada tirada donde, mientras los dados están en reposo, aparecen con su bounding box, un ID y el valor obtenido (por ejemplo `D1-5`).

El detalle de la resolución, los problemas encontrados y las capturas de los pasos intermedios están en el informe: [`Informe_TP3_Cinco_dados.pdf`](Informe_TP3_Cinco_dados.pdf).

## Estructura del repositorio

```
.
├── tp3.py                        # script principal
├── docs/                         # videos de entrada
│   ├── Informe.pdf               # informe
├── README.md
├── videos/                       # videos de entrada
│   ├── tirada_1.mp4
│   ├── tirada_2.mp4
│   ├── tirada_3.mp4
│   └── tirada_4.mp4
└── resultados/                   # se crea al ejecutar
    └── tirada_<id>_resultado.mp4
```

## Requisitos

- Python 3.8 o superior
- OpenCV
- NumPy

```bash
pip install -r requirements.txt
```

## Ejecución

Desde la carpeta raíz del repositorio:

```bash
python tp3.py
```

El script procesa todos los archivos `videos/tirada_*.mp4`, imprime los resultados por consola y guarda los videos anotados en `resultados/`.

## Salida por consola

```
=== tirada_1 ===
  Reposo: frames 66-88  (2.20s a 2.93s)
  D1-2, D2-4, D3-1, D4-1, D5-3

=== tirada_2 ===
  Reposo: frames 56-71  (1.87s a 2.37s)
  D1-3, D2-1, D3-2, D4-2, D5-3

=== tirada_3 ===
  Reposo: frames 65-87  (2.17s a 2.90s)
  D1-2, D2-2, D3-2, D4-2, D5-4

=== tirada_4 ===
  Reposo: frames 62-87  (2.07s a 2.90s)
  D1-2, D2-5, D3-2, D4-2, D5-3
```

Los IDs se asignan de izquierda a derecha según la posición de cada dado en el primer frame del reposo.

## Resumen del método

1. **Región de interés:** se segmenta el papel verde en HSV y se rellenan sus huecos, para buscar los dados solo dentro del papel (la mesa y la mano también tienen tonos rojizos).
2. **Segmentación de los dados:** umbral de rojo en HSV (dos rangos de H), apertura, cierre, intersección con el papel y relleno de huecos.
3. **Detección:** componentes conectadas filtradas por área relativa, relación de aspecto y extent.
4. **Conteo de puntos:** sobre el frame en resolución original, umbral de blanco, contornos y filtro por área y circularidad.
5. **Reposo:** los 5 centroides se mueven menos de `TOL_MOV` px entre frames consecutivos durante al menos `SEG_QUIETO` segundos.
6. **Valor final:** votación (moda) del valor de cada dado en todos los frames del tramo en reposo.
7. **Video de salida:** se dibujan las bounding boxes y las etiquetas `Dk-valor` en los frames en reposo.

## Parámetros principales

Están al inicio de `tp3.py`:

| Parámetro | Valor | Descripción |
| --- | --- | --- |
| `ESCALA` | 0.5 | Factor de reducción del frame para segmentar |
| `ROJO_BAJO/ALTO_1`, `ROJO_BAJO/ALTO_2` | H 0-10 y 160-180 | Rangos HSV del rojo de los dados |
| `BLANCO_BAJO/ALTO` | S ≤ 80, V ≥ 160 | Rango HSV de los puntos |
| `AREA_DADO_MIN/MAX` | 0.0009 - 0.003 | Área de un dado relativa al frame |
| `TOL_MOV` | 2.0 px | Movimiento máximo entre frames para considerar un dado quieto |
| `SEG_QUIETO` | 0.5 s | Duración mínima del reposo |

Para recalibrar con otros videos se pueden descomentar las llamadas a `debug_frame` y `debug_puntos`.
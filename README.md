# Localización del punto de impacto con una red de boyas acústicas

Código del Trabajo Fin de Máster *Desarrollo de un sistema robusto para estimar el punto de impacto en un área
marítima* (Máster Universitario en Inteligencia Artificial, UNIR). Autor: Alvaro Baly Diaz.

El repositorio contiene el marco experimental completo del piloto descrito en los capítulos 4 y 5 de la memoria:
estimación de retardos, localizador físico, modelos de aprendizaje automático, sistemas combinados, aumento de datos
y protocolo de evaluación. Con los datos de entrada, cada tabla y figura de la memoria se puede regenerar con las
órdenes de este documento.

## Datos

**Los datos no se incluyen en este repositorio.** Las grabaciones de las boyas, sus posiciones y las posiciones de
referencia de los impactos proceden de campañas de ensayo del Ejército, son de uso restringido y no se pueden publicar.
Tampoco se incluye el procesado previo (reconstrucción y sincronización de las grabaciones), que hizo el equipo del
proyecto y no forma parte del TFM. Por el mismo motivo, el repositorio no contiene resultados por disparo (posiciones
estimadas o de referencia) ni coordenadas geográficas.

Para que el código se pueda usar con datos equivalentes, el apartado [Datos de entrada](#datos-de-entrada) describe el
formato exacto que espera.

## Estructura

| Carpeta | Contenido | Memoria |
|---|---|---|
| `src/preprocessing` | Lectura del conjunto (`datos.py`), revisión de la calidad y de la sincronización (`calidad.py`), preprocesado y técnicas de estimación de retardos (`signal_algorithms/`) | 4.2, 4.3 |
| `src/models/localization` | Localizador físico, modelos de ML (directo, con físico, híbrido), híbrido RLS, sistemas combinados S1-S6 y estimador de retardos aprendido | 4.3.3-4.6 |
| `src/models/neural` | CNN 1D y TCN programadas con NumPy (correctores del retardo) | 4.3.3 |
| `src/models/generative` | DiffWave condicionado (necesita PyTorch) | 4.7.4 |
| `src/augmentation` | Transformaciones de los eventos reales, simulación física, síntesis con audio real y aumento con DiffWave | 4.7 |
| `src/evaluation` | Validación dejando un evento fuera (LOEO) sin fuga, métricas, contrastes de Wilcoxon + Holm, reparto 80/20, registro por campaña, protocolos y fiabilidad sin etiqueta | 4.8, 5 |
| `src/runners` | Ejecución de la cadena de experimentos paso a paso y figuras | 4.1 |
| `notebooks` | Cuadernos que recorren la experimentación en orden (sin salidas) | 4, 5 |

## Instalación

Python 3.11-3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .                   # numpy, scipy, pandas, scikit-learn, matplotlib
pip install -e ".[notebooks]"      # opcional: JupyterLab
pip install -e ".[diffwave]"       # opcional: PyTorch, solo para el cuaderno 09
```

## Datos de entrada

Se espera el conjunto final en `DATA/datos_finales/`, con una subcarpeta por jornada:

```
DATA/datos_finales/
├── meta.json                    nº de filas de boya por evento y reglas de selección
├── disparos.csv                 embudo de selección (motivo de cada descarte)
├── umbrales_por_fecha.csv       umbral de sincronía y margen del polígono de cada jornada
├── validacion_boyas.csv         calidad de cada registro de boya
└── <AAAA-MM-DD>/
    ├── eventos.csv              un disparo por fila: id, campaña, fuente, posición de referencia (norte/este, m), ...
    ├── boyas.csv                una fila por boya y disparo: posición (norte/este, m), fs, registrada, ...
    ├── tdoa_referencia.csv      diferencias de tiempo calculadas con la etiqueta (SOLO para evaluar)
    └── senales/<id>.npz         audio (n_boyas x n, int16), grabada, fs y t_inicio_s en una base de tiempo común
```

Las posiciones están en coordenadas locales norte-este (m) respecto al centro de la red; no hay coordenadas
geográficas. `tdoa_referencia.csv` se calcula a partir de la posición de referencia y nunca entra en un modelo.

## Ejecución

Las rutas se fijan con variables de entorno (en Windows PowerShell, `$env:NOMBRE = "valor"`):

```bash
export BOYAS_DATOS=DATA/datos_finales
export BOYAS_ESCENARIO=todos
export BOYAS_RESULTADOS=results/tfm/datos_finales
```

Cada paso guarda sus resultados en `BOYAS_RESULTADOS` y reutiliza los de los anteriores:

```bash
python -m src.runners.tfm_experimentos sincronizacion      # coherencia de las llegadas por boya
python -m src.runners.tfm_experimentos retardos            # error de cada técnica de retardo (Tabla 12)
python -m src.runners.tfm_experimentos lineas-base         # líneas base y modelos sin aumento (Tablas 16 y 17)
python -m src.runners.tfm_experimentos aumento             # transformaciones de los eventos reales
python -m src.runners.tfm_experimentos simulacion          # simulación física de retardos
python -m src.runners.tfm_experimentos senales             # síntesis con audio real y pares de retardo
python -m src.runners.tfm_experimentos retardo-aprendido   # estimador de retardos aprendido (Tabla 14)
python -m src.runners.tfm_experimentos sistema-final       # sistemas combinados S1-S6 (Tabla 21)
python -m src.runners.tfm_experimentos reparto             # reparto fijo 80/20 por calidad
python -m src.runners.tfm_experimentos registro            # LOEO dentro de cada campaña y combinación
python -m src.runners.tfm_experimentos protocolos          # protocolos por campaña
python -m src.runners.tfm_experimentos aumento-protocolos  # proporción de aumento y optimización anidada (Tabla 19)
python -m src.runners.capitulo3_pendientes                 # filtrado wavelet, banda dominante, redes de retardo, RLS, aumento de señal
python -m src.runners.paso14                               # detectores del inicio de la llegada y fiabilidad (Tablas 13 y 23)
python -m src.runners.tabla17_contrastes                   # contrastes del aumento frente al modelo sin aumento (Tabla 18)
python -m src.runners.curvas_entrenamiento                 # curvas de entrenamiento y sensibilidad (apartado 5.7, Figuras 8-11)
```

`python -m src.runners.tfm_experimentos todo` ejecuta en orden los pasos de `tfm_experimentos`. DiffWave
(Tabla 20) se ejecuta con `notebooks/09_aumento_diffwave.ipynb` y tarda horas en CPU.

## Cuadernos

| Cuaderno | Contenido |
|---|---|
| `00_datos_finales` | Conjunto final: embudo, umbrales por fecha, calidad de las boyas |
| `01_sincronizacion_y_retardos` | Coherencia de las llegadas y técnicas de estimación de retardos |
| `02_lineas_base_y_ml` | Líneas base, localizador físico y modelos de ML |
| `03_aumento_de_datos` | Transformaciones, simulación y síntesis con audio real |
| `04_retardos_aprendidos` | Estimador de retardos aprendido |
| `05_sistema_final` | Sistemas combinados, contrastes y bootstrap |
| `08_reparto_80_20_calidad` | Reparto fijo por calidad |
| `09_aumento_diffwave` | Aumento con DiffWave (reparto 80/20) |
| `10_registro_resultados` | LOEO por campaña y combinaciones; análisis de la desviación típica |
| `11_protocolos_por_campana` | Protocolos por campaña |
| `12_conmutado_aumento_y_optimizacion` | Híbrido conmutado, proporción de aumento y optimización anidada |
| `13_figuras_e_informe_final` | Figuras de la memoria e informe de resultados |
| `14_inicio_llegada_y_fiabilidad` | Detectores del inicio de la llegada y fiabilidad sin etiqueta |

Todos empiezan con `import _entorno`, que fija las variables de entorno del conjunto final.

## Reproducibilidad

- Validación dejando un evento fuera: el evento de prueba llega al método sin la etiqueta (acceder a ella da error).
- Cada ejemplo aumentado guarda los disparos reales de los que procede y solo se usa si todos están en el
  entrenamiento de la iteración.
- Semilla fija (0) en los modelos; las copias aumentadas usan semillas derivadas del disparo, la transformación y
  el número de copia.
- Hiperparámetros, umbrales y composición de los sistemas combinados fijados antes de ver los resultados.

"""Configuración común de los experimentos del TFM (rutas y constantes físicas)."""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

RUTA_ORIGEN = Path(os.environ.get('BOYAS_DATOS_ORIGEN', RAIZ / 'DATA' / 'data'))
RUTA_DATOS = Path(os.environ.get('BOYAS_DATOS', RAIZ / 'DATA' / 'datos_TFM'))
RUTA_RESULTADOS = Path(os.environ.get('BOYAS_RESULTADOS', RAIZ / 'results' / 'tfm'))
RUTA_FIGURAS = RUTA_RESULTADOS / 'figuras'

C_SONIDO = 1518.0

CAMPANAS = ('junio24', 'historico', 'febrero26', 'mayo', 'julio')
try:
    import json as _json
    N_BOYAS = int(_json.load(open(RUTA_DATOS / 'meta.json'))['n_boyas'])
except (OSError, ValueError, KeyError):
    N_BOYAS = 5

UMBRAL_SINCRONIA_S = 0.020
UMBRAL_MIN_S = 0.015
K_SIGMA_UMBRAL = 4.0
CORREGIR_SEGUNDO_GPS = True

EVENTOS_ETIQUETA_DUDOSA = ('M03', 'M05', 'M13')

ESCENARIO = os.environ.get('BOYAS_ESCENARIO', 'admisibles')
TOLERANCIA_POLIGONO_M = float(os.environ.get('BOYAS_TOLERANCIA_POLIGONO_M', 10.0))
N_MIN_CAMPANA = 5

RADIO_VIGILANCIA_M = 2000.0

SEMILLA = 0

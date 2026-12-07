"""Entorno común de los cuadernos del TFM."""
import os
import sys
import warnings
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CONJUNTO = os.environ.get('CUADERNOS_CONJUNTO', 'datos_finales')
_RESULTADOS = {'datos_finales': RAIZ / 'results' / 'tfm' / 'datos_finales',
               'datos_TFM': RAIZ / 'results' / 'tfm'}
os.environ['BOYAS_DATOS'] = str(RAIZ / 'DATA' / CONJUNTO)
os.environ['BOYAS_ESCENARIO'] = 'admisibles' if CONJUNTO == 'datos_TFM' else 'todos'
os.environ['BOYAS_RESULTADOS'] = str(_RESULTADOS.get(CONJUNTO, RAIZ / 'results' / 'tfm' / CONJUNTO))
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))
warnings.filterwarnings('ignore')

import matplotlib.pyplot as plt   # noqa: E402

plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True, 'grid.alpha': 0.3})
REHACER = os.environ.get('CUADERNOS_REHACER', '0') == '1'
RUTA_RESULTADOS = Path(os.environ['BOYAS_RESULTADOS'])
COLOR = '#2a78d6'


def _rel(p):
    try:
        return Path(p).resolve().relative_to(RAIZ)
    except ValueError:
        return p


def paso(nombre, salida, *args):
    """Ejecuta el paso ``nombre`` de ``src.runners.tfm_experimentos`` si ``salida`` no existe (o si REHACER)."""
    from src.runners import tfm_experimentos as tx
    if REHACER or not Path(salida).exists():
        tx.main([nombre, *map(str, args)])
    else:
        print(f'«{nombre}»: ya calculado ({_rel(salida)}). Pon _entorno.REHACER = True para repetirlo.')


def tabla(ruta, **kw):
    import pandas as pd
    return pd.read_csv(ruta, **kw)


def barras(df, valor, etiqueta, titulo='', unidad='m', ax=None):
    """Barras horizontales de una sola serie, ordenadas (menor arriba), con el valor escrito al lado."""
    d = df.sort_values(valor, ascending=False)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1))
    ax.barh(d[etiqueta].astype(str), d[valor], color=COLOR, height=0.6)
    for y, v in enumerate(d[valor]):
        ax.text(v, y, f' {v:.1f} {unidad}', va='center', fontsize=8, color='#52514e')
    ax.set_title(titulo, loc='left', fontsize=10)
    ax.grid(axis='y', visible=False)
    plt.tight_layout()
    return ax


def imagen(ruta, ancho=None):
    """Muestra un PNG guardado (figuras de control y mosaicos)."""
    try:
        from IPython.display import Image, display
        display(Image(filename=str(ruta), width=ancho))
    except ImportError:
        img = plt.imread(str(ruta))
        plt.figure(figsize=(14, 14 * img.shape[0] / img.shape[1]))
        plt.imshow(img)
        plt.axis('off')
        plt.show()


print(f'Conjunto: DATA/{CONJUNTO} · escenario «{os.environ["BOYAS_ESCENARIO"]}» · resultados en {_rel(RUTA_RESULTADOS)}')

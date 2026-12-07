"""Protocolos de entrenamiento y prueba por campaña, SIN aumento de datos."""
import time

import numpy as np
import pandas as pd

from ..config import C_SONIDO, SEMILLA
from ..models.localization import combinacion as cb
from ..models.localization.lineas_base import CentroRed, MediaEntrenamiento
from ..models.localization.localizacion import LocalizadorFisico, ModeloML
from ..models.localization.retardo_aprendido import MAX_CORR_S, pares_evento
from . import evaluacion as evl
from .registro import ET, ET_RETARDO, GB, MLP

PROTOCOLOS = ('loeo', '80_20', '80_20_lt10')
N_REPETICIONES = 50
FRACCION_TRAIN = 0.8
UMBRAL_LIMPIO_M = 10.0
N_MIN_REPARTO = 5
_PARES = {}


def _pares(ev):
    """Pares (i, j, x, centro) del evento, en caché por id (solo dependen de las dos boyas del par)."""
    boyas = set(int(b) + 1 for b in np.flatnonzero(ev['registrada']))
    c = _PARES.setdefault(ev['id'], {})
    if not {(i, j) for i in boyas for j in boyas if i < j} <= set(c):
        c.update({(i, j): (x, ce) for i, j, x, ce in pares_evento(ev)})
    return {p: v for p, v in c.items() if p[0] in boyas and p[1] in boyas}


class ConRetardosAprendidos:
    """Envuelve un localizador: le pasa retardos corregidos por un estimador entrenado SOLO con los pares reales de los eventos de entrenamiento (sin aumento)."""

    def __init__(self, base, fabrica=ET_RETARDO):
        self.base, self.fabrica = base, fabrica

    def ajustar(self, eventos):
        X, y = [], []
        for ev in eventos:
            P, p = np.asarray(ev['pos_boyas_ne'], float), np.asarray(ev['impacto_ne'], float)
            for (i, j), (x, c) in _pares(ev).items():
                X.append(x)
                y.append((np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / C_SONIDO - c)
        self.modelo_ = self.fabrica().fit(np.array(X), np.array(y))
        self.base.ajustar(eventos)
        return self

    def predecir(self, ev):
        pares = _pares(ev)
        if not pares:
            return self.base.predecir(ev)
        X = np.array([x for x, _ in pares.values()])
        corr = np.clip(self.modelo_.predict(X), -MAX_CORR_S, MAX_CORR_S)
        tau = {p: c + d for (p, (_, c)), d in zip(pares.items(), corr)}
        return self.base.predecir(dict(ev, id=f"{ev['id']}~apr", tau=tau))


def modelos():
    """Todos los modelos sin aumento: {nombre: fábrica}."""
    return {
        'Centro de la red': CentroRed,
        'Media de entrenamiento': MediaEntrenamiento,
        'Físico': lambda: LocalizadorFisico('env_gcc', False),
        'Físico robusto': lambda: LocalizadorFisico('env_gcc', True),
        'ET directo': lambda: ModeloML('et', ET),
        'GB directo': lambda: ModeloML('gb', GB),
        'MLP directo': lambda: ModeloML('mlp', MLP),
        'ET con físico': lambda: ModeloML('etf', ET, con_fisico=True),
        'Híbrido ET': lambda: ModeloML('hib', ET, modo='correccion'),
        'Híbrido MLP': lambda: ModeloML('hibm', MLP, modo='correccion'),
        'S4 · bayesiano': cb.LocalizadorBayesiano,
        'Físico + retardos aprendidos': lambda: ConRetardosAprendidos(LocalizadorFisico('env_gcc', True)),
        'Bayesiano + retardos aprendidos': lambda: ConRetardosAprendidos(cb.LocalizadorBayesiano()),
    }


def _predecir(fabrica, eventos, train, test):
    m = fabrica()
    m.ajustar([eventos[i] for i in train])
    out = {}
    for e in test:
        p = m.predecir(evl.preparar_evento(eventos[e], eventos[e]['registrada'], ocultar_etiqueta=True))
        if p is None or not np.all(np.isfinite(p)):          # respaldo: centro de la red
            p = np.nanmean(eventos[e]['pos_boyas_ne'][eventos[e]['registrada']], 0)
        out[e] = float(np.hypot(*(np.asarray(p) - eventos[e]['impacto_ne'])))
    return out


def particiones(ids, protocolo, repeticiones=N_REPETICIONES, semilla=SEMILLA):
    """Lista de (repetición, train, test)."""
    ids = list(ids)
    if protocolo == 'loeo':
        return [(k, [i for i in ids if i != e], [e]) for k, e in enumerate(ids)]
    rng = np.random.default_rng(semilla)
    n_test = max(1, int(round((1 - FRACCION_TRAIN) * len(ids))))
    out = []
    for r in range(repeticiones):
        perm = list(rng.permutation(ids))
        out.append((r, perm[n_test:], perm[:n_test]))
    return out


def evaluar(eventos, ids, protocolo, fabricas, repeticiones=N_REPETICIONES, verbose=True):
    """Errores de prueba: DataFrame (modelo, repeticion, id, error_m)."""
    filas, t0 = [], time.time()
    parts = particiones(ids, protocolo, repeticiones)
    for nombre, f in fabricas.items():
        for r, train, test in parts:
            for e, err in _predecir(f, eventos, train, test).items():
                filas.append(dict(modelo=nombre, repeticion=r, id=e, error_m=err))
        if verbose:
            print(f'    {nombre}: {time.time() - t0:.0f} s')
    return pd.DataFrame(filas)


def resumen(E):
    g = E.groupby('modelo').error_m
    return pd.DataFrame(dict(n=g.size(), eventos=E.groupby('modelo').id.nunique(), media=g.mean(), dt=g.std(),
                             mediana=g.median(), p90=g.quantile(0.9), lt10_pct=g.apply(lambda s: 100 * (s < 10).mean())))


def ejecutar(eventos_por_campana, fabricas=None, repeticiones=N_REPETICIONES, verbose=True):
    """Los 9 experimentos (3 campañas x 3 protocolos)."""
    fabricas = fabricas or modelos()
    errores, tablas = [], []
    for camp, (eventos, ids) in eventos_por_campana.items():
        loeo = None
        for prot in PROTOCOLOS:
            if verbose:
                print(f'  {camp} · {prot}')
            sub = ids
            if prot == '80_20_lt10':
                fis = loeo[loeo.modelo == 'Físico robusto'].set_index('id').error_m
                sub = [i for i in ids if fis[i] < UMBRAL_LIMPIO_M]
                if len(sub) < N_MIN_REPARTO:
                    tablas.append(pd.DataFrame(dict(modelo=list(fabricas), campana=camp, protocolo=prot,
                                                    n=0, eventos=len(sub))))
                    if verbose:
                        print(f'    solo {len(sub)} eventos < {UMBRAL_LIMPIO_M:.0f} m: no se puede repartir')
                    continue
            E = evaluar(eventos, sub, prot, fabricas, repeticiones, verbose=False)
            if prot == 'loeo':
                loeo = E
            errores.append(E.assign(campana=camp, protocolo=prot))
            tablas.append(resumen(E).reset_index().assign(campana=camp, protocolo=prot, eventos_conjunto=len(sub)))
    return pd.concat(errores, ignore_index=True), pd.concat(tablas, ignore_index=True)


def tabla_ancha(T, campanas=('historico', 'mayo', 'julio', 'todas')):
    """Celdas «media ± DT (mediana)» con columnas campaña x protocolo."""
    T = T.copy()
    T['celda'] = [f'{a:.1f} ± {b:.1f} ({c:.1f})' if n else '—'
                  for a, b, c, n in zip(T.get('media', np.nan), T.get('dt', np.nan), T.get('mediana', np.nan), T.n)]
    W = T.pivot_table(index='modelo', columns=['campana', 'protocolo'], values='celda', aggfunc='first')
    cols = [(c, p) for c in campanas for p in PROTOCOLOS if (c, p) in W.columns]
    orden = list(modelos())
    return W[cols].reindex([m for m in orden if m in W.index])

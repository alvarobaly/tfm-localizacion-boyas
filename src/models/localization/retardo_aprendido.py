"""Estimador de retardos aprendido."""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from ...config import C_SONIDO, RUTA_RESULTADOS, SEMILLA
from ...preprocessing.signal_algorithms.retardos import correlacion, llegada_envolvente, ventana
from ...preprocessing.signal_algorithms.senal import envolvente, limpiar, prefiltrar

MAX_CORR_S = 0.015
PASO_S = 0.00025
REJILLA_S = np.arange(-MAX_CORR_S, MAX_CORR_S + PASO_S / 2, PASO_S)      # 121 puntos


def _curva(a, b, fs, phat):
    lags, cc = correlacion(a, b, fs, MAX_CORR_S + 2 / fs, phat=phat)
    return np.interp(REJILLA_S, lags, cc)


def pares_evento(ev):
    """[(i, j, x, centro)] para los pares de boyas registradas del evento."""
    boyas = list(np.flatnonzero(ev['registrada']) + 1)
    fs = {b: float(ev['fs'][b - 1]) for b in boyas}
    s = {b: prefiltrar(limpiar(ev['audio'][b - 1]), fs[b]) for b in boyas}
    t = {b: llegada_envolvente(s[b], fs[b], filtrar=False) for b in boyas}
    out = []
    for k, i in enumerate(boyas):
        for j in boyas[k + 1:]:
            a = ventana(s[i], fs[i], t[i])
            b = ventana(s[j], fs[j], t[j], fs_destino=fs[i])
            ea, eb = envolvente(a, fs[i]), envolvente(b, fs[i])
            x = np.concatenate([_curva(a, b, fs[i], True), _curva(a, b, fs[i], False),
                                _curva(ea - ea.mean(), eb - eb.mean(), fs[i], False)])
            out.append((int(i), int(j), x.astype(np.float32), float(t[j] - t[i])))
    return out


def pares_reales(eventos):
    """Tabla de pares de los eventos reales (con su retardo verdadero, solo para entrenar y evaluar)."""
    filas = []
    for eid, ev in eventos.items():
        P, p = np.asarray(ev['pos_boyas_ne'], float), np.asarray(ev['impacto_ne'], float)
        for i, j, x, c in pares_evento(ev):
            tau = (np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / C_SONIDO
            filas.append(dict(tipo='real', id=eid, origenes=frozenset({eid}), campana=ev['campana'], i=i, j=j,
                              centro=c, tau=tau, x=x))
    return pd.DataFrame(filas)


def _ajustar(P, mascara, fabrica):
    X = np.stack(P.x.values[mascara])
    return fabrica().fit(X, (P.tau - P.centro).values[mascara])


def _predecir(modelo, P, mascara):
    return P.centro.values[mascara] + np.clip(modelo.predict(np.stack(P.x.values[mascara])), -MAX_CORR_S, MAX_CORR_S)


def validacion_cruzada(P, ids, fabrica, usar_reales=True, k=11, semilla=SEMILLA):
    """Retardo aprendido de cada par REAL de `ids` con CV de k bloques por evento, sin fuga."""
    ids = np.array(list(ids))
    pred = pd.Series(np.nan, index=P.index)
    k = min(k, len(ids))
    for tr, te in KFold(k, shuffle=True, random_state=semilla).split(ids):
        train, test = set(ids[tr]), set(ids[te])
        m_tr = (P.tipo == 'sint') & P.origenes.apply(lambda o: o <= train)
        if usar_reales:
            m_tr |= (P.tipo == 'real') & P.id.isin(train)
        m_te = (P.tipo == 'real') & P.id.isin(test)
        if not m_tr.any() or not m_te.any():
            continue
        modelo = _ajustar(P, m_tr.values, fabrica)
        pred[m_te] = _predecir(modelo, P, m_te.values)
    return pred


def entrenar_y_predecir(P, train, test, fabrica, usar_reales=True):
    """Modelo entrenado con los sintéticos cuyos orígenes están en `train` (y los pares reales de `train`)."""
    tr = set(train)
    m_tr = (P.tipo == 'sint') & P.origenes.apply(lambda o: o <= tr)
    if usar_reales:
        m_tr |= (P.tipo == 'real') & P.id.isin(tr)
    m_te = (P.tipo == 'real') & P.id.isin(set(test))
    modelo = _ajustar(P, m_tr.values, fabrica)
    R = P[m_te].assign(aprendido=_predecir(modelo, P, m_te.values))
    return taus_por_evento(R)


def taus_por_evento(R, columna='aprendido'):
    """{id: {(i, j): tau}} desde una tabla de pares reales con la columna de retardos."""
    R = R[R[columna].notna()]
    return {i: {(int(a), int(b)): float(t) for a, b, t in zip(g.i, g.j, g[columna])} for i, g in R.groupby('id')}


def ruta_pares():
    return RUTA_RESULTADOS / 'aumento' / 'pares_retardo.pkl'

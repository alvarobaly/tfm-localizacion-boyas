"""Fiabilidad de cada localización y curva error-cobertura."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from ..config import C_SONIDO, SEMILLA
from ..models.localization.localizacion import LocalizadorFisico

INDICADORES = ('rms_ms', 'gdop', 'n_boyas', 'desacuerdo_m', 'aprendida')
COBERTURAS = (100, 90, 80, 70, 50)
MAYOR_PEOR = dict(rms_ms=True, gdop=True, n_boyas=False, desacuerdo_m=True, aprendida=True)


def gdop(pos, P, boyas):
    """GDOP TDOA en `pos` con las boyas `boyas` (numeradas desde 1); la primera es la de referencia."""
    if pos is None or len(boyas) < 3:
        return np.nan
    u = np.array([(pos - P[b - 1]) / max(np.hypot(*(pos - P[b - 1])), 1e-6) for b in boyas])
    J = u[1:] - u[0]
    try:
        return float(np.sqrt(np.trace(np.linalg.inv(J.T @ J))))
    except np.linalg.LinAlgError:
        return np.inf


def indicadores_evento(ev, pred_hibrido=None, tecnica='env_gcc'):
    """Indicadores sin etiqueta de un evento (diccionario)."""
    f = LocalizadorFisico(tecnica, robusto=True)
    pos, boyas = f.localizar(ev)
    P = np.asarray(ev['pos_boyas_ne'], float)
    d = dict(id=ev['id'], n_boyas=len(boyas), rms_ms=f.residuo_rms(ev) * 1e3 if pos is not None else np.nan,
             gdop=gdop(pos, P, boyas))
    if pred_hibrido is not None and pos is not None:
        d['desacuerdo_m'] = float(np.hypot(*(np.asarray(pred_hibrido, float) - pos)))
    else:
        d['desacuerdo_m'] = np.nan
    return d


def tabla_indicadores(eventos, ids, hibrido):
    """Indicadores de fiabilidad sin etiqueta de cada evento."""
    h = hibrido.set_index('id')
    filas = [indicadores_evento(eventos[i], h.loc[i, ['pred_n', 'pred_e']].to_numpy(float) if i in h.index else None)
             for i in ids]
    return pd.DataFrame(filas)


def fiabilidad_aprendida(ind, errores, semilla=SEMILLA):
    """Error previsto (m) de cada evento con un ExtraTrees entrenado SOLO con los demás eventos (LOEO)."""
    X = ind.set_index('id')[['rms_ms', 'gdop', 'n_boyas', 'desacuerdo_m']].astype(float)
    X = X.fillna(X.max())
    y = np.log(errores.reindex(X.index).astype(float).clip(lower=0.5))
    out = {}
    for e in X.index:
        m = ExtraTreesRegressor(300, min_samples_leaf=3, random_state=semilla).fit(X.drop(e), y.drop(e))
        out[e] = float(np.exp(m.predict(X.loc[[e]])[0]))
    return pd.Series(out, name='aprendida')


def curva_cobertura(err, puntuacion, mayor_peor=True):
    """Ordena por fiabilidad y devuelve, para k = 1..n eventos entregados, cobertura y métricas de los entregados."""
    d = pd.DataFrame(dict(err=err, s=puntuacion)).dropna(subset=['err'])
    s = d.s.fillna(np.inf if mayor_peor else -np.inf)
    d = d.assign(s=s).sort_values('s', ascending=mayor_peor, kind='mergesort')
    filas = []
    for k in range(1, len(d) + 1):
        e = d.err.iloc[:k]
        filas.append(dict(entregados=k, cobertura_pct=100 * k / len(d), mediana_m=e.median(), media_m=e.mean(),
                          p90_m=e.quantile(0.9), lt10_pct=100 * (e < 10).mean()))
    return pd.DataFrame(filas)


def resumen_coberturas(err, ind, coberturas=COBERTURAS):
    """Tabla indicador x cobertura (mediana, media y % < 10 m de los entregados) + correlación de Spearman."""
    filas = []
    I = ind.set_index('id').reindex(err.index)
    for c in [c for c in INDICADORES if c in I]:
        cur = curva_cobertura(err, I[c], MAYOR_PEOR[c])
        rho = spearmanr(I[c], err, nan_policy='omit').statistic * (1 if MAYOR_PEOR[c] else -1)
        for cov in coberturas:
            k = max(1, int(np.ceil(cov / 100 * len(cur))))
            r = cur.iloc[k - 1]
            filas.append(dict(indicador=c, spearman=rho, cobertura_pct=cov, entregados=int(r.entregados),
                              mediana_m=r.mediana_m, media_m=r.media_m, p90_m=r.p90_m, lt10_pct=r.lt10_pct))
    return pd.DataFrame(filas)

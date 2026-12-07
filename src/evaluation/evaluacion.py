"""Protocolo de evaluación."""
import json
import time

import numpy as np
import pandas as pd

from ..config import RUTA_DATOS, RUTA_RESULTADOS, SEMILLA

CAMPOS_ETIQUETA = ('impacto_ne', 'dist_centro_m', 'dentro_red', 'tau_verdadero')


def preparar_evento(ev, mascara, ocultar_etiqueta=False):
    """Copia del evento con solo las boyas de `mascara` (y, si se pide, sin etiqueta)."""
    e = dict(ev)
    reg = np.asarray(ev['registrada'], bool) & np.asarray(mascara, bool)
    e['registrada'] = reg
    e['pos_boyas_ne'] = np.where(reg[:, None], np.asarray(ev['pos_boyas_ne'], float), np.nan)
    if ocultar_etiqueta:
        for k in CAMPOS_ETIQUETA:
            e.pop(k, None)
    return e


def cargar_escenarios(ruta_datos=RUTA_DATOS, carpeta=RUTA_RESULTADOS / 'sincronizacion'):
    """(adm, des) de la sincronización; si no existen, se calculan y se guardan."""
    from ..preprocessing import calidad
    if (carpeta / 'eventos_admisibles.csv').exists():
        adm, des = calidad.cargar(carpeta)
        if 'en_poligono' in adm:
            return adm, des
    from ..preprocessing.datos import Dataset
    ds = Dataset(ruta_datos)
    des = calidad.analizar_sincronizacion(ds)
    adm = calidad.eventos_escenarios(ds, des)
    calidad.guardar(des, adm, carpeta)
    return adm, des


def cargar_eventos(escenario='admisibles', ruta_datos=RUTA_DATOS):
    """Eventos del escenario ya preparados (solo con sus boyas)."""
    from ..preprocessing import calidad
    from ..preprocessing.datos import Dataset
    ds = Dataset(ruta_datos)
    adm, des = cargar_escenarios(ruta_datos)
    ids = calidad.ids_escenario(adm, escenario)
    eventos = {i: preparar_evento(ds.evento(i), calidad.mascara_escenario(ds.evento(i), des, escenario)) for i in ids}
    return eventos, ids, adm, des, ds


def _fila(ev, pred):
    aceptado = pred is not None and np.all(np.isfinite(pred))
    real = np.asarray(ev['impacto_ne'])
    return dict(id=ev['id'], campana=ev['campana'], zona=ev.get('zona'), dentro_red=bool(ev.get('dentro_red', False)),
                n_boyas=int(np.sum(ev['registrada'])), real_n=real[0], real_e=real[1],
                pred_n=pred[0] if aceptado else np.nan, pred_e=pred[1] if aceptado else np.nan, aceptado=aceptado,
                error_m=float(np.hypot(*(np.asarray(pred) - real))) if aceptado else np.nan)


def loeo_eventos(fabrica, eventos, ids=None, nombre='metodo', escenario='admisibles', verbose=False):
    """Dejar un evento fuera sobre eventos ya preparados. `fabrica()` crea un método nuevo en cada iteración."""
    ids = list(ids or eventos)
    filas, t0 = [], time.time()
    for k, e in enumerate(ids):
        m = fabrica()
        m.ajustar([eventos[i] for i in ids if i != e])
        pred = m.predecir(preparar_evento(eventos[e], eventos[e]['registrada'], ocultar_etiqueta=True))
        filas.append(_fila(eventos[e], pred))
        if verbose and (k + 1) % 10 == 0:
            print(f'  {nombre}: {k + 1}/{len(ids)} ({time.time() - t0:.0f} s)')
    r = pd.DataFrame(filas)
    r.attrs.update(metodo=nombre, escenario=escenario)
    return r


def loeo(fabrica, ds, adm, des, escenario='admisibles', nombre='metodo', guardar=True, verbose=False):
    """LOEO sobre los eventos del escenario (los prepara a partir del Dataset)."""
    from ..preprocessing import calidad
    ids = calidad.ids_escenario(adm, escenario)
    eventos = {i: preparar_evento(ds.evento(i), calidad.mascara_escenario(ds.evento(i), des, escenario)) for i in ids}
    r = loeo_eventos(fabrica, eventos, ids, nombre, escenario, verbose)
    if guardar:
        guardar_resultado(r, nombre, escenario)
    return r


def con_respaldo(res, respaldo, metodo=None):
    """Sustituye las predicciones rehusadas por las del respaldo (normalmente, el centro de la red)."""
    r = res.copy()
    b = respaldo.set_index('id')
    falta = ~r.aceptado.astype(bool).to_numpy()
    r['respaldo'] = falta
    if falta.any():
        for c in ('pred_n', 'pred_e', 'error_m'):
            if c in b:
                r[c] = r[c].astype(float)
                r.loc[falta, c] = r.loc[falta, 'id'].map(b[c]).astype(float).to_numpy()
    r['aceptado'] = True
    r.attrs.update(res.attrs)
    if metodo:
        r.attrs['metodo'] = metodo
    return r


def metricas(res):
    e = res.loc[res.aceptado.astype(bool), 'error_m']
    return dict(n=len(res), cobertura_pct=100 * len(e) / max(len(res), 1), mediana_m=e.median(), media_m=e.mean(),
                dt_m=e.std(ddof=1) if len(e) > 1 else np.nan, p90_m=e.quantile(0.9), max_m=e.max(),
                **{'<20m_%': 100 * (e < 20).mean(), '<10m_%': 100 * (e < 10).mean()})


def tabla_metricas(resultados, por=None):
    """Tabla de métricas de cada método (opcionalmente, por grupo)."""
    filas = []
    for k, r in resultados.items():
        if por is None:
            filas.append(dict(metodo=k, **metricas(r)))
        else:
            for g, s in r.groupby(por):
                filas.append(dict(metodo=k, **{por: g}, **metricas(s)))
    return pd.DataFrame(filas)


def holm(p):
    """Corrección de Holm."""
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    acumulado = 0.0
    for k, i in enumerate(orden):
        acumulado = max(acumulado, min(1.0, (m - k) * p[i]))
        adj[i] = acumulado
    return adj, adj < 0.05


def contraste(a, b, nombre_a='a', nombre_b='b'):
    """Wilcoxon emparejado por evento (solo los eventos que aceptan los dos)."""
    from scipy.stats import wilcoxon
    x = a.set_index('id').error_m
    y = b.set_index('id').error_m
    comunes = x.dropna().index.intersection(y.dropna().index)
    d = x[comunes] - y[comunes]
    p = wilcoxon(x[comunes], y[comunes]).pvalue if (d != 0).any() else 1.0
    return dict(contraste=f'{nombre_a} vs {nombre_b}', n=len(comunes), mediana_dif_m=d.median(),
                a_mejor_en=f'{(d < 0).sum()}/{len(d)}', p=p)


def tabla_contrastes(resultados, pares):
    c = pd.DataFrame([contraste(resultados[a], resultados[b], a, b) for a, b in pares])
    c['p_holm'], c['significativa'] = holm(c.p)
    return c


def bootstrap_mediana(e, n=10000, semilla=SEMILLA):
    rng = np.random.default_rng(semilla)
    e = np.asarray(e, float)
    meds = np.median(rng.choice(e, size=(n, e.size), replace=True), axis=1)
    return np.quantile(meds, [0.025, 0.975])


def guardar_resultado(res, nombre, escenario='admisibles', parametros=None, carpeta=RUTA_RESULTADOS / 'experimentos'):
    carpeta.mkdir(parents=True, exist_ok=True)
    res.to_csv(carpeta / f'{nombre}__{escenario}.csv', index=False)
    info = dict(metodo=nombre, escenario=escenario, semilla=SEMILLA, fecha=time.strftime('%Y-%m-%d %H:%M'),
                parametros=parametros or {}, metricas={k: float(v) for k, v in metricas(res).items()})
    (carpeta / f'{nombre}__{escenario}.json').write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return carpeta / f'{nombre}__{escenario}.csv'


def cargar_resultado(nombre, escenario='admisibles', carpeta=RUTA_RESULTADOS / 'experimentos'):
    r = pd.read_csv(carpeta / f'{nombre}__{escenario}.csv')
    r.attrs.update(metodo=nombre, escenario=escenario)
    return r

"""Sincronización de las boyas y escenarios de evaluación."""
import numpy as np
import pandas as pd

from ..config import (C_SONIDO, EVENTOS_ETIQUETA_DUDOSA, K_SIGMA_UMBRAL, RUTA_RESULTADOS, TOLERANCIA_POLIGONO_M,
                      UMBRAL_MIN_S,
                      UMBRAL_SINCRONIA_S)
from .signal_algorithms.retardos import llegadas

ESCENARIOS = ('todos', 'admisibles', 'dudosos')
MARGEN_COTA_S = 0.010
TOL_SEGUNDO_S = 0.050


def _violaciones(t, P, boyas, c=C_SONIDO):
    return [(i, j) for k, i in enumerate(boyas) for j in boyas[k + 1:]
            if abs(t[j] - t[i]) > np.hypot(*(P[i] - P[j])) / c + MARGEN_COTA_S]


def _prediccion_ok(t, P, b, otras, c=C_SONIDO):
    """Con 3 o más boyas coherentes, ¿la llegada de b cae cerca de la que predicen las demás?."""
    if len(otras) < 3:
        return True
    from ..models.localization.localizacion import multilaterar
    tau = {(i + 1, j + 1): t[j] - t[i] for k, i in enumerate(otras) for j in otras[k + 1:]}
    p = multilaterar(P, tau, c)
    t0 = np.median([t[i] - np.hypot(*(p - P[i])) / c for i in otras])
    return abs(t[b] - (t0 + np.hypot(*(p - P[b])) / c)) <= TOL_SEGUNDO_S


def _mayor_coherente(t, P, boyas, c=C_SONIDO):
    """Mayor conjunto de boyas que cumplen la cota física entre todas ellas."""
    from itertools import combinations
    for k in range(len(boyas), 1, -1):
        for sub in combinations(boyas, k):
            if not _violaciones(t, P, list(sub), c):
                return list(sub)
    return boyas[:1]


def correcciones_segundo_gps(ev, c=C_SONIDO):
    """{boya (1..5): corrección en s (±1)} para un evento, SIN usar la etiqueta."""
    from itertools import product
    t = llegadas(ev, 'envolvente')
    P = np.asarray(ev['pos_boyas_ne'], float)
    boyas = [int(b) for b in np.flatnonzero(ev['registrada'])]
    base = len(_mayor_coherente(t, P, boyas, c))
    mejor = (base, 0, {})
    for desp in product((0.0, -1.0, 1.0), repeat=len(boyas)):
        n_corr = sum(d != 0 for d in desp)
        if n_corr == 0 or n_corr > len(boyas) - 2:
            continue
        t2 = t.copy()
        for b, d in zip(boyas, desp):
            t2[b] += d
        nucleo = _mayor_coherente(t2, P, boyas, c)
        corr = {b: d for b, d in zip(boyas, desp) if d != 0}
        if not set(corr) <= set(nucleo):
            continue
        if not all(_prediccion_ok(t2, P, b, [o for o in nucleo if o != b], c) for b in corr):
            continue
        if (len(nucleo), -n_corr) > (mejor[0], -mejor[1]) and len(nucleo) > base:
            mejor = (len(nucleo), n_corr, corr)
    return {b + 1: float(s) for b, s in mejor[2].items()}


def detectar_segundo_gps(ds, guardar=True):
    """Correcciones de segundo GPS de todos los eventos (sin etiqueta)."""
    filas = []
    for eid in ds.ids:
        ev = ds.evento(eid, corregir=False)
        filas += [dict(id=eid, boya=b, correccion_s=s) for b, s in correcciones_segundo_gps(ev).items()]
    C = pd.DataFrame(filas, columns=['id', 'boya', 'correccion_s'])
    if guardar:
        C.to_csv(ds.ruta / 'correcciones_reloj.csv', index=False)
        ds.recargar_correcciones()
    return C


def aplicar_correccion(audio, fs, s):
    """Desplaza una grabación s segundos (entero de muestras)."""
    x = np.asarray(audio, dtype=np.float32)
    ok = np.isfinite(x)
    y = x[ok].astype(np.float64)
    k = int(round(s * fs))
    if k == 0 or abs(k) >= y.size:
        return x
    fondo = y[:max(int(0.2 * fs), 1)]
    relleno = np.resize(fondo - fondo.mean() + y.mean(), abs(k))
    y = np.concatenate([relleno, y[:-k]]) if k > 0 else np.concatenate([y[-k:], relleno])
    out = x.copy()
    out[ok] = y
    return out


def t0_consenso(residuos, tol=UMBRAL_SINCRONIA_S):
    """Instante de emisión en el que coinciden más boyas (empate: menor dispersión)."""
    r = np.asarray(residuos, float)
    r = r[np.isfinite(r)]
    mejor = None
    for c in r:
        dentro = r[np.abs(r - c) <= tol]
        clave = (-dentro.size, np.ptp(dentro))
        if mejor is None or clave < mejor[0]:
            mejor = (clave, np.median(dentro))
    return float(mejor[1]) if mejor else np.nan


def _desfases(ds, ids, tol):
    filas = []
    for eid in ids:
        ev = ds.evento(eid)
        t = llegadas(ev, 'envolvente')
        r = np.hypot(*(ev['pos_boyas_ne'] - ev['impacto_ne']).T)
        res = t - r / C_SONIDO
        tc = tol[ev['campana']] if isinstance(tol, dict) else tol
        t0 = t0_consenso(res, tc)
        corr = ds.correcciones.get(eid, {})
        for b in np.flatnonzero(ev['registrada']):
            d = res[b] - t0
            filas.append(dict(id=eid, campana=ev['campana'], zona=ev['zona'], boya=b + 1, r_m=float(r[b]),
                              t_llegada_s=float(t[b]), t0_s=t0, t_ref_s=float(t0 + r[b] / C_SONIDO),
                              correccion_s=float(corr.get(b + 1, 0.0)), desfase_ms=float(d * 1e3),
                              umbral_ms=tc * 1e3, sincronizada=bool(abs(d) <= tc)))
    return pd.DataFrame(filas)


def umbrales_por_campana(des, k=K_SIGMA_UMBRAL, minimo=UMBRAL_MIN_S):
    """Umbral por campaña: max(mínimo, k · 1,4826 · MAD de los desfases), redondeado a 5 ms."""
    out = {}
    for camp, g in des.groupby('campana'):
        x = g.desfase_ms[g.desfase_ms.abs() < 100].values / 1e3
        sigma = 1.4826 * np.median(np.abs(x - np.median(x)))
        out[camp] = round(max(minimo, k * sigma) / 0.005) * 0.005
    return out


def analizar_sincronizacion(ds, ids=None, umbral=None):
    """Desfase de cada boya registrada de cada evento (una fila por evento y boya)."""
    ids = ids or ds.ids
    if umbral is None:
        umbral = umbrales_por_campana(_desfases(ds, ids, UMBRAL_SINCRONIA_S))
    des = _desfases(ds, ids, umbral)
    des['desfase_1s_residual'] = (des.desfase_ms.abs() - 1000).abs() <= 50
    return des


def distancia_poligono(ev):
    """Distancia (m) del impacto al polígono (envolvente convexa) de las boyas registradas: > 0 fuera, <= 0 dentro."""
    from scipy.spatial import ConvexHull
    P = np.asarray(ev['pos_boyas_ne'], float)[np.asarray(ev['registrada'], bool)]
    p = np.asarray(ev['impacto_ne'], float)
    if len(P) < 3:
        return np.inf
    eq = ConvexHull(P).equations
    return float((eq[:, :2] @ p + eq[:, 2]).max())


def eventos_escenarios(ds, des, tolerancia_m=TOLERANCIA_POLIGONO_M):
    """Una fila por evento utilizable con el número de boyas sincronizadas y la pertenencia a cada escenario."""
    filas = []
    for eid in ds.ids:
        d = des[des.id == eid]
        dudosa = eid in EVENTOS_ETIQUETA_DUDOSA
        n_sinc = int(d.sincronizada.sum())
        dp = distancia_poligono(ds.evento(eid))
        filas.append(dict(id=eid, campana=ds.eventos.loc[eid, 'campana'], zona=ds.eventos.loc[eid, 'zona'],
                          n_boyas=len(d), n_sincronizadas=n_sinc, n_corregidas=int((d.correccion_s != 0).sum()),
                          etiqueta_dudosa=dudosa, dentro_red=bool(ds.eventos.loc[eid, 'dentro_red']),
                          dist_poligono_m=round(dp, 2), en_poligono=bool(dp <= tolerancia_m),
                          en_todos=not dudosa, en_admisibles=(not dudosa) and n_sinc >= 3))
    return pd.DataFrame(filas)


def diagnostico_desfases(des, metadatos=None):
    """Resumen de las boyas desincronizadas por zona y boya."""
    malas = des[~des.sincronizada]
    R = malas.groupby(['zona', 'boya']).desfase_ms.agg(n='size', mediana_ms='median',
                                                      min_ms='min', max_ms='max').reset_index()
    tot = des.groupby(['zona', 'boya']).size().rename('registros')
    R = R.merge(tot.reset_index(), on=['zona', 'boya'])
    if metadatos is not None:
        m = malas.merge(metadatos, on=['id', 'boya'])
        m['fase_pps_ms'] = m.Counter / m.Avg_counter * 1e3
        corr = {k: (np.corrcoef(g.fase_pps_ms, g.desfase_ms)[0, 1] if len(g) >= 5 else np.nan,
                    np.polyfit(g.fase_pps_ms, g.desfase_ms, 1)[0] if len(g) >= 5 else np.nan)
                for k, g in m.groupby(['zona', 'boya'])}
        R['corr_fase_pps'] = [corr.get((z, b), (np.nan, np.nan))[0] for z, b in zip(R.zona, R.boya)]
        R['pendiente_fase_pps'] = [corr.get((z, b), (np.nan, np.nan))[1] for z, b in zip(R.zona, R.boya)]
    return R


def ids_escenario(adm, escenario):
    if escenario == 'todos':
        return adm.loc[adm.en_todos, 'id'].tolist()
    if escenario == 'admisibles':
        return adm.loc[adm.en_admisibles, 'id'].tolist()
    if escenario == 'poligono':
        return adm.loc[adm.en_poligono, 'id'].tolist()
    if escenario == 'dudosos':
        return adm.loc[adm.etiqueta_dudosa, 'id'].tolist()
    raise ValueError(f'Escenario desconocido: {escenario}')


def mascara_escenario(ev, des, escenario):
    """Boyas que ve un método en el escenario."""
    reg = np.asarray(ev['registrada'], bool).copy()
    if escenario == 'admisibles':
        d = des[des.id == ev['id']]
        sinc = np.zeros_like(reg)
        sinc[d.boya.values[d.sincronizada.values] - 1] = True
        reg &= sinc
    return reg


def guardar(des, adm, carpeta=RUTA_RESULTADOS / 'sincronizacion'):
    carpeta.mkdir(parents=True, exist_ok=True)
    des.to_csv(carpeta / 'desfases_boyas.csv', index=False)
    adm.to_csv(carpeta / 'eventos_admisibles.csv', index=False)
    return carpeta


def cargar(carpeta=RUTA_RESULTADOS / 'sincronizacion'):
    return (pd.read_csv(carpeta / 'eventos_admisibles.csv'), pd.read_csv(carpeta / 'desfases_boyas.csv'))

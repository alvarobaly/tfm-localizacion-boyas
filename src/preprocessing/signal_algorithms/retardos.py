"""Estimación de retardos entre boyas a partir del audio."""
import numpy as np
import pandas as pd

from ...config import C_SONIDO
from .senal import envolvente, limpiar, prefiltrar

TECNICAS = ('umbral', 'envolvente', 'xcorr', 'gcc_phat', 'env_gcc')
FRACCION_LLEGADA = 0.2
MARGEN_COTA_S = 0.020
VENTANA_FINA_S = (0.05, 0.25)
REFINADO_S = 0.010


def llegada_envolvente(x, fs, fraccion=FRACCION_LLEGADA, filtrar=True):
    """Instante (s desde el inicio del registro) en que la envolvente cruza por primera vez el umbral fondo + `fraccion` · (pico - fondo), con el fondo como mediana de la envolvente."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    xf = prefiltrar(x, fs) if filtrar else x
    e = envolvente(xf, fs)
    fondo = float(np.median(e))
    umbral = fondo + fraccion * (float(e.max()) - fondo)
    return float(np.flatnonzero(e >= umbral)[0]) / fs


def llegada_umbral(x, fs, k=10.0):
    xf = prefiltrar(x, fs)
    mad = np.median(np.abs(xf - np.median(xf))) + 1e-15
    i = np.flatnonzero(np.abs(xf) > k * mad)
    return i[0] / fs if i.size else np.nan


def llegadas(ev, tecnica='envolvente'):
    """Llegada de cada boya registrada (s), NaN en las no registradas."""
    f = llegada_umbral if tecnica == 'umbral' else llegada_envolvente
    out = np.full(len(ev['registrada']), np.nan)
    for b in np.flatnonzero(ev['registrada']):
        out[b] = f(limpiar(ev['audio'][b]), float(ev['fs'][b]))
    return out


def _sub_muestra(cc, k):
    """Ajuste parabólico del máximo de cc en k."""
    if 0 < k < len(cc) - 1:
        a, b, c = cc[k - 1], cc[k], cc[k + 1]
        d = a - 2 * b + c
        return k + (0.5 * (a - c) / d if d != 0 else 0.0)
    return float(k)


def correlacion(a, b, fs, max_lag_s, phat=True):
    """Curva de correlación de b respecto a a (retardo positivo: b llega después) en ±max_lag_s."""
    n = a.size + b.size
    nfft = 1 << (n - 1).bit_length()
    A, B = np.fft.rfft(a, nfft), np.fft.rfft(b, nfft)
    R = B * np.conj(A)
    if phat:
        R = R / (np.abs(R) + 1e-12)
    cc = np.fft.irfft(R, nfft)
    m = min(int(np.ceil(max_lag_s * fs)), nfft // 2 - 1)
    cc = np.concatenate([cc[-m:], cc[:m + 1]])
    if not phat:
        cc = cc / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
    return np.arange(-m, m + 1) / fs, cc


def retardo_correlacion(a, b, fs, max_lag_s, phat=True):
    lags, cc = correlacion(a, b, fs, max_lag_s, phat)
    k = int(np.argmax(cc))
    return (_sub_muestra(cc, k) - (len(cc) - 1) / 2) / fs


def ventana(x, fs, t0, antes=VENTANA_FINA_S[0], despues=VENTANA_FINA_S[1], fs_destino=None):
    """Tramo [t0 - antes, t0 + despues] de x; si fs_destino, se remuestrea por interpolación."""
    fs_destino = fs_destino or fs
    t = t0 - antes + np.arange(int(round((antes + despues) * fs_destino))) / fs_destino
    return np.interp(t, np.arange(x.size) / fs, x, left=0.0, right=0.0)


def _distancia(ev, i, j):
    return float(np.hypot(*(ev['pos_boyas_ne'][i - 1] - ev['pos_boyas_ne'][j - 1])))


def tdoa_evento(ev, tecnica='env_gcc'):
    """Retardos de todos los pares de boyas registradas: DataFrame (boya_i, boya_j, tau_s)."""
    boyas = list(np.flatnonzero(ev['registrada']) + 1)
    fs = {b: float(ev['fs'][b - 1]) for b in boyas}
    senales = {b: prefiltrar(limpiar(ev['audio'][b - 1]), fs[b]) for b in boyas}
    filas = []
    if tecnica in ('umbral', 'envolvente', 'env_gcc'):
        t = {b: llegada_umbral(senales[b], fs[b]) if tecnica == 'umbral'
             else llegada_envolvente(senales[b], fs[b], filtrar=False) for b in boyas}
    for k, i in enumerate(boyas):
        for j in boyas[k + 1:]:
            if tecnica in ('umbral', 'envolvente'):
                tau = t[j] - t[i]
            elif tecnica == 'env_gcc':
                a = ventana(senales[i], fs[i], t[i])
                b = ventana(senales[j], fs[j], t[j], fs_destino=fs[i])
                tau = (t[j] - t[i]) + retardo_correlacion(a, b, fs[i], REFINADO_S, phat=True)
            elif tecnica in ('gcc_phat', 'xcorr'):
                cota = _distancia(ev, i, j) / C_SONIDO + MARGEN_COTA_S
                a = senales[i]
                b = np.interp(np.arange(senales[j].size) / fs[i], np.arange(senales[j].size) / fs[j], senales[j])
                tau = retardo_correlacion(a, b, fs[i], cota, phat=tecnica == 'gcc_phat')
            else:
                raise ValueError(f'Técnica desconocida: {tecnica}')
            filas.append(dict(boya_i=i, boya_j=j, tau_s=float(tau)))
    return pd.DataFrame(filas, columns=['boya_i', 'boya_j', 'tau_s'])


def tdoa_dict(ev, tecnica='env_gcc'):
    t = tdoa_evento(ev, tecnica)
    return {(int(i), int(j)): float(v) for i, j, v in zip(t.boya_i, t.boya_j, t.tau_s)}


def error_retardos(estimados, referencia):
    """|tau estimado - referencia| (s) para los pares comunes."""
    return {p: abs(estimados[p] - referencia[p]) for p in estimados if p in referencia}

"""Estimadores de retardo adicionales del capítulo 3 (filtrado wavelet y banda dominante)."""
import numpy as np
from scipy.signal import welch

from ...config import C_SONIDO
from .retardos import (MARGEN_COTA_S, REFINADO_S, llegada_envolvente, retardo_correlacion, ventana)
from .senal import limpiar, pasabanda, prefiltrar

TECNICAS_EXTRA = ('wavelet_xcorr', 'banda_xcorr', 'env_wavelet', 'env_banda')

_H = np.array([0.23037781330885523, 0.7148465705525415, 0.6308807679295904, -0.02798376941698385,
               -0.18703481171888114, 0.030841381835986965, 0.032883011666982945, -0.010597401784997278])
_G = np.array([(-1) ** j * _H[len(_H) - 1 - j] for j in range(len(_H))])
NIVELES = 5


def _analisis(x):
    n = x.size
    idx = (2 * np.arange(n // 2)[:, None] + np.arange(_H.size)[None, :]) % n
    return x[idx] @ _H, x[idx] @ _G


def _sintesis(a, d):
    n = 2 * a.size
    x = np.zeros(n)
    idx = (2 * np.arange(a.size)[:, None] + np.arange(_H.size)[None, :]) % n
    np.add.at(x, idx, a[:, None] * _H[None, :] + d[:, None] * _G[None, :])
    return x


def dwt(x, niveles=NIVELES):
    a, detalles = np.asarray(x, float), []
    for _ in range(niveles):
        a, d = _analisis(a)
        detalles.append(d)
    return a, detalles


def idwt(a, detalles):
    for d in reversed(detalles):
        a = _sintesis(a, d)
    return a


def denoise_wavelet(x, niveles=NIVELES):
    """Umbral suave de Donoho (1995) sobre todos los niveles de detalle."""
    x = np.asarray(x, float)
    m = 2 ** niveles
    n = int(np.ceil(x.size / m) * m)
    xp = np.zeros(n)
    xp[:x.size] = x
    a, ds = dwt(xp, niveles)
    sigma = np.median(np.abs(ds[0])) / 0.6745
    lam = sigma * np.sqrt(2 * np.log(n))
    ds = [np.sign(d) * np.maximum(np.abs(d) - lam, 0.0) for d in ds]
    return idwt(a, ds)[:x.size]


def banda_dominante(a, b, fs, nperseg=1024, caida=0.1, ancho_min=100.0):
    f, p1 = welch(a, fs, nperseg=min(nperseg, a.size))
    _, p2 = welch(b, fs, nperseg=min(nperseg, b.size))
    p = p1 + p2
    ok = (f >= 20) & (f <= 0.45 * fs)
    p = np.where(ok, p, 0.0)
    k = int(np.argmax(p))
    i = j = k
    while i > 0 and p[i - 1] >= caida * p[k]:
        i -= 1
    while j < len(p) - 1 and p[j + 1] >= caida * p[k]:
        j += 1
    f1, f2 = max(f[i], 20.0), min(f[j], 0.45 * fs)
    if f2 - f1 < ancho_min:
        c = 0.5 * (f1 + f2)
        f1, f2 = max(20.0, c - ancho_min / 2), min(0.45 * fs, c + ancho_min / 2)
    return f1, f2


def _distancia(ev, i, j):
    return float(np.hypot(*(ev['pos_boyas_ne'][i - 1] - ev['pos_boyas_ne'][j - 1])))


def tdoa_dict_extra(ev, tecnica):
    """{(i, j): tau_ij} para los pares de boyas registradas."""
    boyas = list(np.flatnonzero(ev['registrada']) + 1)
    fs = {b: float(ev['fs'][b - 1]) for b in boyas}
    s = {b: prefiltrar(limpiar(ev['audio'][b - 1]), fs[b]) for b in boyas}
    t = {b: llegada_envolvente(s[b], fs[b], filtrar=False) for b in boyas}
    if tecnica == 'wavelet_xcorr':
        s = {b: denoise_wavelet(s[b]) for b in boyas}
    out = {}
    for k, i in enumerate(boyas):
        for j in boyas[k + 1:]:
            wi = ventana(s[i], fs[i], t[i])
            wj = ventana(s[j], fs[j], t[j], fs_destino=fs[i])
            if tecnica in ('wavelet_xcorr', 'banda_xcorr'):
                a = s[i]
                b = np.interp(np.arange(s[j].size) / fs[i], np.arange(s[j].size) / fs[j], s[j])
                if tecnica == 'banda_xcorr':
                    f1, f2 = banda_dominante(wi, wj, fs[i])
                    a, b = pasabanda(a, fs[i], f1, f2), pasabanda(b, fs[i], f1, f2)
                cota = _distancia(ev, i, j) / C_SONIDO + MARGEN_COTA_S
                tau = retardo_correlacion(a, b, fs[i], cota, phat=False)
            elif tecnica == 'env_wavelet':
                tau = (t[j] - t[i]) + retardo_correlacion(denoise_wavelet(wi), denoise_wavelet(wj), fs[i], REFINADO_S,
                                                          phat=False)
            elif tecnica == 'env_banda':
                f1, f2 = banda_dominante(wi, wj, fs[i])
                tau = (t[j] - t[i]) + retardo_correlacion(pasabanda(wi, fs[i], f1, f2), pasabanda(wj, fs[i], f1, f2),
                                                          fs[i], REFINADO_S, phat=False)
            else:
                raise ValueError(tecnica)
            out[(int(i), int(j))] = float(tau)
    return out

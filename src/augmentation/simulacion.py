"""Aumento de datos B: simulación física de retardos."""
import numpy as np

from .aumento import Banco, _copia, _rng, g, girar
from ..models.localization.localizacion import retardos_evento

C_RANGO = (1500.0, 1535.0)
DIST_RANGO_M = (10.0, 2000.0)
R_LOCAL_M = 150.0
GPS_SIGMA_M = 2.0
SIGMA_MIN_S = 0.0005
P_PERDIDA = 0.3


def error_estimacion(ev, tecnica='env_gcc'):
    """{(i, j): tau estimado - tau geométrico de la etiqueta} (s)."""
    P, p = np.asarray(ev['pos_boyas_ne'], float), np.asarray(ev['impacto_ne'], float)
    return {(i, j): t - g(p, P, i, j) for (i, j), t in retardos_evento(ev, tecnica).items()}


def sigma_llegada(ev, tecnica='env_gcc'):
    e = np.array(list(error_estimacion(ev, tecnica).values()))
    return max(1.4826 * np.median(np.abs(e - np.median(e))) / np.sqrt(2), SIGMA_MIN_S) if e.size else SIGMA_MIN_S


def sintetico_gauss(ev, k, local=False, tecnica='env_gcc'):
    sub = 'gauss_local' if local else 'sim'
    rng = _rng(ev['id'], sub, k)
    R, centro, Pm = girar(ev, rng)
    reg = np.asarray(ev['registrada'], bool).copy()
    if reg.sum() >= 4 and rng.random() < P_PERDIDA:
        reg[rng.choice(np.flatnonzero(reg))] = False
        Pm[~reg] = np.nan
    if local:
        r, a = R_LOCAL_M * np.sqrt(rng.random()), 2 * np.pi * rng.random()
        p = (np.asarray(ev['impacto_ne'], float) - centro) @ R.T + centro + r * np.array([np.cos(a), np.sin(a)])
    else:
        r = np.exp(rng.uniform(*np.log(DIST_RANGO_M)))
        a = 2 * np.pi * rng.random()
        p = centro + r * np.array([np.cos(a), np.sin(a)])
    c = rng.uniform(*C_RANGO)
    P_real = Pm + rng.normal(0, GPS_SIGMA_M, Pm.shape)
    s = sigma_llegada(ev, tecnica)
    boyas = list(np.flatnonzero(reg) + 1)
    t = {b: np.hypot(*(p - P_real[b - 1])) / c + rng.normal(0, s) for b in boyas}
    tau = {(i, j): t[j] - t[i] for n, i in enumerate(boyas) for j in boyas[n + 1:]}
    return _copia(ev, sub, k, reg, Pm, p, tau)


def generar_banco(eventos, ids=None, n=300, local=False, tecnica='env_gcc'):
    sub = 'gauss_local' if local else 'sim'
    return Banco({eid: {sub: [sintetico_gauss(eventos[eid], k, local, tecnica) for k in range(n)]}
                  for eid in (ids or list(eventos))})

"""Detectores del inicio de la llegada."""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from .retardos import _sub_muestra, correlacion, llegada_envolvente, ventana
from .senal import envolvente, limpiar, prefiltrar

F_CORTE_HZ = 300.0
VENTANA_GRUESA_S = (0.060, 0.120)
STA_S, LTA_S = 0.002, 0.030
UMBRAL_STALTA = 4.0
FRACCION_AH = 0.10
REFINADO_FINO_S = 0.002

METODOS = ('aic', 'stalta', 'env_ah')
TECNICAS_INICIO = tuple(f'{m}{s}' for m in METODOS for s in ('', '+gcc'))


def paso_alto(x, fs, f=F_CORTE_HZ):
    sos = butter(4, f, btype='highpass', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def _aic(y):
    """Índice del mínimo del AIC de Maeda sobre la señal y."""
    n = y.size
    k = np.arange(1, n - 1)
    c1 = np.cumsum(y ** 2)
    c2 = np.cumsum((y ** 2)[::-1])[::-1]
    s1 = np.cumsum(y)
    s2 = np.cumsum(y[::-1])[::-1]
    v1 = c1[k - 1] / k - (s1[k - 1] / k) ** 2
    v2 = c2[k] / (n - k) - (s2[k] / (n - k)) ** 2
    a = k * np.log(np.maximum(v1, 1e-30)) + (n - k - 1) * np.log(np.maximum(v2, 1e-30))
    return int(k[np.argmin(a[5:-5]) + 5])


def _stalta(y, fs):
    e = y ** 2
    ns, nl = max(1, int(STA_S * fs)), max(2, int(LTA_S * fs))
    c = np.r_[0.0, np.cumsum(e)]
    i = np.arange(nl, e.size - ns)
    sta = (c[i + ns] - c[i]) / ns
    lta = (c[i] - c[i - nl]) / nl + 1e-30
    r = sta / lta
    ok = np.flatnonzero(r > UMBRAL_STALTA)
    return int(i[ok[0]]) if ok.size else int(i[np.argmax(r)])


def _env_ah(y, fs):
    e = envolvente(y, fs, 0.0005)
    fondo = float(np.median(e[: max(10, int(0.03 * fs))]))
    u = fondo + FRACCION_AH * (float(e.max()) - fondo)
    return int(np.flatnonzero(e >= u)[0])


def inicio_llegada(x, fs, metodo='aic'):
    """Inicio de la llegada (s desde el inicio del registro). x: señal en bruto de una boya."""
    xf = prefiltrar(limpiar(x), fs)
    t0 = llegada_envolvente(xf, fs, filtrar=False)
    a = max(0, int((t0 - VENTANA_GRUESA_S[0]) * fs))
    b = min(xf.size, int((t0 + VENTANA_GRUESA_S[1]) * fs))
    y = paso_alto(xf, fs)[a:b]
    if metodo == 'aic':
        k = _aic(y)
    elif metodo == 'stalta':
        k = _stalta(y, fs)
    elif metodo == 'env_ah':
        k = _env_ah(y, fs)
    else:
        raise ValueError(f'Método desconocido: {metodo}')
    return (a + k) / fs


def tdoa_inicio(ev, tecnica='aic'):
    """{(i, j): tau_ij} con la técnica de inicio indicada ('aic', 'stalta', 'env_ah', con '+gcc' opcional)."""
    metodo, gcc = tecnica.split('+')[0], tecnica.endswith('+gcc')
    boyas = list(np.flatnonzero(ev['registrada']) + 1)
    fs = {b: float(ev['fs'][b - 1]) for b in boyas}
    t = {b: inicio_llegada(ev['audio'][b - 1], fs[b], metodo) for b in boyas}
    if gcc:
        s = {b: paso_alto(prefiltrar(limpiar(ev['audio'][b - 1]), fs[b]), fs[b]) for b in boyas}
    out = {}
    for k, i in enumerate(boyas):
        for j in boyas[k + 1:]:
            tau = t[j] - t[i]
            if gcc:
                a = ventana(s[i], fs[i], t[i], 0.005, 0.045)
                bb = ventana(s[j], fs[j], t[j], 0.005, 0.045, fs_destino=fs[i])
                lags, cc = correlacion(a, bb, fs[i], REFINADO_FINO_S, phat=True)
                kk = int(np.argmax(cc))
                tau += (_sub_muestra(cc, kk) - (len(cc) - 1) / 2) / fs[i]
            out[(int(i), int(j))] = float(tau)
    return out


def inicios_evento(ev, metodo='aic'):
    """DataFrame (boya, t_s) con el inicio de cada boya registrada."""
    return pd.DataFrame([dict(boya=int(b) + 1, t_s=inicio_llegada(ev['audio'][b], float(ev['fs'][b]), metodo))
                         for b in np.flatnonzero(ev['registrada'])])

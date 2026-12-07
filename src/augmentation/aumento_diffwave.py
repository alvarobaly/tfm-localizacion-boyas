"""Aumento de datos D: señales sintéticas con pulsos generados por DiffWave."""
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from . import aumento as au
from .aumento import _rng, ruido_de_fondo
from ..config import C_SONIDO
from ..models.localization.retardo_aprendido import pares_evento
from ..preprocessing.signal_algorithms.retardos import prefiltrar, tdoa_evento
from .senales_sinteticas import BancoMulti, R_DESPL_M, llegadas_referencia

FS_DW = 12000.0
VENTANA_S = (0.05, 0.25)
L_DW = int(round(sum(VENTANA_S) * FS_DW))        # 3600 muestras
CORTE_HZ = 5000.0
N_SINT = 30

au.CONDICIONES.setdefault('diffwave', ['diffwave'])
au.CONDICIONES.setdefault('pulsos_reales', ['pulsos_reales'])


def _bajar(w, fs):
    """De la frecuencia de la boya a FS_DW: filtro antialias de fase cero e interpolación."""
    sos = butter(6, CORTE_HZ, btype='lowpass', fs=fs, output='sos')
    wf = sosfiltfilt(sos, w)
    t_in = np.arange(w.size) / fs
    return np.interp(np.arange(L_DW) / FS_DW, t_in, wf)


def ventanas(eventos, des, ids):
    """Ventanas de 0,3 s alrededor de la llegada de referencia de cada boya de `ids`, a 12 kHz."""
    ref = llegadas_referencia(des.drop(columns='sincronizada', errors='ignore'))
    X, filas = [], []
    for eid in ids:
        ev = eventos[eid]
        for b in np.flatnonzero(ev['registrada']):
            x, fs = ev['audio'][b].astype(np.float64), float(ev['fs'][b])
            t_ref, r = ref.loc[(eid, b + 1)]
            xf = prefiltrar(x, fs)
            i0 = int(round((t_ref - VENTANA_S[0]) * fs))
            n = int(round(sum(VENTANA_S) * fs))
            w = np.zeros(n)
            a, z = max(0, i0), min(xf.size, i0 + n)
            if z > a:
                w[a - i0:z - i0] = xf[a:z]
            w = _bajar(w, fs)
            pico = float(np.max(np.abs(w)))
            X.append(w / (pico + 1e-12))
            filas.append(dict(id=eid, campana=ev['campana'], boya=b + 1, r_m=float(r), pico=pico, t_ref_s=float(t_ref)))
    return np.array(X, np.float32), pd.DataFrame(filas)


def rasgos_pulso(W):
    """Llegada (s, respecto a la de referencia) y relación pico/fondo (dB) de cada ventana a FS_DW."""
    from ..preprocessing.signal_algorithms.retardos import llegada_envolvente
    from ..preprocessing.signal_algorithms.senal import envolvente
    n0 = int(0.04 * FS_DW)
    lleg, snr = [], []
    for w in W:
        t = llegada_envolvente(w, FS_DW)
        e = envolvente(w, FS_DW)
        i = int(t * FS_DW)
        lleg.append(t - VENTANA_S[0])
        snr.append(20 * np.log10(e[i:].max() / (np.median(e[:n0]) + 1e-12)))
    return np.array(lleg), np.array(snr)


class GeneradorDiffWave:
    """Pulsos de DiffWave."""

    def __init__(self, modelo, X=None, meta=None, filtro=True, rondas=4):
        self.modelo, self.filtro, self.rondas = modelo, filtro and X is not None, rondas
        self.tasa_, self.forzados_ = np.nan, 0
        if self.filtro:
            lleg, snr = rasgos_pulso(X)
            m = meta.assign(lleg=lleg, snr=snr)
            borde = m.lleg <= -VENTANA_S[0] + 1 / FS_DW
            self.limites_ = {c: (g[~borde.loc[g.index]].lleg.quantile(0.025), g[~borde.loc[g.index]].lleg.quantile(0.975),
                                 g.snr.quantile(0.05)) for c, g in m.groupby('campana')}

    def _ok(self, W, campanas):
        lleg, snr = rasgos_pulso(W)
        lim = np.array([self.limites_[c] for c in campanas])
        return (lleg >= lim[:, 0]) & (lleg <= lim[:, 1]) & (snr >= lim[:, 2])

    def __call__(self, campanas, distancias, semilla):
        from ..models.generative import diffwave as dw
        campanas, distancias = np.asarray(campanas), np.asarray(distancias, float)
        W = dw.generar(self.modelo, dw.condicion(campanas, distancias), L_DW, semilla=semilla)
        if not self.filtro:
            return W
        ok = self._ok(W, campanas)
        self.tasa_ = float(ok.mean())
        for r in range(1, self.rondas + 1):
            mal = np.flatnonzero(~ok)
            if not mal.size:
                break
            W2 = dw.generar(self.modelo, dw.condicion(campanas[mal], distancias[mal]), L_DW, semilla=semilla + 1000 * r)
            W[mal] = W2
            ok[mal] = self._ok(W2, campanas[mal])
        self.forzados_ = int((~ok).sum())
        return W


class GeneradorReal:
    """Control: devuelve la ventana REAL de una boya de la misma campaña y distancia parecida."""

    def __init__(self, X, meta, n_candidatos=6):
        self.X, self.meta, self.k = X, meta.reset_index(drop=True), n_candidatos

    def __call__(self, campanas, distancias, semilla):
        rng = np.random.default_rng(semilla)
        out = []
        for c, r in zip(campanas, distancias):
            m = self.meta[self.meta.campana == c]
            d = np.abs(np.log(m.r_m.values / max(r, 1.0)))
            cand = m.index.values[np.argsort(d)[:self.k]]
            out.append(self.X[rng.choice(cand)])
        return np.array(out)


def _geometria(origen, k, subfamilia):
    """La misma geometría aleatoria que senales_sinteticas.sintetico_audio (giro, reflexión y fuente local)."""
    rng = _rng(origen['id'], subfamilia, k)
    reg = origen['registrada'].copy()
    P = origen['pos_boyas_ne']
    centro = np.nanmean(P[reg], axis=0)
    a = 2 * np.pi * rng.random()
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if rng.random() < 0.5:
        R = R @ np.diag([1.0, -1.0])
    Pm = (P - centro) @ R.T + centro
    Pm[~reg] = np.nan
    r_d, phi = R_DESPL_M * np.sqrt(rng.random()), 2 * np.pi * rng.random()
    p = (origen['impacto_ne'] - centro) @ R.T + centro + r_d * np.array([np.cos(phi), np.sin(phi)])
    return rng, reg, Pm, p


N_REG = 2 ** 17
T_PRIMERA_S = 1.0


class _Fondos:
    """Espectro del ruido de fondo real de cada (evento, boya), calculado una vez por origen."""

    def __init__(self):
        self.cache = {}

    def __call__(self, origen, b):
        clave = (origen['id'], b)
        if clave not in self.cache:
            x, fs = origen['audio'][b].astype(np.float64), float(origen['fs'][b])
            fondo = ruido_de_fondo(x, fs)
            if fondo.size > int(0.2 * fs):
                p = fondo - fondo.mean()
                self.cache[clave] = (np.abs(np.fft.rfft(p, N_REG)), p.std())
            else:
                self.cache[clave] = (None, 0.0)
        return self.cache[clave]


def _construir(origen, k, subfamilia, pulsos, meta_origen, origenes, rng, reg, Pm, p, fondos, tecnica='env_gcc'):
    boyas = np.flatnonzero(reg)
    audio = np.full((len(reg), N_REG), np.nan)
    t_dw = np.arange(L_DW) / FS_DW
    r = {b: np.hypot(*(p - Pm[b])) for b in boyas}
    r_min = min(r.values())
    for b, w in zip(boyas, pulsos):
        fs = float(origen['fs'][b])
        fila = meta_origen.loc[b + 1]
        A, sd = fondos(origen, b)
        if A is None:
            base = np.zeros(N_REG)
        else:
            fase = np.exp(2j * np.pi * rng.random(A.size))
            fase[0] = 0.0
            base = np.fft.irfft(A * fase, N_REG)
            base *= sd / (base.std() + 1e-12)
        t = np.arange(N_REG) / fs
        inicio = T_PRIMERA_S + (r[b] - r_min) / C_SONIDO - VENTANA_S[0]
        audio[b] = base + np.interp(t, inicio + t_dw, w, left=0.0, right=0.0) * fila.pico * fila.r_m / r[b]
    e = dict(id=f"{origen['id']}~{subfamilia}{k}", campana=origen['campana'], audio=audio,
             fs=origen['fs'].astype(float), registrada=reg, pos_boyas_ne=Pm)
    tt = tdoa_evento(e, tecnica)
    tau = {(int(i), int(j)): float(v) for i, j, v in zip(tt.boya_i, tt.boya_j, tt.tau_s)}
    tau_real = {(i, j): (np.hypot(*(p - Pm[j - 1])) - np.hypot(*(p - Pm[i - 1]))) / C_SONIDO for i, j in tau}
    copia = dict(id=e['id'], origen=origen['id'], origenes=frozenset(origenes), subfamilia=subfamilia,
                 campana=origen['campana'], registrada=reg, pos_boyas_ne=Pm, impacto_ne=p, tau=tau,
                 tau_verdadero=tau_real)
    pares = [dict(tipo='sint', id=e['id'], origenes=frozenset(origenes), campana=origen['campana'], i=i, j=j,
                  centro=c, tau=tau_real[(i, j)], x=xx) for i, j, xx, c in pares_evento(e)]
    return copia, pares


def generar_banco(eventos, des, S, generador, subfamilia='diffwave', n=N_SINT, semilla=0, verbose=True):
    """Sintéticos para los orígenes de S con pulsos del `generador` (entrenado solo con S)."""
    S = list(S)
    _, meta = ventanas(eventos, des, S)
    meta = meta.set_index(['id', 'boya'])
    fondos = _Fondos()
    plan, camp, dist = [], [], []
    for eid in S:
        for k in range(n):
            rng, reg, Pm, p = _geometria(eventos[eid], k, subfamilia)
            rs = [np.hypot(*(p - Pm[b])) for b in np.flatnonzero(reg)]
            plan.append((eid, k, rng, reg, Pm, p, len(camp), len(rs)))
            camp += [eventos[eid]['campana']] * len(rs)
            dist += rs
    t_ini = time.time()
    W = generador(camp, dist, semilla)
    if verbose:
        print(f'  {len(W)} pulsos generados en {time.time() - t_ini:.0f} s')
    copias = {eid: {} for eid in eventos}
    filas = []
    for m, (eid, k, rng, reg, Pm, p, i0, nb) in enumerate(plan):
        c, pr = _construir(eventos[eid], k, subfamilia, W[i0:i0 + nb], meta.loc[eid], S, rng, reg, Pm, p, fondos)
        copias[eid].setdefault(subfamilia, []).append(c)
        filas += pr
        if verbose and (m + 1) % 200 == 0:
            print(f'  {m + 1}/{len(plan)} sintéticos ({time.time() - t_ini:.0f} s)')
    return BancoMulti(copias), pd.DataFrame(filas)


def unir_bancos(*bancos):
    """Une varios bancos (BancoMulti o aumento.Banco) en un BancoMulti con todas sus subfamilias."""
    copias = {}
    for b in bancos:
        for eid, sf in b.copias.items():
            copias.setdefault(eid, {}).update(sf)
    return BancoMulti(copias)


def _ncc_max(a, B, max_lag):
    """Máxima correlación normalizada entre a y cada fila de B, con desfase de hasta ±max_lag muestras."""
    n = a.size + B.shape[1]
    nfft = 1 << (n - 1).bit_length()
    A = np.fft.rfft(a, nfft)
    cc = np.fft.irfft(np.fft.rfft(B, nfft, axis=1) * np.conj(A)[None], nfft, axis=1)
    cc = np.concatenate([cc[:, -max_lag:], cc[:, :max_lag + 1]], axis=1)
    return np.max(np.abs(cc), axis=1) / (np.linalg.norm(a) * np.linalg.norm(B, axis=1) + 1e-12)


def memorizacion(W, campW, X, meta, max_lag_s=0.005):
    """Comprueba si DiffWave copia sus datos de entrenamiento."""
    ml = int(max_lag_s * FS_DW)
    filas = []
    for c in sorted(set(campW)):
        Xc = X[(meta.campana == c).values]
        for w in W[np.array(campW) == c]:
            filas.append(dict(campana=c, tipo='generado vs entrenamiento', ncc=float(_ncc_max(w, Xc, ml).max())))
        for k in range(len(Xc)):
            otros = np.delete(Xc, k, axis=0)
            filas.append(dict(campana=c, tipo='real vs otros reales', ncc=float(_ncc_max(Xc[k], otros, ml).max())))
    return pd.DataFrame(filas)


def error_retardos(banco, subfamilia, ids):
    """|retardo estimado - verdadero| (ms) de los sintéticos de `ids`, por campaña."""
    filas = []
    for eid in ids:
        for c in banco.copias.get(eid, {}).get(subfamilia, []):
            filas += [dict(campana=c['campana'], err_ms=abs(c['tau'][q] - c['tau_verdadero'][q]) * 1e3) for q in c['tau']]
    return pd.DataFrame(filas)

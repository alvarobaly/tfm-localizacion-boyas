"""Aumento de datos C: señales sintéticas construidas con audio real."""
import time

import numpy as np
import pandas as pd

from ..config import C_SONIDO, RUTA_RESULTADOS
from ..models.localization.retardo_aprendido import pares_evento
from ..preprocessing.signal_algorithms.retardos import tdoa_dict
from ..preprocessing.signal_algorithms.senal import limpiar
from .aumento import Banco, _copia, _rng, girar

R_DESPL_M = 150.0
N_DONANTES = 6
N_REG = 2 ** 17
T_PRIMERA_S = 1.0
N_SINT = 30


class BancoMulti(Banco):
    """Banco cuyas copias pueden depender de varios eventos reales (origen + donantes): ``origenes``."""


def ruta_banco(escenario='admisibles'):
    return RUTA_RESULTADOS / 'aumento' / f'banco_senales_{escenario}.pkl'


def llegadas_referencia(des):
    """(t_ref_s, r_m) de cada (id, boya) sincronizada: llegada que corresponde a la etiqueta y al t0 de consenso."""
    d = des[des.sincronizada] if 'sincronizada' in des else des
    return d.set_index(['id', 'boya'])[['t_ref_s', 'r_m']].sort_index()


def desplazar(x, fs, delta_s, n_out):
    """Retardo fraccionario exacto por FFT, con ceros fuera de x."""
    entero = int(np.floor(delta_s * fs))
    frac = delta_s * fs - entero
    y = np.zeros(n_out + 1)
    a, z = max(0, entero), min(n_out + 1, entero + x.size)
    if z > a:
        y[a:z] = x[a - entero:z - entero]
    L = 1 << (y.size + 64).bit_length()
    Y = np.fft.rfft(y, L) * np.exp(-2j * np.pi * np.fft.rfftfreq(L) * frac)
    return np.fft.irfft(Y, L)[:n_out]


class Donantes:
    """Registros reales candidatos a donante, por campaña."""

    def __init__(self, eventos, des, ids):
        ref = llegadas_referencia(des)
        filas = []
        for eid in ids:
            ev = eventos[eid]
            for b in np.flatnonzero(ev['registrada']):
                if (eid, b + 1) in ref.index:
                    t_ref, r = ref.loc[(eid, b + 1)]
                    filas.append(dict(id=eid, campana=ev['campana'], boya=b + 1, t_ref_s=float(t_ref), r_m=float(r)))
        self.tabla = pd.DataFrame(filas)
        self.eventos = eventos

    def elegir(self, campana, r, excluir, rng):
        m = self.tabla[(self.tabla.campana == campana) & (self.tabla.id != excluir)]
        if m.empty:
            m = self.tabla[self.tabla.id != excluir]
        d = np.abs(np.log(m.r_m.values / max(r, 1.0)))
        return m.iloc[rng.choice(np.argsort(d)[:N_DONANTES])]

    def senal(self, fila):
        ev = self.eventos[fila.id]
        return limpiar(ev['audio'][fila.boya - 1]), float(ev['fs'][fila.boya - 1])


def sintetico_audio(origen, k, donantes, subfamilia='audio', tecnica='env_gcc'):
    """Un evento sintético con audio de donantes."""
    rng = _rng(origen['id'], subfamilia, k)
    R, centro, Pm = girar(origen, rng)
    r_d, phi = R_DESPL_M * np.sqrt(rng.random()), 2 * np.pi * rng.random()
    p = (np.asarray(origen['impacto_ne'], float) - centro) @ R.T + centro + r_d * np.array([np.cos(phi), np.sin(phi)])
    reg = np.asarray(origen['registrada'], bool).copy()
    boyas = np.flatnonzero(reg)
    r = {b: float(np.hypot(*(p - Pm[b]))) for b in boyas}
    r_min = min(r.values())
    audio = np.full((len(reg), N_REG), np.nan)
    fs = np.array(origen['fs'], float).copy()
    origenes = {origen['id']}
    for b in boyas:
        fila = donantes.elegir(origen['campana'], r[b], origen['id'], rng)
        x, fs_d = donantes.senal(fila)
        destino = T_PRIMERA_S + (r[b] - r_min) / C_SONIDO
        audio[b] = desplazar(x, fs_d, destino - fila.t_ref_s, N_REG) * fila.r_m / r[b]
        fs[b] = fs_d
        origenes.add(fila.id)
    e = dict(id=f"{origen['id']}~{subfamilia}{k}", campana=origen['campana'], zona=origen.get('zona'), audio=audio,
             fs=fs, registrada=reg, pos_boyas_ne=Pm, impacto_ne=p)
    tau = tdoa_dict(e, tecnica)
    copia = _copia(origen, subfamilia, k, reg, Pm, p, tau)
    copia['origenes'] = frozenset(origenes)
    copia['tau_verdadero'] = {(i, j): (np.hypot(*(p - Pm[j - 1])) - np.hypot(*(p - Pm[i - 1]))) / C_SONIDO
                              for (i, j) in tau}
    return copia, e


def generar_banco(eventos, des, ids=None, n=N_SINT, subfamilia='audio', pares=True, verbose=True):
    """Sintéticos con audio real para los orígenes de `ids` (los donantes también salen de `ids`)."""
    ids = list(ids or eventos)
    donantes = Donantes(eventos, des, ids)
    banco, filas, t0 = BancoMulti({eid: {subfamilia: []} for eid in ids}), [], time.time()
    for m, eid in enumerate(ids):
        for k in range(n):
            copia, e = sintetico_audio(eventos[eid], k, donantes, subfamilia)
            banco.copias[eid][subfamilia].append(copia)
            if pares:
                filas += [dict(tipo='sint', id=copia['id'], origenes=copia['origenes'], campana=copia['campana'],
                               i=i, j=j, centro=c, tau=copia['tau_verdadero'][(i, j)], x=x)
                          for i, j, x, c in pares_evento(e)]
        if verbose and (m + 1) % 5 == 0:
            print(f'  banco 05c: {m + 1}/{len(ids)} orígenes ({time.time() - t0:.0f} s)')
    return banco, (pd.DataFrame(filas) if pares else None)


def error_retardos(banco, subfamilia='audio'):
    """|retardo estimado - verdadero| (ms) de los sintéticos, por campaña (validación del simulador)."""
    filas = []
    for sf in banco.copias.values():
        for c in sf.get(subfamilia, []):
            filas += [dict(campana=c['campana'], err_ms=abs(c['tau'][q] - c['tau_verdadero'][q]) * 1e3) for q in c['tau']]
    return pd.DataFrame(filas)

"""Combinación y refinamiento: sistema final."""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ...config import C_SONIDO
from .localizacion import (LocalizadorFisico, boyas_de, centro_red, quitar_por_cota, retardos_evento)

VARIANZA_MIN_M2 = 10.0 ** 2
S_PAR_MIN_S = 0.0005
UMBRAL_FIABLE_RMS_S = 0.003


def fiabilidad_fisico(ev, tecnica='env_gcc'):
    """(boyas que conserva el físico robusto, residuo RMS en s)."""
    f = LocalizadorFisico(tecnica, robusto=True)
    pos, boyas = f.localizar(ev)
    return len(boyas), (f.residuo_rms(ev) if pos is not None else np.nan)


def es_fiable(ev, tecnica='env_gcc'):
    nb, rms = fiabilidad_fisico(ev, tecnica)
    return nb >= 4 and np.isfinite(rms) and rms < UMBRAL_FIABLE_RMS_S


def _soft_l1(r):
    """Residuo transformado cuya suma de cuadrados es la pérdida soft L1: 2 (sqrt(1 + r^2) - 1)."""
    return np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r ** 2) - 1))


def _taus(ev, taus, tecnica):
    if taus is not None and ev['id'] in taus:
        boyas = set(boyas_de(ev))
        return {p: t for p, t in taus[ev['id']].items() if p[0] in boyas and p[1] in boyas and np.isfinite(t)}
    return retardos_evento(ev, tecnica)


class LocalizadorBayesiano:
    """S4 (sin `taus`) y base de S5 (con `taus` = {id: {(i, j): tau}} de un estimador aprendido)."""

    def __init__(self, taus=None, tecnica='env_gcc', c=C_SONIDO):
        self.taus, self.tecnica, self.c = taus, tecnica, c

    def ajustar(self, eventos):
        res, imp = {}, {}
        for ev in eventos:
            P = np.asarray(ev['pos_boyas_ne'], float)
            tau = _taus(ev, self.taus, self.tecnica)
            boyas = quitar_por_cota(P, tau, boyas_de(ev), self.c)
            p = np.asarray(ev['impacto_ne'], float)
            for (i, j), t in tau.items():
                if i in boyas and j in boyas:
                    g = (np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / self.c
                    res.setdefault(ev['campana'], []).append(t - g)
            imp.setdefault(ev['campana'], []).append(p - centro_red(ev))
        todos_res = np.concatenate([np.asarray(v) for v in res.values()]) if res else np.array([0.0])
        todos_imp = np.concatenate([np.asarray(v) for v in imp.values()])
        self.s_par_, self.previa_ = {}, {}
        for camp in set(imp) | {None}:
            r = np.asarray(res.get(camp, todos_res))
            self.s_par_[camp] = max(1.4826 * np.median(np.abs(r - np.median(r))), S_PAR_MIN_S)
            x = np.asarray(imp.get(camp, todos_imp))
            mu = x.mean(0)
            cov = np.cov(x.T) if len(x) > 2 else np.eye(2) * VARIANZA_MIN_M2
            w, V = np.linalg.eigh(cov)
            cov = V @ np.diag(np.maximum(w, VARIANZA_MIN_M2)) @ V.T
            self.previa_[camp] = (mu, np.linalg.cholesky(np.linalg.inv(cov)).T)
        return self

    def predecir(self, ev):
        P = np.asarray(ev['pos_boyas_ne'], float)
        tau = _taus(ev, self.taus, self.tecnica)
        boyas = quitar_por_cota(P, tau, boyas_de(ev), self.c)
        tau = {p: t for p, t in tau.items() if p[0] in boyas and p[1] in boyas}
        camp = ev['campana'] if ev['campana'] in self.previa_ else None
        mu, L = self.previa_[camp]
        s = self.s_par_.get(camp, self.s_par_[None])
        centro = centro_red(ev)
        if len(boyas) < 2 or not tau:
            return centro + mu
        pares = list(tau.items())

        def fun(p):
            r = np.array([(np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / self.c - t for (i, j), t in pares]) / s
            return np.concatenate([_soft_l1(r), L @ (p - centro - mu)])

        Pb = P[np.array(boyas) - 1]
        radio = max(float(np.max(np.hypot(*(Pb - centro).T))), 50.0)
        arranques = [centro + mu, centro] + [centro + radio * np.array([np.cos(a), np.sin(a)])
                                             for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        mejor = None
        for x0 in arranques:
            sol = least_squares(fun, x0, max_nfev=300)
            if mejor is None or sol.cost < mejor.cost * (1 - 1e-3) - 1e-9:
                mejor = sol
        return mejor.x


class Promedio:
    """Promedio ponderado de dos métodos (S1, S6)."""

    def __init__(self, a, b, peso=0.5):
        self.a, self.b, self.peso = a, b, peso

    def ajustar(self, eventos):
        self.a.ajustar(eventos)
        self.b.ajustar(eventos)
        return self

    def predecir(self, ev):
        pa, pb = self.a.predecir(ev), self.b.predecir(ev)
        if pa is None:
            return pb
        if pb is None:
            return pa
        return self.peso * np.asarray(pa) + (1 - self.peso) * np.asarray(pb)


class ReglaAdaptativa:
    """S2: el físico si es fiable; si no, el promedio con el otro método."""

    def __init__(self, otro, tecnica='env_gcc'):
        self.fisico = LocalizadorFisico(tecnica, robusto=True)
        self.prom = Promedio(self.fisico, otro)
        self.tecnica = tecnica

    def ajustar(self, eventos):
        self.prom.ajustar(eventos)
        return self

    def predecir(self, ev):
        return self.fisico.predecir(ev) if es_fiable(ev, self.tecnica) else self.prom.predecir(ev)


class PorCampana:
    """Elige, por campaña, entre varios métodos según una tabla {campaña: nombre} (S3, S5)."""

    def __init__(self, metodos, eleccion, defecto):
        self.metodos, self.eleccion, self.defecto = metodos, eleccion, defecto

    def ajustar(self, eventos):
        for m in self.metodos.values():
            m.ajustar(eventos)
        return self

    def predecir(self, ev):
        return self.metodos[self.eleccion.get(ev['campana'], self.defecto)].predecir(ev)


def seleccion_por_fuente(resultados, nombre='S5', eventos_campana=None):
    """S3 y S5 a partir de los resultados LOEO."""
    E = pd.DataFrame({k: r.set_index('id').error_m for k, r in resultados.items()})
    base = next(iter(resultados.values())).set_index('id')
    camp = base.campana
    elegido = {}
    for e in E.index:
        otros = [i for i in E.index if camp[i] == camp[e] and i != e]
        elegido[e] = E.loc[otros].median().idxmin() if otros else E.columns[0]
    r = base.copy()
    r['estimador'] = pd.Series(elegido)
    for c in ('pred_n', 'pred_e', 'error_m'):
        if c in r:
            r[c] = [resultados[elegido[e]].set_index('id').loc[e, c] for e in r.index]
    r = r.reset_index()
    r.attrs['metodo'] = nombre
    return r

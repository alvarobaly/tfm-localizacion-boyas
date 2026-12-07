"""Aumento de datos en proporción moderada, híbrido conmutado y optimización anidada."""
import itertools
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

from ..augmentation.aumento import Banco
from ..config import C_SONIDO, RUTA_RESULTADOS, SEMILLA
from ..models.localization import combinacion as cb
from ..models.localization.localizacion import LocalizadorFisico, ModeloML
from ..models.localization.retardo_aprendido import MAX_CORR_S
from . import evaluacion as evl
from .protocolos import _pares, _predecir, particiones, resumen
from .reparto import gdop

METODOS = ('sin', 'geometria', 'fisica', 'audio')
PROPORCIONES = (0.5, 1.0, 2.0)
K_INTERNO = 3
N_ARBOLES = 100
PUERTAS = ((0.002, 3.0), (0.003, 5.0), (0.005, 8.0))


def et(hoja=2, mf=1.0, semilla=SEMILLA):
    return lambda: ExtraTreesRegressor(n_estimators=N_ARBOLES, min_samples_leaf=hoja, max_features=mf,
                                       random_state=semilla, n_jobs=1)


def ruta_bancos():
    return RUTA_RESULTADOS / 'aumento' / 'bancos_proporcion.pkl'


def cargar_bancos():
    with open(ruta_bancos(), 'rb') as f:
        d = pickle.load(f)
    P = pd.read_pickle(RUTA_RESULTADOS / 'aumento' / 'pares_proporcion.pkl')
    return {k: Banco(v) for k, v in d.items()}, P


def seleccionar(banco, ids_train, proporcion, semilla=SEMILLA):
    """Selecciona round(proporcion · n) sintéticos de los eventos de entrenamiento."""
    train = set(ids_train)
    n = int(round(proporcion * len(train)))
    if n == 0:
        return []
    por_origen = {e: [c for sf in banco.copias.get(e, {}).values() for c in sf if c['origenes'] <= train]
                  for e in sorted(train)}
    out, k = [], 0
    while len(out) < n and any(k < len(v) for v in por_origen.values()):
        ronda = [v[k] for v in por_origen.values() if k < len(v)]
        rng = np.random.default_rng(semilla + k)
        out += [ronda[i] for i in rng.permutation(len(ronda))]
        k += 1
    return out[:n]


class MLAumentado:
    """ModeloML entrenado con los eventos reales + una proporción de sintéticos de un banco."""

    def __init__(self, base, banco=None, proporcion=0.0):
        self.base, self.banco, self.proporcion = base, banco, proporcion

    def ajustar(self, eventos):
        copias = seleccionar(self.banco, [e['id'] for e in eventos], self.proporcion) if self.banco else []
        self.n_sinteticos_ = len(copias)
        self.base.ajustar(list(eventos) + copias)
        return self

    def predecir(self, ev):
        return self.base.predecir(ev)


class Conmutado:
    """Físico robusto si es fiable (sin etiqueta); si no, el modelo de ML."""

    def __init__(self, ml, umbral_rms=0.003, umbral_gdop=5.0, tecnica='env_gcc'):
        self.ml, self.umbral_rms, self.umbral_gdop = ml, umbral_rms, umbral_gdop
        self.fisico = LocalizadorFisico(tecnica, robusto=True)

    def ajustar(self, eventos):
        self.ml.ajustar(eventos)
        return self

    def fiable(self, ev):
        pos, boyas = self.fisico.localizar(ev)
        if pos is None:
            return False, None
        if len(boyas) >= 4:
            return self.fisico.residuo_rms(ev) < self.umbral_rms, pos
        return gdop(np.asarray(ev['pos_boyas_ne'], float), pos, boyas) < self.umbral_gdop, pos

    def predecir(self, ev):
        ok, pos = self.fiable(ev)
        return pos if ok else self.ml.predecir(ev)


class RetardosAprendidos:
    """Localizador con retardos corregidos por un ET entrenado con los pares reales de entrenamiento."""

    def __init__(self, base, fabrica, P_sint=None, banco=None, proporcion=0.0):
        self.base, self.fabrica, self.P_sint, self.banco, self.proporcion = base, fabrica, P_sint, banco, proporcion

    def ajustar(self, eventos):
        X, y = [], []
        for ev in eventos:
            P, p = np.asarray(ev['pos_boyas_ne'], float), np.asarray(ev['impacto_ne'], float)
            for (i, j), (x, c) in _pares(ev).items():
                X.append(x)
                y.append((np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / C_SONIDO - c)
        if self.banco is not None and self.proporcion > 0:
            elegidos = {c['id'] for c in seleccionar(self.banco, [e['id'] for e in eventos], self.proporcion)}
            S = self.P_sint[self.P_sint.id.isin(elegidos)]
            X += list(S.x.values)
            y += list((S.tau - S.centro).values)
        self.modelo_ = self.fabrica().fit(np.array(X), np.array(y))
        self.base.ajustar(eventos)
        return self

    def predecir(self, ev):
        pares = _pares(ev)
        X = np.array([x for x, _ in pares.values()])
        corr = np.clip(self.modelo_.predict(X), -MAX_CORR_S, MAX_CORR_S)
        tau = {p: c + d for (p, (_, c)), d in zip(pares.items(), corr)}
        return self.base.predecir(dict(ev, id=f"{ev['id']}~aprp{id(self)}", tau=tau))


class Optimizado:
    """Elige la configuración con menor mediana de error en un KFold interno sobre el entrenamiento y reentrena."""

    def __init__(self, configs, k=K_INTERNO):
        self.configs, self.k = configs, k

    def ajustar(self, eventos):
        ev = {e['id']: e for e in eventos}
        ids = np.array(list(ev))
        k = min(self.k, len(ids))
        puntuacion = {}
        for nombre, f in self.configs.items():
            err = []
            for tr, te in KFold(k, shuffle=True, random_state=SEMILLA).split(ids):
                err += list(_predecir(f, ev, list(ids[tr]), list(ids[te])).values())
            puntuacion[nombre] = np.median(err)
        self.elegida_ = min(puntuacion, key=puntuacion.get)
        self.modelo_ = self.configs[self.elegida_]().ajustar(eventos)
        return self

    def predecir(self, ev):
        return self.modelo_.predecir(ev)


def modelos(metodo, bancos, P):
    """{nombre: fábrica de Optimizado} para un método de aumento ('sin' = sin sintéticos)."""
    banco = None if metodo == 'sin' else bancos[metodo]
    props = (0.0,) if metodo == 'sin' else PROPORCIONES
    rej = list(itertools.product((1, 3), (1.0, 0.5), props))

    def ml(nombre, **kw):
        return {f'h{h}_mf{mf}_r{r}': (lambda h=h, mf=mf, r=r: MLAumentado(ModeloML(nombre, et(h, mf), **kw), banco, r))
                for h, mf, r in rej}

    out = {
        'ET directo': lambda: Optimizado(ml('et')),
        'ET con físico': lambda: Optimizado(ml('etf', con_fisico=True)),
        'Híbrido ET': lambda: Optimizado(ml('hib', modo='correccion')),
        'Híbrido conmutado': lambda: Optimizado({
            f'g{g}_h{h}_r{r}': (lambda g=g, h=h, r=r: Conmutado(
                MLAumentado(ModeloML('hib', et(h, 1.0), modo='correccion'), banco, r), *PUERTAS[g]))
            for g, h, r in itertools.product(range(len(PUERTAS)), (1, 3), props)}),
    }
    if metodo in ('sin', 'audio'):
        for nombre, base in [('Físico + retardos aprendidos', lambda: LocalizadorFisico('env_gcc', True)),
                             ('Bayesiano + retardos aprendidos', cb.LocalizadorBayesiano)]:
            out[nombre] = (lambda base=base: Optimizado({
                f'h{h}_r{r}': (lambda h=h, r=r: RetardosAprendidos(base(), et(h, 0.3), P[P.tipo == 'sint'],
                                                                   banco, r))
                for h, r in itertools.product((1, 3), props)}))
    return out


def evaluar(eventos, ids, protocolo, fabricas, repeticiones):
    filas = []
    for nombre, f in fabricas.items():
        for r, train, test in particiones(ids, protocolo, repeticiones):
            m = f()
            m.ajustar([eventos[i] for i in train])
            for e in test:
                p = m.predecir(evl.preparar_evento(eventos[e], eventos[e]['registrada'], ocultar_etiqueta=True))
                if p is None or not np.all(np.isfinite(p)):
                    p = np.nanmean(eventos[e]['pos_boyas_ne'][eventos[e]['registrada']], 0)
                filas.append(dict(modelo=nombre, repeticion=r, id=e, elegida=getattr(m, 'elegida_', ''),
                                  error_m=float(np.hypot(*(np.asarray(p) - eventos[e]['impacto_ne'])))))
    return pd.DataFrame(filas)


def ejecutar(eventos_por_campana, protocolos=('loeo', '80_20'), metodos=METODOS, repeticiones=20, verbose=True):
    bancos, P = cargar_bancos()
    errores, tablas, t0 = [], [], time.time()
    for camp, (eventos, ids) in eventos_por_campana.items():
        for prot in protocolos:
            for met in metodos:
                E = evaluar(eventos, ids, prot, modelos(met, bancos, P), repeticiones)
                E = E.assign(campana=camp, protocolo=prot, metodo=met)
                errores.append(E)
                tablas.append(resumen(E).reset_index().assign(campana=camp, protocolo=prot, metodo=met))
                if verbose:
                    print(f'  {camp} · {prot} · {met}: {time.time() - t0:.0f} s', flush=True)
    return pd.concat(errores, ignore_index=True), pd.concat(tablas, ignore_index=True)

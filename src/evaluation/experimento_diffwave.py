"""Evaluación del aumento con DiffWave: reparto 80/20 y validación cruzada de 11 bloques."""
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold

from ..augmentation import aumento as au, aumento_diffwave as ad
from ..models.localization import combinacion as cb, retardo_aprendido as ra
from ..models.localization.localizacion import LocalizadorFisico, ModeloML
from . import evaluacion as evl, reparto as rp

ET_HIBRIDO = lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)   # 05c
ET_RETARDO = lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=-1,
                                         random_state=0)                                                     # 06
ELECCION_S5 = {'historico': 'aprendido', 'mayo': 'aprendido', 'julio': 'env_gcc', 'junio24': 'aprendido', 'febrero26': 'aprendido'}

CONDICIONES_HIBRIDO = {
    'sin aumento': None,
    'geometría': [('geometria', 10)],
    'audio30 + geometría (05c)': [('audio', 30), ('geometria', 10)],
    'pulsos reales30 + geometría (control)': [('pulsos_reales', 30), ('geometria', 10)],
    'diffwave30 + geometría': [('diffwave', 30), ('geometria', 10)],
}


def hibrido(banco, condicion, eventos, train, test, nombre):
    if condicion is None:
        m = ModeloML(nombre, ET_HIBRIDO, 'env_gcc', modo='correccion')
    else:
        m = au.ModeloAumentado(nombre, ET_HIBRIDO, banco, condicion, 'env_gcc', modo='correccion')
    return rp.evaluar(m, eventos, train, test, nombre)


def taus_aprendidos(P_real, P_sint, train, test, fabrica=ET_RETARDO):
    """Retardos de los pares reales de `test` con un modelo entrenado con los pares sintéticos cuyos orígenes están todos en `train` y con los pares reales de `train`."""
    tr = set(train)
    S = P_sint[P_sint.origenes.apply(lambda o: o <= tr)]
    Rtr = P_real[P_real.id.isin(train)]
    Rte = P_real[P_real.id.isin(test)]
    D = pd.concat([S, Rtr], ignore_index=True)
    modelo = fabrica().fit(np.stack(D.x.values), (D.tau - D.centro).values)
    pred = Rte.centro.values + np.clip(modelo.predict(np.stack(Rte.x.values)), -ra.MAX_CORR_S, ra.MAX_CORR_S)
    out = {}
    for (eid, i, j), t in zip(zip(Rte.id, Rte.i, Rte.j), pred):
        out.setdefault(eid, {})[(int(i), int(j))] = float(t)
    return out


class FisicoConTaus:
    """Localizador físico robusto con retardos dados (p. ej. aprendidos); env_gcc si el evento no los tiene."""

    def __init__(self, taus):
        self.taus = taus

    def ajustar(self, eventos):
        pass

    def predecir(self, ev):
        e = dict(ev)
        if ev['id'] in self.taus:
            disp = set(np.flatnonzero(ev['registrada']) + 1)
            e.update(id=f"{ev['id']}~taus{id(self.taus)}",
                     tau={p: t for p, t in self.taus[ev['id']].items() if p[0] in disp and p[1] in disp})
        return LocalizadorFisico('env_gcc', robusto=True).predecir(e)


class S5Regla:
    """S5 con el estimador de cada campaña fijado (ELECCION_S5)."""

    def __init__(self, taus):
        self.taus = taus

    def ajustar(self, eventos):
        self.env_, self.apr_ = cb.LocalizadorBayesiano(), cb.LocalizadorBayesiano(taus=self.taus)
        self.env_.ajustar(eventos)
        self.apr_.ajustar(eventos)

    def predecir(self, ev):
        return (self.apr_ if ELECCION_S5[ev['campana']] == 'aprendido' else self.env_).predecir(ev)


def con_respaldo(res, eventos):
    return evl.con_respaldo(res, rp.centro_red(eventos, res.id.tolist()), res.attrs.get('metodo'))


def bloques(ids, k=11, semilla=0):
    ids = np.array(ids)
    return [(list(ids[tr]), list(ids[te])) for tr, te in KFold(k, shuffle=True, random_state=semilla).split(ids)]


def cv11(eventos, des, ids, P_real, banco_base, fabrica_generador, carpeta, n_sint=ad.N_SINT, control=False,
         condiciones=None, verbose=True):
    """Para cada bloque: generador entrenado SOLO con los 40 eventos de entrenamiento del bloque."""
    carpeta.mkdir(parents=True, exist_ok=True)
    condiciones = condiciones or {k: v for k, v in CONDICIONES_HIBRIDO.items() if control or 'control' not in k}
    filas, taus_dw = [], {}
    for b, (train, test) in enumerate(bloques(ids)):
        t0 = time.time()
        ruta = carpeta / f'bloque{b:02d}.pkl'
        if ruta.exists():
            with open(ruta, 'rb') as f:
                banco_dw, P_dw, banco_pr = pickle.load(f)
        else:
            X, meta = ad.ventanas(eventos, des, train)
            gen = fabrica_generador(X, meta, b)
            banco_dw, P_dw = ad.generar_banco(eventos, des, train, gen, 'diffwave', n=n_sint, semilla=b, verbose=False)
            banco_pr = None
            if control:
                banco_pr, _ = ad.generar_banco(eventos, des, train, ad.GeneradorReal(X, meta), 'pulsos_reales',
                                               n=n_sint, semilla=b, verbose=False)
            with open(ruta, 'wb') as f:
                pickle.dump((banco_dw, P_dw, banco_pr), f)
        banco = ad.unir_bancos(banco_base, banco_dw, *([banco_pr] if banco_pr is not None else []))
        for nombre, cond in condiciones.items():
            r = hibrido(banco, cond, eventos, train, test, nombre)
            filas.append(r.assign(condicion=nombre, bloque=b))
        taus_dw.update(taus_aprendidos(P_real, P_dw, train, test))
        if verbose:
            print(f'bloque {b + 1}/11 listo ({time.time() - t0:.0f} s)')
    return pd.concat(filas, ignore_index=True), taus_dw


def tabla_contrastes(E, referencia):
    """Contrastes de Wilcoxon + Holm frente a un método de referencia."""
    from scipy.stats import wilcoxon
    filas = []
    for k in E.columns:
        e = E[k]
        filas.append(dict(metodo=k, mediana_m=e.median(), media_m=e.mean(), p90_m=e.quantile(0.9),
                          **{'<20m_%': 100 * (e < 20).mean()}))
    t = pd.DataFrame(filas).set_index('metodo')
    contr = []
    for a, b in referencia:
        d = E[a] - E[b]
        p = wilcoxon(E[a], E[b]).pvalue if (d != 0).any() else 1.0
        contr.append(dict(contraste=f'{a} vs {b}', mediana_dif_m=d.median(), a_mejor_en=f'{(d < 0).sum()}/{len(d)}', p=p))
    c = pd.DataFrame(contr)
    c['p_holm'], c['significativa'] = evl.holm(c.p)
    return t, c

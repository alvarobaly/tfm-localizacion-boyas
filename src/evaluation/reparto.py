"""Reparto fijo 80/20 por calidad."""
import numpy as np
import pandas as pd

from ..config import C_SONIDO
from ..models.localization import combinacion as cb, retardo_aprendido as ra
from ..models.localization.localizacion import LocalizadorFisico
from . import evaluacion as evl

FRACCION_TRAIN = 0.8


def gdop(P, pos, boyas, c=C_SONIDO):
    """Metros de error de posición por cada ms de error en los retardos (todas las parejas, independientes)."""
    b = np.array(boyas) - 1
    u = (pos - P[b]) / np.hypot(*(pos - P[b]).T)[:, None]      # vector unitario boya -> fuente
    filas = [(u[k] - u[l]) / c for k in range(len(b)) for l in range(k + 1, len(b))]
    J = np.array(filas) * 1e3                                   # s/m -> ms/m
    try:
        return float(np.sqrt(np.trace(np.linalg.inv(J.T @ J))))
    except np.linalg.LinAlgError:
        return np.inf


def calidad_eventos(eventos, tecnica='env_gcc'):
    """Tabla de calidad SIN etiqueta, ordenada de mejor a peor."""
    filas = []
    for eid, ev in eventos.items():
        pos, boyas = LocalizadorFisico(tecnica, robusto=True).localizar(ev)
        nb, rms = cb.fiabilidad_fisico(ev, tecnica)
        g = gdop(ev['pos_boyas_ne'], pos, boyas) if pos is not None else np.inf
        filas.append(dict(id=eid, campana=ev['campana'], boyas_coherentes=nb if pos is not None else 0,
                          rms_ms=rms * 1e3, gdop_m_por_ms=g, rehusa=pos is None))
    q = pd.DataFrame(filas)
    q['desempate'] = np.where(q.boyas_coherentes >= 4, q.rms_ms, q.gdop_m_por_ms)
    q = q.sort_values(['rehusa', 'boyas_coherentes', 'desempate'], ascending=[True, False, True]).reset_index(drop=True)
    q['rango'] = np.arange(1, len(q) + 1)
    return q.drop(columns='desempate')


def partir(calidad, fraccion=FRACCION_TRAIN):
    n = int(round(fraccion * len(calidad)))
    q = calidad.copy()
    q['conjunto'] = np.where(q.rango <= n, 'train', 'test')
    return q, q.loc[q.conjunto == 'train', 'id'].tolist(), q.loc[q.conjunto == 'test', 'id'].tolist()


def evaluar(metodo, eventos, train, test, nombre):
    """Entrena una vez con `train` y predice cada evento de `test` sin etiqueta."""
    metodo.ajustar([eventos[i] for i in train])
    filas = []
    for eid in test:
        ev = eventos[eid]
        prueba = evl.preparar_evento(ev, ev['registrada'], ocultar_etiqueta=True)
        pred = metodo.predecir(prueba)
        aceptado = pred is not None and np.all(np.isfinite(pred))
        real = ev['impacto_ne']
        filas.append(dict(id=eid, campana=ev['campana'], zona=ev['zona'], dentro_red=bool(ev['dentro_red']),
                          n_boyas=int(ev['registrada'].sum()), real_n=real[0], real_e=real[1],
                          pred_n=pred[0] if aceptado else np.nan, pred_e=pred[1] if aceptado else np.nan,
                          aceptado=aceptado, error_m=float(np.hypot(*(np.asarray(pred) - real))) if aceptado else np.nan))
    r = pd.DataFrame(filas)
    r.attrs.update(metodo=nombre, escenario='admisibles_80_20')
    return r


def centro_red(eventos, test):
    """Respaldo: el centro de las boyas disponibles."""
    filas = []
    for eid in test:
        ev = eventos[eid]
        p = np.nanmean(ev['pos_boyas_ne'][ev['registrada']], 0)
        filas.append(dict(id=eid, pred_n=p[0], pred_e=p[1], aceptado=True,
                          error_m=float(np.hypot(*(p - ev['impacto_ne'])))))
    r = pd.DataFrame(filas)
    r.attrs.update(metodo='centro_red')
    return r


def retardos_aprendidos(P, train, test, fabrica):
    """Retardo aprendido de cada par real, sin fuga."""
    tr = set(train)
    X = np.stack(P.x.values)
    delta = (P.tau - P.centro).values
    ok = P.origenes.apply(lambda o: o <= tr)
    m_tr = (ok & ((P.tipo == 'sint') | (P.tipo == 'real'))).values
    m_te = ((P.tipo == 'real') & P.id.isin(test)).values
    modelo = fabrica().fit(X[m_tr], delta[m_tr])
    pred = pd.Series(np.nan, index=P.index)
    pred[m_te] = P.centro[m_te] + np.clip(modelo.predict(X[m_te]), -ra.MAX_CORR_S, ra.MAX_CORR_S)
    cv = ra.validacion_cruzada(P, train, fabrica, usar_reales=True)
    pred[cv.notna()] = cv[cv.notna()]
    R = P[P.tipo == 'real'].assign(aprendido=pred[P.tipo == 'real'])
    return {i: {(a, b): t for a, b, t in zip(g.i, g.j, g.aprendido)} for i, g in R.groupby('id')}


class S5Fijo:
    """S5 adaptado a un reparto fijo: localizador bayesiano con el estimador de retardos elegido POR CAMPAÑA usando solo los eventos de entrenamiento (LOEO interno sobre train)."""

    def __init__(self, taus_aprendidos):
        self.taus = taus_aprendidos

    def ajustar(self, eventos_train):
        self.env_ = cb.LocalizadorBayesiano()
        self.apr_ = cb.LocalizadorBayesiano(taus=self.taus)
        self.env_.ajustar(eventos_train)
        self.apr_.ajustar(eventos_train)
        err = {'env_gcc': {}, 'aprendido': {}}
        for k, ev in enumerate(eventos_train):
            resto = [e for j, e in enumerate(eventos_train) if j != k]
            prueba = evl.preparar_evento(ev, ev['registrada'], ocultar_etiqueta=True)
            for nombre, fab in [('env_gcc', lambda: cb.LocalizadorBayesiano()),
                                ('aprendido', lambda: cb.LocalizadorBayesiano(taus=self.taus))]:
                m = fab(); m.ajustar(resto)
                err[nombre][ev['id']] = float(np.hypot(*(m.predecir(prueba) - ev['impacto_ne'])))
        E = pd.DataFrame(err)
        E['campana'] = [e['campana'] for e in eventos_train]
        self.errores_internos_ = E
        self.eleccion_ = E.groupby('campana')[['env_gcc', 'aprendido']].median().idxmin(axis=1).to_dict()

    def predecir(self, ev):
        m = self.apr_ if self.eleccion_.get(ev['campana']) == 'aprendido' else self.env_
        return m.predecir(ev)

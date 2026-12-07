"""Registro de resultados por campaña y combinaciones de campañas."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..augmentation import aumento as au
from ..models.localization import combinacion as cb, retardo_aprendido as ra
from ..models.localization.lineas_base import CentroRed
from ..models.localization.localizacion import LocalizadorFisico, ModeloML
from ..config import N_MIN_CAMPANA
from . import evaluacion as evl, reparto as rp

SUBCONJUNTOS = {'Histórico': ['historico'], 'Mayo': ['mayo'], 'Julio': ['julio'],
                'Hist. + Mayo': ['historico', 'mayo'], 'Hist. + Julio': ['historico', 'julio'],
                'Mayo + Julio': ['mayo', 'julio'], 'Todo': ['historico', 'febrero26', 'mayo', 'julio']}

AGRUPACION = {'junio24': 'julio'}


def campana_memoria(c):
    return AGRUPACION.get(c, c)

ET = lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
GB = lambda: MultiOutputRegressor(GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05,
                                                             subsample=0.8, random_state=0))
MLP = lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=3000,
                                                           random_state=0))
ET_RETARDO = lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=-1, random_state=0)

S5 = 'S5 · bayesiano + retardos por fuente'


def modelos(banco_geo, banco_audio):
    """Modelos del registro con los bancos de geometría y de audio."""
    sin = {'Centro de la red': lambda: CentroRed(),
           'Físico robusto': lambda: LocalizadorFisico('env_gcc', True),
           'ET directo': lambda: ModeloML('et', ET, 'env_gcc'),
           'GB directo': lambda: ModeloML('gb', GB, 'env_gcc'),
           'MLP directo': lambda: ModeloML('mlp', MLP, 'env_gcc'),
           'ET con físico': lambda: ModeloML('etf', ET, 'env_gcc', con_fisico=True),
           'Híbrido ET': lambda: ModeloML('hib', ET, 'env_gcc', modo='correccion'),
           'Híbrido MLP': lambda: ModeloML('hibm', MLP, 'env_gcc', modo='correccion'),
           'S4 · bayesiano': lambda: cb.LocalizadorBayesiano()}
    con = {'ET con físico + geometría (05a)': lambda: au.ModeloAumentado('a', ET, banco_geo, 'geometria', 'env_gcc', con_fisico=True),
           'Híbrido ET + geometría (05a)': lambda: au.ModeloAumentado('b', ET, banco_geo, 'geometria', 'env_gcc', modo='correccion'),
           'ET con físico + audio30 + geo (05c)': lambda: au.ModeloAumentado('c', ET, banco_audio, [('audio', 30), ('geometria', 10)],
                                                                               'env_gcc', con_fisico=True, n_copias=30),
           'Híbrido ET + audio30 + geo (05c)': lambda: au.ModeloAumentado('d', ET, banco_audio, [('audio', 30), ('geometria', 10)],
                                                                            'env_gcc', modo='correccion', n_copias=30)}
    return sin, con


def loeo_sub(fabrica, eventos, sub_ids):
    """Dejar uno fuera dentro de sub_ids."""
    err = {}
    for e in sub_ids:
        m = fabrica()
        m.ajustar([eventos[i] for i in sub_ids if i != e])
        p = m.predecir(evl.preparar_evento(eventos[e], eventos[e]['registrada'], ocultar_etiqueta=True))
        if p is None or not np.all(np.isfinite(p)):
            p = np.nanmean(eventos[e]['pos_boyas_ne'][eventos[e]['registrada']], 0)
        err[e] = float(np.hypot(*(np.asarray(p) - eventos[e]['impacto_ne'])))
    return pd.Series(err)


def taus_cv(P, sub_ids):
    """Retardos aprendidos con CV dentro del subconjunto: {id: {(i, j): tau}}."""
    R = P[(P.tipo == 'real') & P.id.isin(sub_ids)].copy()
    pred = ra.validacion_cruzada(P[P.id.isin(sub_ids) | (P.tipo == 'sint')], sub_ids, ET_RETARDO, usar_reales=True,
                                 k=min(11, len(sub_ids)))
    R['aprendido'] = pred[R.index]
    return {i: {(a, b): t for a, b, t in zip(g.i, g.j, g.aprendido)} for i, g in R.groupby('id')}


class FisicoConTaus:
    def __init__(self, taus):
        self.taus = taus

    def ajustar(self, eventos):
        pass

    def predecir(self, ev):
        e = dict(ev, id=f"{ev['id']}~apr{id(self.taus)}", tau=self.taus.get(ev['id'], {}))
        return LocalizadorFisico('env_gcc', True).predecir(e)


def evaluar(eventos, ids, P, banco_geo, banco_audio, verbose=True, solo=None, previo=None):
    """Ejecuta todo el registro."""
    import time
    sin, con = modelos(banco_geo, banco_audio)
    camp = {i: eventos[i]['campana'] for i in ids}
    camp_mem = {i: campana_memoria(c) for i, c in camp.items()}
    res, t0 = {}, time.time()
    for nom_s, camps in SUBCONJUNTOS.items():
        if solo is not None and nom_s not in solo:
            if previo is not None:
                res.update({k: v for k, v in previo.items() if k[0] == nom_s})
            continue
        sub = [i for i in ids if camp_mem[i] in camps]
        if len(sub) < N_MIN_CAMPANA:
            if verbose:
                print(f'{nom_s}: solo {len(sub)} evento(s), no se evalúa')
            continue
        for k, f in {**sin, **con}.items():
            res[(nom_s, k)] = loeo_sub(f, eventos, sub)
        taus = taus_cv(P, sub)
        res[(nom_s, 'Físico + retardos aprendidos (06)')] = loeo_sub(lambda: FisicoConTaus(taus), eventos, sub)
        s4 = res[(nom_s, 'S4 · bayesiano')]
        ba = loeo_sub(lambda: cb.LocalizadorBayesiano(taus=taus), eventos, sub)
        s5 = {}
        for e in sub:
            otros = [i for i in sub if camp[i] == camp[e] and i != e]
            s5[e] = ba[e] if otros and ba[otros].median() < s4[otros].median() else s4[e]
        res[(nom_s, S5)] = pd.Series(s5)
        if verbose:
            print(f'{nom_s}: {len(sub)} eventos ({time.time() - t0:.0f} s)')
    return res


def resumen(e):
    return dict(n=len(e), media=e.mean(), dt=e.std(ddof=1) if len(e) > 1 else np.nan, mediana=e.median(),
                p90=e.quantile(0.9), p10=100 * (e < 10).mean())


def tabla(res, modelos_):
    """Tabla larga: una fila por (modelo, subconjunto) con n, media, dt, mediana, p90 y % < 10 m."""
    return pd.DataFrame([dict(modelo=m, subconjunto=s, **resumen(res[(s, m)]))
                         for m in modelos_ for s in SUBCONJUNTOS if (s, m) in res])


def tabla_ancha(T):
    """Formato «media ± dt (mediana | % < 10 m)» con los subconjuntos en columnas."""
    T = T.copy()
    T['celda'] = [f"{a:.0f} ± {b:.0f} ({c:.1f} | {d:.0f} %)" for a, b, c, d in zip(T.media, T.dt, T.mediana, T.p10)]
    W = T.pivot(index='modelo', columns='subconjunto', values='celda')
    return W[[s for s in SUBCONJUNTOS if s in W.columns]]


def analisis_desviacion(res, eventos, des, metodos=('Físico robusto', S5)):
    """Análisis por evento de la dispersión del error."""
    filas = []
    for i in res[('Todo', metodos[0])].index:
        ev = eventos[i]
        disp = list(np.flatnonzero(ev['registrada']) + 1)
        d = des[(des.id == i) & des.boya.isin(disp)]
        centro = np.nanmean(ev['pos_boyas_ne'][ev['registrada']], 0)
        fila = dict(id=i, campana=ev['campana'], dist_centro_m=float(np.hypot(*(ev['impacto_ne'] - centro))),
                    dentro_red=bool(ev.get('dentro_red')), boyas=len(disp),
                    gdop_m_por_ms=rp.gdop(ev['pos_boyas_ne'], ev['impacto_ne'], disp), desfase_max_ms=d.desfase_ms.abs().max())
        for m in metodos:
            fila[m] = res[('Todo', m)][i]
        filas.append(fila)
    A = pd.DataFrame(filas)
    A['desfase_x_gdop_m'] = A.desfase_max_ms * A.gdop_m_por_ms
    aporte = {}
    for m in metodos:
        e = A[m].sort_values(ascending=False)
        tot = ((e - e.mean()) ** 2).sum()
        aporte[m] = dict(media=e.mean(), dt=e.std(), media_sin_3=e.iloc[3:].mean(), dt_sin_3=e.iloc[3:].std(),
                         aporte_varianza_3_peores_pct=100 * ((e.iloc[:3] - e.mean()) ** 2).sum() / tot,
                         corr_log_error_vs_desfase_x_gdop=np.corrcoef(np.log(A[m]), np.log(A.desfase_x_gdop_m))[0, 1])
    dentro = A.groupby('dentro_red')[list(metodos)].agg(['count', 'median', 'mean', 'std'])
    return A.sort_values(metodos[0], ascending=False), pd.DataFrame(aporte).T, dentro

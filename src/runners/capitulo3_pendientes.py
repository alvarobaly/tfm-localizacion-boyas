"""Experimentos complementarios: filtrado wavelet, banda dominante, redes de retardo, RLS y aumento de señal."""
import argparse
import pickle
import time

import numpy as np
import pandas as pd

from ..config import ESCENARIO, RUTA_RESULTADOS

ESC = ESCENARIO
SAL = RUTA_RESULTADOS / 'capitulo3'


def _base():
    from ..evaluation import evaluacion as evl
    eventos, ids, adm, des, ds = evl.cargar_eventos(ESC)
    centro = evl.cargar_resultado('centro_red', ESC)
    fisico = evl.cargar_resultado('fisico_env_gcc_robusto', ESC)
    return eventos, ids, adm, des, ds, centro, fisico


def _loeo(nombre, fabrica, eventos, ids, centro):
    from ..evaluation import evaluacion as evl
    t0 = time.time()
    r = evl.con_respaldo(evl.loeo_eventos(fabrica, eventos, ids, nombre, ESC), centro, nombre)
    evl.guardar_resultado(r, nombre, ESC, carpeta=SAL / 'experimentos')
    print(f'  {nombre}: mediana {r.error_m.median():.2f} m, media {r.error_m.mean():.2f} m ({time.time() - t0:.0f} s)',
          flush=True)
    return r


def _tablas(R, fisico, nombre):
    from ..evaluation import evaluacion as evl
    R = {'fisico_env_gcc_robusto': fisico, **R}
    m = evl.tabla_metricas(R)
    c = evl.tabla_contrastes(R, [(k, 'fisico_env_gcc_robusto') for k in R if k != 'fisico_env_gcc_robusto'])
    p = evl.tabla_metricas(R, 'campana')
    SAL.mkdir(parents=True, exist_ok=True)
    m.to_csv(SAL / f'{nombre}_metricas.csv', index=False)
    c.to_csv(SAL / f'{nombre}_contrastes.csv', index=False)
    p.to_csv(SAL / f'{nombre}_por_campana.csv', index=False)
    print(m.round(2).to_string(index=False))
    print(c.round(4).to_string(index=False), flush=True)


def paso_retardos():
    from ..evaluation.registro import FisicoConTaus
    from ..preprocessing import calidad
    from ..preprocessing.signal_algorithms.retardos_extra import TECNICAS_EXTRA, tdoa_dict_extra
    eventos, ids, adm, des, ds, centro, fisico = _base()
    filas, R = [], {}
    for t in TECNICAS_EXTRA:
        t0 = time.time()
        taus = {}
        for e in ids:
            ev, ref = ds.evento(e), ds.tdoa_ref(e)
            sinc = calidad.mascara_escenario(ev, des, ESC)
            for p, v in tdoa_dict_extra(ev, t).items():
                if sinc[p[0] - 1] and sinc[p[1] - 1]:
                    filas.append(dict(id=e, campana=ev['campana'], tecnica=t, i=p[0], j=p[1],
                                      error_ms=abs(v - ref[p]) * 1e3))
            taus[e] = tdoa_dict_extra(eventos[e], t)
        print(f'{t}: retardos en {time.time() - t0:.0f} s', flush=True)
        R[f'fisico_{t}'] = _loeo(f'fisico_{t}', lambda taus=taus: FisicoConTaus(taus), eventos, ids, centro)
    D = pd.DataFrame(filas)
    SAL.mkdir(parents=True, exist_ok=True)
    D.to_csv(SAL / 'retardos_extra_errores_pares.csv', index=False)
    D['grupo'] = D.campana.replace({'junio24': 'julio'})
    T = D.groupby(['tecnica', 'grupo']).error_ms.agg(mediana='median', p90=lambda s: s.quantile(0.9)).unstack()
    T[('mediana', 'global')] = D.groupby('tecnica').error_ms.median()
    T[('p90', 'global')] = D.groupby('tecnica').error_ms.quantile(0.9)
    T[('n', 'pares')] = D.groupby('tecnica').size()
    T.to_csv(SAL / 'retardos_extra_resumen.csv')
    print(T.round(1).to_string())
    _tablas(R, fisico, 'retardos_extra')


def paso_senal():
    from ..augmentation import aumento as au
    from ..evaluation import registro as rg
    eventos, ids, adm, des, ds, centro, fisico = _base()
    ruta = SAL / 'aumento' / f'banco_senal_{ESC}.pkl'
    if not ruta.exists():
        t0 = time.time()
        au.generar_banco(eventos, ids, list(au.SUBFAMILIAS_SENAL)).guardar(ruta)
        print(f'Banco de señal en {time.time() - t0:.0f} s', flush=True)
    senal = au.Banco.cargar(ruta)
    n_copias = {s: sum(len(c.get(s, [])) for c in senal.copias.values()) for s in au.SUBFAMILIAS_SENAL}
    print('Copias por subfamilia:', n_copias, flush=True)
    pd.Series(n_copias).to_csv(SAL / 'aumento_senal_copias.csv')
    todas = au.Banco.cargar(au.ruta_banco(ESC)).unir(au.Banco.cargar(ruta))
    R = {}
    for cond, banco in (('senal', senal), ('todas', todas)):
        for nom, kw in (('et_con_fisico', dict(con_fisico=True)), ('hibrido_et', dict(modo='correccion'))):
            k = f'{nom}__aum_{cond}'
            R[k] = _loeo(k, lambda k=k, banco=banco, cond=cond, kw=kw: au.ModeloAumentado(k, rg.ET, banco, cond, **kw),
                         eventos, ids, centro)
    _tablas(R, fisico, 'aumento_senal')


def paso_rls():
    from ..models.localization.rls import HibridoRLS
    eventos, ids, adm, des, ds, centro, fisico = _base()
    R = {}
    for l in (1.0, 0.95):
        k = f'hibrido_rls_l{str(l).replace(".", "")}'
        R[k] = _loeo(k, lambda l=l: HibridoRLS(olvido=l), eventos, ids, centro)
    _tablas(R, fisico, 'hibrido_rls')


def paso_redes():
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from ..evaluation.registro import FisicoConTaus
    from ..models.localization import retardo_aprendido as ra
    from ..models.neural.redes_numpy import CNN1D, TCN

    class MLPms:
        """Perceptrón multicapa con el objetivo en milisegundos."""

        def fit(self, X, y):
            self.m = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                                                                  max_iter=300, early_stopping=True, random_state=0))
            self.m.fit(X, np.asarray(y) * 1e3)
            return self

        def predict(self, X):
            return self.m.predict(X) / 1e3

    eventos, ids, adm, des, ds, centro, fisico = _base()
    P = pd.read_pickle(ra.ruta_pares())
    fabricas = {'et': lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.3, n_jobs=-1,
                                                  random_state=0),
                'mlp': MLPms, 'cnn1d': CNN1D, 'tcn': TCN}
    Rp = P[(P.tipo == 'real') & P.id.isin(ids)].copy()
    Rp['err_grueso_ms'] = (Rp.centro - Rp.tau).abs() * 1e3
    R = {}
    for k, f in fabricas.items():
        t0 = time.time()
        ruta_taus = SAL / f'taus_{k}_cv11.pkl'
        if ruta_taus.exists():
            with open(ruta_taus, 'rb') as fh:
                taus = pickle.load(fh)
            Rp[k] = [taus.get(e, {}).get((int(i), int(j)), np.nan) for e, i, j in zip(Rp.id, Rp.i, Rp.j)]
        else:
            Rp[k] = ra.validacion_cruzada(P, ids, f, usar_reales=True)[Rp.index]
            taus = ra.taus_por_evento(Rp, k)
            with open(ruta_taus, 'wb') as fh:
                pickle.dump(taus, fh)
        Rp[f'err_{k}_ms'] = (Rp[k] - Rp.tau).abs() * 1e3
        print(f'{k}: retardos en {time.time() - t0:.0f} s; error mediano {Rp[f"err_{k}_ms"].median():.2f} ms', flush=True)
        R[f'fisico_retardos_{k}'] = _loeo(f'fisico_retardos_{k}', lambda taus=taus: FisicoConTaus(taus), eventos, ids,
                                          centro)
    Rp.drop(columns=['x', 'origenes']).to_csv(SAL / 'redes_retardo_pares.csv', index=False)
    Rp['grupo'] = Rp.campana.replace({'junio24': 'julio'})
    cols = ['err_grueso_ms'] + [f'err_{k}_ms' for k in fabricas]
    T = pd.concat({'mediana': Rp.groupby('grupo')[cols].median().T, 'p90': Rp.groupby('grupo')[cols].quantile(0.9).T},
                  axis=1)
    T[('mediana', 'global')] = Rp[cols].median()
    T[('p90', 'global')] = Rp[cols].quantile(0.9)
    T.to_csv(SAL / 'redes_retardo_resumen.csv')
    print(T.round(2).to_string())
    _tablas(R, fisico, 'redes_retardo')


def main(argv=None):
    pasos = {'retardos': paso_retardos, 'senal': paso_senal, 'rls': paso_rls, 'redes': paso_redes}
    ap = argparse.ArgumentParser()
    ap.add_argument('paso', choices=list(pasos) + ['todo'])
    a = ap.parse_args(argv)
    SAL.mkdir(parents=True, exist_ok=True)
    for k in (pasos if a.paso == 'todo' else [a.paso]):
        print(f'=== {k}', flush=True)
        pasos[k]()


if __name__ == '__main__':
    main()

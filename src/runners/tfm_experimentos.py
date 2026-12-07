"""Cadena de experimentos del TFM, paso a paso."""
import argparse
import pickle
import time

import numpy as np
import pandas as pd

from ..config import ESCENARIO, N_MIN_CAMPANA, RUTA_DATOS, RUTA_ORIGEN, RUTA_RESULTADOS

ESC = ESCENARIO
EXP = RUTA_RESULTADOS / 'experimentos'


def _eventos():
    from ..evaluation import evaluacion as evl
    return evl.cargar_eventos(ESC)


def _guardar_tabla(df, nombre, carpeta=EXP):
    carpeta.mkdir(parents=True, exist_ok=True)
    df.to_csv(carpeta / nombre, index=False)
    print(df.round(2).to_string(index=False))


def _loeo(nombre, fabrica, eventos, ids, centro=None):
    from ..evaluation import evaluacion as evl
    t0 = time.time()
    r = evl.loeo_eventos(fabrica, eventos, ids, nombre, ESC)
    if centro is not None:
        r = evl.con_respaldo(r, centro, nombre)
    evl.guardar_resultado(r, nombre, ESC)
    print(f'  {nombre}: mediana {r.error_m.median():.1f} m ({time.time() - t0:.0f} s)')
    return r


def _centro(eventos, ids):
    from ..evaluation import evaluacion as evl
    from ..models.localization.lineas_base import CentroRed
    f = EXP / f'centro_red__{ESC}.csv'
    return evl.cargar_resultado('centro_red', ESC) if f.exists() else _loeo('centro_red', CentroRed, eventos, ids)


def _bancos():
    from ..augmentation import aumento as au, senales_sinteticas as ss
    geo = au.Banco.cargar(au.ruta_banco(ESC))
    audio = ss.BancoMulti.cargar(ss.ruta_banco(ESC))
    for eid, c in geo.copias.items():
        audio.copias.setdefault(eid, {}).update(c)
    return geo, audio


def paso_datos(a):
    from ..preprocessing.datos import construir_dataset
    print(construir_dataset(RUTA_ORIGEN, RUTA_DATOS))


def paso_sincronizacion(a):
    from ..preprocessing import calidad
    from ..preprocessing.datos import Dataset
    ds = Dataset(RUTA_DATOS)
    C = calidad.detectar_segundo_gps(ds)
    print(f'Errores de segundo GPS corregidos (sin etiqueta): {len(C)} boyas')
    des = calidad.analizar_sincronizacion(ds)
    adm = calidad.eventos_escenarios(ds, des)
    carpeta = calidad.guardar(des, adm)
    calidad.diagnostico_desfases(des).to_csv(carpeta / 'diagnostico_desfases.csv', index=False)
    print('Umbral por campaña (ms):', des.groupby('campana').umbral_ms.first().to_dict())
    print(f'{(~des.sincronizada).sum()} de {len(des)} registros desincronizados tras la corrección')
    print(adm.groupby('campana')[['en_todos', 'en_admisibles', 'en_poligono']].sum())
    sanas = des.loc[des.sincronizada, 'desfase_ms'].abs()
    print(f'Boyas sanas: |desfase| mediano {sanas.median():.1f} ms, P90 {sanas.quantile(0.9):.1f} ms')


def paso_retardos(a):
    from ..evaluation import evaluacion as evl
    from ..preprocessing import calidad
    from ..preprocessing.datos import Dataset
    from ..preprocessing.signal_algorithms import retardos as rt
    ds = Dataset(RUTA_DATOS)
    adm, des = evl.cargar_escenarios()
    filas = []
    for e in calidad.ids_escenario(adm, 'todos' if ESC == 'admisibles' else ESC):
        ev, ref = ds.evento(e), ds.tdoa_ref(e)
        sinc = calidad.mascara_escenario(ev, des, ESC)
        for t in rt.TECNICAS:
            for p, v in rt.tdoa_dict(ev, t).items():
                if sinc[p[0] - 1] and sinc[p[1] - 1]:
                    filas.append(dict(id=e, campana=ev['campana'], tecnica=t, i=p[0], j=p[1], error_ms=abs(v - ref[p]) * 1e3))
    D = pd.DataFrame(filas)
    (RUTA_RESULTADOS / 'retardos').mkdir(parents=True, exist_ok=True)
    D.to_csv(RUTA_RESULTADOS / 'retardos' / 'errores_pares_sincronizados.csv', index=False)
    T = D.groupby(['tecnica', 'campana']).error_ms.agg(mediana='median', p90=lambda s: s.quantile(0.9)).unstack()
    T[('mediana', 'global')] = D.groupby('tecnica').error_ms.median()
    T[('p90', 'global')] = D.groupby('tecnica').error_ms.quantile(0.9)
    T.to_csv(RUTA_RESULTADOS / 'retardos' / 'resumen_tecnicas.csv')
    print(T.round(1))


def paso_lineas_base(a):
    from ..evaluation import evaluacion as evl, registro as rg
    from ..models.localization.lineas_base import CentroRed, MediaEntrenamiento
    from ..models.localization.localizacion import LocalizadorFisico, ModeloML
    eventos, ids, *_ = _eventos()
    c = _loeo('centro_red', CentroRed, eventos, ids)
    metodos = {'media_entrenamiento': MediaEntrenamiento,
               'fisico_env_gcc': lambda: LocalizadorFisico('env_gcc', False),
               'fisico_env_gcc_robusto': lambda: LocalizadorFisico('env_gcc', True),
               'et_directo': lambda: ModeloML('et', rg.ET), 'gb_directo': lambda: ModeloML('gb', rg.GB),
               'mlp_directo': lambda: ModeloML('mlp', rg.MLP),
               'et_con_fisico': lambda: ModeloML('etf', rg.ET, con_fisico=True),
               'hibrido_et': lambda: ModeloML('hib', rg.ET, modo='correccion'),
               'hibrido_mlp': lambda: ModeloML('hibm', rg.MLP, modo='correccion')}
    R = {'centro_red': c}
    for k, f in metodos.items():
        R[k] = _loeo(k, f, eventos, ids, c)
    _guardar_tabla(evl.tabla_metricas(R), 'lineas_base_metricas.csv')
    _guardar_tabla(evl.tabla_metricas({'fisico_env_gcc_robusto': R['fisico_env_gcc_robusto']}, 'campana'),
                   'fisico_por_campana.csv')
    pares = [('fisico_env_gcc_robusto', 'centro_red')] + [(k, 'fisico_env_gcc_robusto') for k in metodos
                                                            if k.startswith(('et', 'gb', 'mlp', 'hib'))]
    _guardar_tabla(evl.tabla_contrastes(R, pares), 'lineas_base_contrastes.csv')


def paso_aumento(a):
    from ..augmentation import aumento as au
    from ..evaluation import evaluacion as evl, registro as rg
    eventos, ids, *_ = _eventos()
    ruta = au.ruta_banco(ESC)
    if not ruta.exists() or a.rehacer:
        subs = au.CONDICIONES['todas'] if a.senal else ['perdida'] + list(au.SUBFAMILIAS_GEOMETRIA)
        t0 = time.time()
        au.generar_banco(eventos, ids, subs).guardar(ruta)
        print(f'Banco 05a ({", ".join(subs)}) en {time.time() - t0:.0f} s -> {ruta}')
    if not a.experimento:
        return
    banco = au.Banco.cargar(ruta)
    c = _centro(eventos, ids)
    R = {}
    for cond in [x for x in ('senal', 'perdida', 'geometria', 'todas') if set(au.CONDICIONES[x]) <= set(banco.subfamilias())]:
        for nom, kw in [('et_con_fisico', dict(con_fisico=True)), ('hibrido_et', dict(modo='correccion'))]:
            k = f'{nom}__aum_{cond}'
            R[k] = _loeo(k, lambda: au.ModeloAumentado(k, rg.ET, banco, cond, **kw), eventos, ids, c)
    _guardar_tabla(evl.tabla_metricas(R), 'aumento_05a_metricas.csv')


def paso_simulacion(a):
    from ..augmentation import aumento as au, simulacion as sim
    from ..evaluation import evaluacion as evl, registro as rg
    eventos, ids, *_ = _eventos()
    ruta = RUTA_RESULTADOS / 'aumento' / f'banco_sim_{ESC}.pkl'
    if not ruta.exists() or a.rehacer:
        b = sim.generar_banco(eventos, ids, n=300).unir(sim.generar_banco(eventos, ids, n=100, local=True))
        b.guardar(ruta)
        print(f'Banco 05b -> {ruta}')
    if not a.experimento:
        return
    banco = au.Banco.cargar(ruta).unir(au.Banco.cargar(au.ruta_banco(ESC)))
    c = _centro(eventos, ids)
    R = {}
    for cond in [[('sim', 100)], [('sim', 100), ('geometria', 10)], [('gauss_local', 30), ('geometria', 10)]]:
        k = 'hibrido_et__aum_' + '_'.join(f'{x}{n}' for x, n in cond)
        R[k] = _loeo(k, lambda: au.ModeloAumentado(k, rg.ET, banco, cond, modo='correccion'), eventos, ids, c)
    _guardar_tabla(evl.tabla_metricas(R), 'simulacion_05b_metricas.csv')


def paso_senales(a):
    from ..augmentation import aumento as au, senales_sinteticas as ss
    from ..evaluation import evaluacion as evl, registro as rg
    from ..models.localization import retardo_aprendido as ra
    eventos, ids, adm, des, _ = _eventos()
    ruta = ss.ruta_banco(ESC)
    if not ruta.exists() or a.rehacer:
        t0 = time.time()
        banco, P_sint = ss.generar_banco(eventos, des, ids, n=ss.N_SINT)
        banco.guardar(ruta)
        P = pd.concat([ra.pares_reales(eventos), P_sint], ignore_index=True)
        ra.ruta_pares().parent.mkdir(parents=True, exist_ok=True)
        P.to_pickle(ra.ruta_pares())
        print(f'Banco 05c y {len(P)} pares de retardo en {time.time() - t0:.0f} s')
        err = ss.error_retardos(banco).groupby('campana').err_ms.median()
        print('Error mediano de env_gcc en los sintéticos (ms):', err.round(2).to_dict())
    geo, audio = _bancos()
    c = _centro(eventos, ids)
    R = {}
    for k, f in {'et_con_fisico__aum_audio30_geometria': lambda: au.ModeloAumentado(
                     'c', rg.ET, audio, [('audio', 30), ('geometria', 10)], con_fisico=True),
                 'hibrido_et__aum_audio30_geometria': lambda: au.ModeloAumentado(
                     'd', rg.ET, audio, [('audio', 30), ('geometria', 10)], modo='correccion')}.items():
        R[k] = _loeo(k, f, eventos, ids, c)
    R['fisico_env_gcc_robusto'] = evl.cargar_resultado('fisico_env_gcc_robusto', ESC)
    _guardar_tabla(evl.tabla_metricas(R), 'senales_05c_metricas.csv')


def _taus_cv(P, ids):
    from ..evaluation import registro as rg
    from ..models.localization import retardo_aprendido as ra
    R = P[(P.tipo == 'real') & P.id.isin(ids)].copy()
    R['aprendido'] = ra.validacion_cruzada(P, ids, rg.ET_RETARDO, usar_reales=True)[R.index]
    return R, ra.taus_por_evento(R)


def paso_retardo_aprendido(a):
    from ..evaluation import evaluacion as evl, registro as rg
    from ..models.localization import retardo_aprendido as ra
    eventos, ids, *_ = _eventos()
    P = pd.read_pickle(ra.ruta_pares())
    R, taus = _taus_cv(P, ids)
    with open(RUTA_RESULTADOS / 'aumento' / 'taus_aprendidos_cv11.pkl', 'wb') as f:
        pickle.dump(taus, f)
    R['err_envolvente_ms'] = (R.centro - R.tau).abs() * 1e3
    R['err_aprendido_ms'] = (R.aprendido - R.tau).abs() * 1e3
    print(R.groupby('campana')[['err_envolvente_ms', 'err_aprendido_ms']].median().round(2))
    c = _centro(eventos, ids)
    r = _loeo('fisico_retardos_aprendidos', lambda: rg.FisicoConTaus(taus), eventos, ids, c)
    f = evl.cargar_resultado('fisico_env_gcc_robusto', ESC)
    _guardar_tabla(evl.tabla_metricas({'fisico_env_gcc_robusto': f, 'fisico_retardos_aprendidos': r}, 'campana'),
                   'retardo_aprendido_06_por_campana.csv')


def paso_sistema_final(a):
    from ..augmentation import aumento as au
    from ..evaluation import evaluacion as evl, registro as rg
    from ..models.localization import combinacion as cb
    from ..models.localization.localizacion import LocalizadorFisico
    eventos, ids, *_ = _eventos()
    with open(RUTA_RESULTADOS / 'aumento' / 'taus_aprendidos_cv11.pkl', 'rb') as f:
        taus = pickle.load(f)
    geo, audio = _bancos()
    c = _centro(eventos, ids)
    hib = lambda: au.ModeloAumentado('d', rg.ET, audio, [('audio', 30), ('geometria', 10)], modo='correccion')
    R = {'fisico': evl.cargar_resultado('fisico_env_gcc_robusto', ESC)}
    R['S1'] = _loeo('S1', lambda: cb.Promedio(LocalizadorFisico('env_gcc', True), hib()), eventos, ids, c)
    R['S2'] = _loeo('S2', lambda: cb.ReglaAdaptativa(hib()), eventos, ids, c)
    fis_apr = evl.cargar_resultado('fisico_retardos_aprendidos', ESC)
    R['S3'] = cb.seleccion_por_fuente({'env_gcc': R['fisico'], 'aprendido': fis_apr}, 'S3')
    R['S4'] = _loeo('S4', cb.LocalizadorBayesiano, eventos, ids, c)
    ba = _loeo('bayesiano_retardos_aprendidos', lambda: cb.LocalizadorBayesiano(taus=taus), eventos, ids, c)
    R['S5'] = cb.seleccion_por_fuente({'env_gcc': R['S4'], 'aprendido': ba}, 'S5')
    hl = evl.cargar_resultado('hibrido_et__aum_audio30_geometria', ESC).set_index('id')
    s6 = R['S5'].set_index('id').copy()
    s6[['pred_n', 'pred_e']] = 0.5 * s6[['pred_n', 'pred_e']] + 0.5 * hl[['pred_n', 'pred_e']]
    s6['error_m'] = np.hypot(s6.pred_n - s6.real_n, s6.pred_e - s6.real_e)
    R['S6'] = s6.reset_index()
    for k in ('S3', 'S5', 'S6'):
        evl.guardar_resultado(R[k], k, ESC)
    _guardar_tabla(evl.tabla_metricas(R), 'sistema_final_metricas.csv')
    _guardar_tabla(evl.tabla_metricas(R, 'campana'), 'sistema_final_por_campana.csv')
    _guardar_tabla(evl.tabla_contrastes(R, [(k, 'fisico') for k in ('S1', 'S2', 'S3', 'S4', 'S5', 'S6')]),
                   'sistema_final_contrastes.csv')
    ic = pd.DataFrame([dict(metodo=k, ic95_mediana=tuple(np.round(evl.bootstrap_mediana(r.error_m), 1)))
                       for k, r in R.items()])
    _guardar_tabla(ic, 'sistema_final_bootstrap.csv')


def paso_reparto(a):
    from sklearn.ensemble import ExtraTreesRegressor
    from scipy.stats import wilcoxon
    from ..augmentation import aumento as au
    from ..evaluation import evaluacion as evl, registro as rg, reparto as rp
    from ..models.localization.localizacion import LocalizadorFisico
    from ..models.localization import retardo_aprendido as ra
    eventos, ids, *_ = _eventos()
    salida = EXP / 'reparto_80_20'
    salida.mkdir(parents=True, exist_ok=True)
    q, train, test = rp.partir(rp.calidad_eventos(eventos))
    q.to_csv(salida / 'calidad_y_reparto.csv', index=False)
    print(len(train), 'train ·', len(test), 'test:', test)
    centro = rp.centro_red(eventos, test)
    geo, audio = _bancos()
    P = pd.read_pickle(ra.ruta_pares())
    s5 = rp.S5Fijo(rp.retardos_aprendidos(P, train, test, rg.ET_RETARDO))
    res = {'Físico robusto': evl.con_respaldo(rp.evaluar(LocalizadorFisico('env_gcc', True), eventos, train, test, 'f'),
                                              centro, 'Físico robusto'),
           'Híbrido ET': rp.evaluar(au.ModeloAumentado('h', rg.ET, audio, [('audio', 30), ('geometria', 10)],
                                                       modo='correccion'), eventos, train, test, 'Híbrido ET'),
           'S5': rp.evaluar(s5, eventos, train, test, 'S5')}
    print('Estimador elegido por campaña (solo con train):', s5.eleccion_)
    E = pd.DataFrame({k: r.set_index('id').error_m.loc[test] for k, r in res.items()})
    filas = []
    for k in E:
        e = E[k]
        fila = dict(metodo=k, mediana_m=e.median(), media_m=e.mean(), p90_m=e.quantile(0.9), **{'<20m_%': 100 * (e < 20).mean()})
        if k != 'Físico robusto':
            fila.update(p_vs_fisico=wilcoxon(e, E['Físico robusto']).pvalue,
                        mejor_que_fisico_en=f"{(e < E['Físico robusto']).sum()}/{len(e)}")
        filas.append(fila)
    T = pd.DataFrame(filas)
    T.loc[T.p_vs_fisico.notna(), 'p_holm'] = evl.holm(T.p_vs_fisico.dropna())[0]
    T.to_csv(salida / 'metricas.csv', index=False)
    E.assign(campana=[eventos[i]['campana'] for i in E.index]).to_csv(salida / 'errores_por_evento.csv')
    print(T.round(3).to_string(index=False))


def paso_registro(a):
    from ..evaluation import evaluacion as evl, registro as rg
    from ..models.localization import retardo_aprendido as ra
    eventos, ids, adm, des, _ = _eventos()
    salida = RUTA_RESULTADOS / 'registro'
    salida.mkdir(parents=True, exist_ok=True)
    geo, audio = _bancos()
    P = pd.read_pickle(ra.ruta_pares())
    f = salida / 'registro_res.pkl'
    if f.exists() and not a.rehacer:
        res = pickle.load(open(f, 'rb'))
    else:
        res = rg.evaluar(eventos, ids, P, geo, audio)
        pickle.dump(res, open(f, 'wb'))
    sin, con = rg.modelos(geo, audio)
    grupos = {'A': list(sin) + ['Físico + retardos aprendidos (06)'], 'B': ['Físico robusto'] + list(con),
              'C': ['Físico robusto', 'S4 · bayesiano', rg.S5]}
    for k, ms in grupos.items():
        T = rg.tabla(res, ms)
        T.to_csv(salida / f'tabla_{k}.csv', index=False)
        rg.tabla_ancha(T).to_csv(salida / f'tabla_{k}_ancha.csv')
        print('Tabla', k)
        print(rg.tabla_ancha(T).to_string())
    A, aporte, dentro = rg.analisis_desviacion(res, eventos, des)
    A.to_csv(salida / 'analisis_dt.csv', index=False)
    aporte.to_csv(salida / 'analisis_dt_aporte.csv')
    print(aporte.round(2))


def _por_campana(eventos, ids, campanas=('junio24', 'historico', 'febrero26', 'mayo', 'julio')):
    """Campañas con >= N_MIN_CAMPANA disparos y, si hay más de una campaña en los datos, 'todas' (juntas)."""
    out = {}
    for c in campanas:
        sub = [i for i in ids if eventos[i]['campana'] == c]
        if len(sub) >= N_MIN_CAMPANA:
            out[c] = (eventos, sub)
        else:
            print(f'  {c}: solo {len(sub)} disparo(s) en el escenario {ESC}; no se evalúa por separado')
    if len({eventos[i]['campana'] for i in ids}) > 1 and set(campanas) >= {eventos[i]['campana'] for i in ids}:
        out['todas'] = (eventos, list(ids))
    return out


def paso_protocolos(a):
    """3 campañas x 3 protocolos (LOEO, 80/20 repetido, 80/20 con disparos < 10 m), todos los modelos, sin aumento."""
    from ..evaluation import protocolos as pr
    eventos, ids, *_ = _eventos()
    por_camp = _por_campana(eventos, ids)
    E, T = pr.ejecutar(por_camp, repeticiones=a.repeticiones)
    salida = RUTA_RESULTADOS / 'protocolos'
    salida.mkdir(parents=True, exist_ok=True)
    E.to_csv(salida / 'errores.csv', index=False)
    T.to_csv(salida / 'resumen.csv', index=False)
    W = pr.tabla_ancha(T, tuple(por_camp))
    W.to_csv(salida / 'tabla_resumen.csv')
    print(W.to_string())


def paso_aumento_protocolos(a):
    """Híbrido conmutado + aumento en proporción moderada (geometría, física, audio) con optimización anidada."""
    from ..evaluation import aumento_protocolos as ap
    eventos, ids, adm, des, _ = _eventos()
    if not ap.ruta_bancos().exists() or a.rehacer:
        from ..augmentation import aumento as au, simulacion as sim, senales_sinteticas as ss
        from ..models.localization import retardo_aprendido as ra
        geo = au.generar_banco(eventos, ids, ['desplazamiento', 'giro'], n=2, verbose=False)
        fis = sim.generar_banco(eventos, ids, n=4, local=True)
        aud, Ps = ss.generar_banco(eventos, des, ids, n=4, verbose=False)
        ap.ruta_bancos().parent.mkdir(parents=True, exist_ok=True)
        with open(ap.ruta_bancos(), 'wb') as f:
            pickle.dump(dict(geometria=geo.copias, fisica=fis.copias, audio=aud.copias), f)
        pd.concat([ra.pares_reales(eventos), Ps], ignore_index=True).to_pickle(
            RUTA_RESULTADOS / 'aumento' / 'pares_proporcion.pkl')
    camps = a.campanas or ['junio24', 'historico', 'febrero26', 'mayo', 'julio']
    por_camp = {'todas': (eventos, list(ids))} if camps == ['todas'] else _por_campana(eventos, ids, camps)
    prots = tuple(a.protocolos or ('loeo', '80_20'))
    E, T = ap.ejecutar(por_camp, protocolos=prots, repeticiones=min(a.repeticiones, 20))
    salida = RUTA_RESULTADOS / 'aumento_protocolos'
    salida.mkdir(parents=True, exist_ok=True)
    sufijo = '_'.join(por_camp) + ('' if a.protocolos is None else '__' + '_'.join(prots))
    E.to_csv(salida / f'errores_{sufijo}.csv', index=False)
    T.to_csv(salida / f'resumen_{sufijo}.csv', index=False)
    print(T.round(1).to_string(index=False))


PASOS = {'datos': paso_datos, 'sincronizacion': paso_sincronizacion, 'retardos': paso_retardos,
         'lineas-base': paso_lineas_base, 'aumento': paso_aumento, 'simulacion': paso_simulacion,
         'senales': paso_senales, 'retardo-aprendido': paso_retardo_aprendido, 'sistema-final': paso_sistema_final,
         'reparto': paso_reparto, 'registro': paso_registro, 'protocolos': paso_protocolos,
         'aumento-protocolos': paso_aumento_protocolos}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('paso', choices=list(PASOS) + ['todo'])
    p.add_argument('--experimento', action='store_true', help='05a/05b: además del banco, evalúa los modelos')
    p.add_argument('--senal', action='store_true', help='05a: incluye las copias de audio (ruido, filtro, saturación; lento)')
    p.add_argument('--rehacer', action='store_true', help='regenera bancos y resultados guardados')
    p.add_argument('--repeticiones', type=int, default=50, help='protocolos: repeticiones del reparto 80/20')
    p.add_argument('--campanas', nargs='*', help="aumento-protocolos: campañas a ejecutar (por defecto, todas por separado "
                                                "y juntas; 'todas' = solo el conjunto completo)")
    p.add_argument('--protocolos', nargs='*', help='aumento-protocolos: loeo y/o 80_20 (por defecto, los dos)')
    a = p.parse_args(argv)
    pasos = list(PASOS) if a.paso == 'todo' else [a.paso]
    for k in pasos:
        print(f'\n=== {k} ===')
        t0 = time.time()
        PASOS[k](a)
        print(f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()

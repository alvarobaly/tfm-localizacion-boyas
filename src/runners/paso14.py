"""Detector del inicio de la llegada y fiabilidad de cada localización (conjunto de 36 disparos)."""
import os
import sys

if __name__ == '__main__':
    os.environ.setdefault('BOYAS_DATOS', 'DATA/datos_finales')
    os.environ.setdefault('BOYAS_ESCENARIO', 'todos')
    os.environ.setdefault('BOYAS_RESULTADOS', 'results/tfm/datos_finales')

import numpy as np
import pandas as pd

from ..config import RUTA_RESULTADOS

SALIDA = RUTA_RESULTADOS / 'paso14'
EXP = RUTA_RESULTADOS / 'experimentos'
EVENTO_EJEMPLO = ('20260506_T09', '20260630_T05')


def _eventos():
    from ..evaluation import evaluacion as evl
    ev, ids, adm, des, ds = evl.cargar_eventos('todos')
    return ev, ids, ds


def _resultado(nombre):
    return pd.read_csv(EXP / f'{nombre}__todos.csv')


def errores_retardo(ev, ids, ds):
    """Error |tau - tau_ref| (ms) de cada par y técnica."""
    from ..preprocessing.signal_algorithms import llegadas_inicio as li, retardos as rt
    filas = []
    for e in ids:
        ref = ds.tdoa_ref(e)
        T = {'env_gcc': rt.tdoa_dict(ev[e], 'env_gcc')}
        T.update({t: li.tdoa_inicio(ev[e], t) for t in li.TECNICAS_INICIO})
        for t, d in T.items():
            for (i, j), v in d.items():
                filas.append(dict(id=e, campana=ev[e]['campana'], zona=ev[e]['zona'], tecnica=t, i=i, j=j,
                                  error_ms=abs(v - ref[(i, j)]) * 1e3))
    return pd.DataFrame(filas)


def resumen_retardos(D):
    T = D.pivot_table(index='tecnica', columns='zona', values='error_ms', aggfunc='median')
    T['mediana_global'] = D.groupby('tecnica').error_ms.median()
    T['p90_global'] = D.groupby('tecnica').error_ms.quantile(0.9)
    return T.sort_values('mediana_global')


def localizacion_por_tecnica(ev, ids):
    """Físico robusto con los retardos de cada técnica (sin entrenamiento: no hace falta LOEO)."""
    from ..models.localization.localizacion import LocalizadorFisico
    from ..preprocessing.signal_algorithms import llegadas_inicio as li
    filas = []
    for t in ('env_gcc',) + li.TECNICAS_INICIO:
        for e in ids:
            E = dict(ev[e])
            if t != 'env_gcc':
                E['tau'] = li.tdoa_inicio(E, t)
            p = LocalizadorFisico('env_gcc', robusto=True).predecir(E)
            err = float(np.hypot(*(p - E['impacto_ne']))) if p is not None else np.nan
            filas.append(dict(tecnica=t, id=e, zona=E['zona'], error_m=err))
    return pd.DataFrame(filas)


def resumen_localizacion(L):
    g = L.groupby('tecnica').error_m
    T = pd.DataFrame(dict(mediana_m=g.median(), media_m=g.mean(), dt_m=g.std(), p90_m=g.quantile(0.9),
                          lt10_pct=g.apply(lambda s: 100 * (s < 10).mean()), localizados=g.count()))
    Z = L.pivot_table(index='tecnica', columns='zona', values='error_m', aggfunc='median').add_prefix('mediana_')
    return T.join(Z).sort_values('mediana_m')


def residuos_por_boya(ev, ids, ds, metodo='aic'):
    """Inicio detectado menos el inicio coherente con la referencia (ms), centrado en la mediana del evento."""
    from ..preprocessing.signal_algorithms import llegadas_inicio as li
    filas = []
    for e in ids:
        E, ref = ev[e], ds.tdoa_ref(e)
        B = [int(b) + 1 for b in np.flatnonzero(E['registrada'])]
        rel = {B[0]: 0.0, **{b: ref[(B[0], b)] for b in B[1:]}}
        t = {b: li.inicio_llegada(E['audio'][b - 1], float(E['fs'][b - 1]), metodo) for b in B}
        r = np.array([t[b] - rel[b] for b in B])
        r -= np.median(r)
        filas += [dict(id=e, zona=E['zona'], boya=b, residuo_ms=v * 1e3) for b, v in zip(B, r)]
    return pd.DataFrame(filas)


def figura_inicio(ev, ds, eid, ruta=None):
    """Señal de cada boya alrededor de la llegada: inicio coherente con la referencia, env_gcc (rojo) y AIC (negro)."""
    import matplotlib.pyplot as plt
    from ..preprocessing.signal_algorithms import llegadas_inicio as li, retardos as rt
    from ..preprocessing.signal_algorithms.senal import limpiar, prefiltrar
    E, ref = ev[eid], ds.tdoa_ref(eid)
    B = [int(b) + 1 for b in np.flatnonzero(E['registrada'])]
    rel = {B[0]: 0.0, **{b: ref[(B[0], b)] for b in B[1:]}}
    S = {b: prefiltrar(limpiar(E['audio'][b - 1]), float(E['fs'][b - 1])) for b in B}
    t_env = {b: rt.llegada_envolvente(S[b], float(E['fs'][b - 1]), filtrar=False) for b in B}
    t_aic = {b: li.inicio_llegada(E['audio'][b - 1], float(E['fs'][b - 1]), 'aic') for b in B}
    off = np.median([t_env[b] - rel[b] for b in B])
    fig, ax = plt.subplots(len(B), 1, figsize=(10, 1.8 * len(B)), sharex=True)
    for k, b in enumerate(B):
        fs = float(E['fs'][b - 1])
        x, tr = S[b], off + rel[b]
        tt = np.arange(x.size) / fs - tr
        m = (tt > -0.1) & (tt < 0.2)
        ax[k].plot(tt[m] * 1e3, x[m] / np.abs(x[m]).max(), lw=0.5, color='#52514e')
        ax[k].axvline(0, color='#2e9e5b', lw=1.5, label='coherente con la referencia')
        ax[k].axvline((t_env[b] - tr) * 1e3, color='#d6452a', ls='--', label='env_gcc')
        ax[k].axvline((t_aic[b] - tr) * 1e3, color='black', ls=':', label='AIC')
        ax[k].set_ylabel(f'B{b}')
    ax[0].legend(loc='upper right', fontsize=7, ncol=3)
    ax[0].set_title(f'{eid} · llegada en cada boya', loc='left', fontsize=10)
    ax[-1].set_xlabel('tiempo respecto a la llegada coherente con la referencia (ms)')
    plt.tight_layout()
    if ruta:
        fig.savefig(ruta, dpi=110)
    return fig


def paso_retardos():
    ev, ids, ds = _eventos()
    SALIDA.mkdir(parents=True, exist_ok=True)
    D = errores_retardo(ev, ids, ds)
    D.to_csv(SALIDA / 'errores_retardo_inicio.csv', index=False)
    T = resumen_retardos(D)
    T.to_csv(SALIDA / 'resumen_retardo_inicio.csv')
    print(T.round(1))
    R = residuos_por_boya(ev, ids, ds)
    R.to_csv(SALIDA / 'residuos_por_boya_aic.csv', index=False)
    (SALIDA / 'figuras').mkdir(exist_ok=True)
    for e in EVENTO_EJEMPLO:
        figura_inicio(ev, ds, e, SALIDA / 'figuras' / f'inicio_{e}.png')
    return D, T, R


def paso_localizacion():
    ev, ids, _ = _eventos()
    SALIDA.mkdir(parents=True, exist_ok=True)
    L = localizacion_por_tecnica(ev, ids)
    L.to_csv(SALIDA / 'localizacion_inicio.csv', index=False)
    T = resumen_localizacion(L)
    T.to_csv(SALIDA / 'resumen_localizacion_inicio.csv')
    print(T.round(1))
    return L, T


def paso_fiabilidad(umbral_desacuerdo_m=10.0):
    import matplotlib.pyplot as plt
    from ..evaluation import fiabilidad as fb
    ev, ids, _ = _eventos()
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / 'figuras').mkdir(exist_ok=True)
    ind = fb.tabla_indicadores(ev, ids, _resultado('hibrido_et'))
    tablas, umbral, curvas = [], [], {}
    for nombre, etiqueta in (('fisico_env_gcc_robusto', 'Físico robusto'), ('S1', 'S1')):
        err = _resultado(nombre).set_index('id').error_m
        I = ind.copy()
        I['aprendida'] = I.id.map(fb.fiabilidad_aprendida(ind, err))
        T = fb.resumen_coberturas(err, I)
        T.insert(0, 'sistema', etiqueta)
        tablas.append(T)
        I = I.set_index('id')
        curvas[etiqueta] = {c: fb.curva_cobertura(err, I[c], fb.MAYOR_PEOR[c]) for c in ('desacuerdo_m', 'gdop', 'rms_ms')}
        curvas[etiqueta]['ideal (con etiqueta)'] = fb.curva_cobertura(err, err, True)
        ok = I.desacuerdo_m.reindex(err.index) <= umbral_desacuerdo_m
        for grupo, m in (('entregados', ok), ('revisar', ~ok)):
            e = err[m]
            umbral.append(dict(sistema=etiqueta, grupo=grupo, n=int(m.sum()), mediana_m=e.median(), media_m=e.mean(),
                               dt_m=e.std(), p90_m=e.quantile(0.9), lt10_pct=100 * (e < 10).mean(),
                               eventos=' '.join(err.index[m])))
        I.assign(error_m=err).to_csv(SALIDA / f'indicadores_{nombre}.csv')
    T = pd.concat(tablas, ignore_index=True)
    T.to_csv(SALIDA / 'fiabilidad_coberturas.csv', index=False)
    U = pd.DataFrame(umbral)
    U.to_csv(SALIDA / 'fiabilidad_umbral_desacuerdo.csv', index=False)
    print(T.round(2).to_string(index=False))
    print(U.drop(columns='eventos').round(1).to_string(index=False))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    estilos = {'desacuerdo_m': ('#2a78d6', '-'), 'gdop': ('#e08a1e', '-'), 'rms_ms': ('#8a8984', '-'),
               'ideal (con etiqueta)': ('black', ':')}
    for ax, (sist, cs) in zip(axs, curvas.items()):
        for c, cur in cs.items():
            col, ls = estilos[c]
            ax.plot(cur.cobertura_pct, cur.media_m, color=col, ls=ls, label=c)
        ax.set_title(sist, loc='left', fontsize=10)
        ax.set_xlabel('cobertura: disparos entregados (%)')
        ax.invert_xaxis()
        ax.set_xlim(100, 30)
    axs[0].set_ylabel('error medio de los entregados (m)')
    axs[1].legend(fontsize=8)
    plt.tight_layout()
    fig.savefig(SALIDA / 'figuras' / 'curva_error_cobertura.png', dpi=110)
    return T, U


PASOS = {'retardos': paso_retardos, 'localizacion': paso_localizacion, 'fiabilidad': paso_fiabilidad}


def main(argv=None):
    import matplotlib
    matplotlib.use('Agg')
    argv = sys.argv[1:] if argv is None else argv
    for p in (argv or list(PASOS)):
        print(f'\n=== 14 · {p}')
        PASOS[p]()


if __name__ == '__main__':
    main()

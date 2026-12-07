"""Curvas de entrenamiento y sensibilidad de los modelos (apartado 5.7 de la memoria)."""
import os
import sys
import time
import warnings

if __name__ == '__main__':
    os.environ.setdefault('BOYAS_DATOS', 'DATA/datos_finales')
    os.environ.setdefault('BOYAS_ESCENARIO', 'todos')
    os.environ.setdefault('BOYAS_RESULTADOS', 'results/tfm/datos_finales')

import numpy as np
import pandas as pd

from ..config import RUTA_RESULTADOS, SEMILLA

SALIDA = RUTA_RESULTADOS / 'curvas'
FIGURAS = SALIDA / 'figuras'


def _matrices():
    """Características de los 36 disparos, sin y con la estimación física (no dependen del entrenamiento)."""
    from ..evaluation import evaluacion as evl
    from ..models.localization.localizacion import LocalizadorFisico, caracteristicas
    eventos, ids, *_ = evl.cargar_eventos('todos')
    f = LocalizadorFisico('env_gcc', True)
    X, Xf, C, PF, Y, camp = [], [], [], [], [], []
    for i in ids:
        ev = eventos[i]
        x0, c, _ = caracteristicas(ev, 'env_gcc', None)
        x1, _, pf = caracteristicas(ev, 'env_gcc', f)
        X.append(x0); Xf.append(x1); C.append(c); PF.append(c if pf is None else pf)
        Y.append(np.asarray(ev['impacto_ne'], float)); camp.append(ev['campana'])
    return dict(ids=list(ids), X=np.array(X), Xf=np.array(Xf), C=np.array(C), PF=np.array(PF), Y=np.array(Y),
                camp=np.array(camp))


def _pliegues(n):
    for k in range(n):
        yield k, np.r_[0:k, k + 1:n]


def _et(n_arboles=300, semilla=SEMILLA):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(n_estimators=n_arboles, min_samples_leaf=2, random_state=semilla, n_jobs=-1)


def paso_redes():
    """Pérdida de Huber por época de la CNN 1D y la TCN, en entrenamiento y en los pares reales de prueba."""
    from sklearn.model_selection import KFold
    from ..evaluation import evaluacion as evl
    from ..models.localization import retardo_aprendido as ra
    from ..models.neural.redes_numpy import CNN1D, TCN, N_CANALES, N_PUNTOS

    def huber(r, d=1.0):
        a = np.abs(r)
        return float(np.where(a <= d, 0.5 * r ** 2, d * (a - 0.5 * d)).mean())

    def ajustar_con_registro(red, Xtr, ytr, Xva, yva):
        """Mismo bucle que _RedBase.fit, guardando la pérdida al final de cada época."""
        rng = np.random.default_rng(red.semilla)
        Xtr = np.asarray(Xtr, float).reshape(-1, N_CANALES, N_PUNTOS)
        red.mu_ = Xtr.mean((0, 2), keepdims=True)
        red.sd_ = Xtr.std((0, 2), keepdims=True) + 1e-9
        Xn = (Xtr - red.mu_) / red.sd_
        y, yv = np.asarray(ytr) * 1e3, np.asarray(yva) * 1e3
        red.red_ = red._construir(rng)
        ps = red.red_.params()
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        filas = []
        for ep in range(red.epocas):
            orden = rng.permutation(len(Xn))
            for s in range(0, len(Xn), red.lote):
                idx = orden[s:s + red.lote]
                for p in ps:
                    p.g[...] = 0.0
                r = red.red_.forward(Xn[idx])[:, 0] - y[idx]
                g = np.where(np.abs(r) <= red.delta_huber, r, red.delta_huber * np.sign(r)) / len(idx)
                red.red_.backward(g[:, None])
                t += 1
                for p in ps:
                    p.m = b1 * p.m + (1 - b1) * p.g
                    p.s = b2 * p.s + (1 - b2) * p.g ** 2
                    p.v -= red.tasa * (p.m / (1 - b1 ** t)) / (np.sqrt(p.s / (1 - b2 ** t)) + eps)
            ptr = red.predict(Xtr.reshape(len(Xtr), -1)) * 1e3
            pva = red.predict(Xva) * 1e3
            filas.append(dict(epoca=ep + 1, huber_train=huber(ptr - y), huber_val=huber(pva - yv),
                              mae_val=float(np.median(np.abs(pva - yv)))))
        return pd.DataFrame(filas)

    P = pd.read_pickle(ra.ruta_pares())
    _, ids, *_ = evl.cargar_eventos('todos')
    ids = np.array(list(ids))
    res = []
    for f, (tr, te) in enumerate(KFold(11, shuffle=True, random_state=SEMILLA).split(ids)):
        train, test = set(ids[tr]), set(ids[te])
        m_tr = ((P.tipo == 'sint') & P.origenes.apply(lambda o: o <= train)) | ((P.tipo == 'real') & P.id.isin(train))
        m_te = (P.tipo == 'real') & P.id.isin(test)
        Xtr, ytr = np.stack(P.x[m_tr]), (P.tau - P.centro)[m_tr].values
        Xva, yva = np.stack(P.x[m_te]), (P.tau - P.centro)[m_te].values
        for nombre, clase in [('CNN 1D', CNN1D), ('TCN', TCN)]:
            t0 = time.time()
            h = ajustar_con_registro(clase(SEMILLA), Xtr, ytr, Xva, yva)
            h['red'], h['pliegue'], h['n_train'], h['n_val'] = nombre, f, len(Xtr), len(Xva)
            res.append(h)
            print(f'  bloque {f} · {nombre}: {len(Xtr)} pares · {time.time() - t0:.0f} s', flush=True)
            pd.concat(res).to_csv(SALIDA / 'redes_por_epoca.csv', index=False)


def paso_sensibilidad():
    """Extra-Trees frente al número de árboles, gradient boosting por etapas y perceptrón frente a las iteraciones."""
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    D = _matrices()
    X, Xf, C, PF, Y = D['X'], D['Xf'], D['C'], D['PF'], D['Y']
    n = len(Y)
    filas = []
    for na in (10, 30, 100, 300, 1000):
        for s in range(5):
            eh, ef = [], []
            for k, tr in _pliegues(n):
                m = _et(na, s).fit(Xf[tr], Y[tr] - PF[tr]); eh.append(np.hypot(*(PF[k] + m.predict(Xf[k:k + 1])[0] - Y[k])))
                m = _et(na, s).fit(Xf[tr], Y[tr] - C[tr]); ef.append(np.hypot(*(C[k] + m.predict(Xf[k:k + 1])[0] - Y[k])))
            filas.append(dict(n_arboles=na, semilla=s, hibrido_mediana=np.median(eh), et_con_fisico_mediana=np.median(ef)))
        print(f'  Extra-Trees con {na} árboles', flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / 'et_arboles.csv', index=False)

    etapas = 600
    err = np.zeros((n, etapas)); perdida = np.zeros((n, 2, etapas))
    for k, tr in _pliegues(n):
        pred = np.zeros((etapas, 2))
        for c in range(2):
            g = GradientBoostingRegressor(n_estimators=etapas, max_depth=2, learning_rate=0.05, subsample=0.8,
                                          random_state=SEMILLA).fit(X[tr], Y[tr, c] - C[tr, c])
            perdida[k, c] = g.train_score_
            pred[:, c] = [p[0] for p in g.staged_predict(X[k:k + 1])]
        err[k] = np.hypot(*(C[k] + pred - Y[k]).T)
    np.savez(SALIDA / 'gb_etapas.npz', error_validacion=err, perdida_entrenamiento=perdida)
    print('  gradient boosting por etapas', flush=True)

    filas, curvas = [], {}
    for it in (250, 500, 1000, 3000, 10000):
        for modo, (A, B) in {'directo': (X, C), 'hibrido': (Xf, PF)}.items():
            e = []
            for k, tr in _pliegues(n):
                sc = StandardScaler().fit(A[tr])
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    m = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-2, max_iter=it, random_state=SEMILLA)
                    m.fit(sc.transform(A[tr]), Y[tr] - B[tr])
                e.append(np.hypot(*(B[k] + m.predict(sc.transform(A[k:k + 1]))[0] - Y[k])))
                if it == 10000:
                    curvas.setdefault(modo, []).append(np.array(m.loss_curve_))
            filas.append(dict(max_iter=it, modo=modo, mediana=np.median(e), media=np.mean(e), maximo=np.max(e)))
        print(f'  perceptrón con {it} iteraciones', flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / 'mlp_iteraciones.csv', index=False)
    np.savez(SALIDA / 'mlp_curvas.npz', **{f'{m}_{k}': c for m, cs in curvas.items() for k, c in enumerate(cs)})


def paso_aprendizaje(repeticiones=5):
    """LOEO entrenando con subconjuntos aleatorios de 6 a 30 de los 35 disparos de cada iteración."""
    D = _matrices()
    Xf, C, PF, Y = D['Xf'], D['C'], D['PF'], D['Y']
    n = len(Y)
    filas = []
    for m_ in (6, 12, 18, 24, 30, 35):
        for r in range(1 if m_ == n - 1 else repeticiones):
            rng = np.random.default_rng(1000 * m_ + r)
            for k, otros in _pliegues(n):
                tr = otros if m_ == n - 1 else rng.choice(otros, m_, replace=False)
                h = _et().fit(Xf[tr], Y[tr] - PF[tr])
                f = _et().fit(Xf[tr], Y[tr] - C[tr])
                filas.append(dict(n_train=m_, rep=r, id=D['ids'][k], campana=D['camp'][k],
                                  hibrido=np.hypot(*(PF[k] + h.predict(Xf[k:k + 1])[0] - Y[k])),
                                  et_con_fisico=np.hypot(*(C[k] + f.predict(Xf[k:k + 1])[0] - Y[k])),
                                  fisico=np.hypot(*(PF[k] - Y[k]))))
        print(f'  {m_} disparos de entrenamiento', flush=True)
    pd.DataFrame(filas).to_csv(SALIDA / 'curva_aprendizaje.csv', index=False)


def paso_figuras():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    azul, naranja, gris = '#257de0', '#f47230', '#9a9a9a'
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e6e6', 'legend.frameon': False, 'savefig.dpi': 200,
                         'axes.titlelocation': 'left', 'axes.titlesize': 11})
    coma = FuncFormatter(lambda v, p: f'{v:g}'.replace('.', ','))
    FIGURAS.mkdir(parents=True, exist_ok=True)

    R = pd.read_csv(SALIDA / 'redes_por_epoca.csv')
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, red, letra in zip(ax, ['CNN 1D', 'TCN'], 'ab'):
        g = R[R.red == red]
        for col, c, lab in [('huber_train', azul, 'Entrenamiento (pares reales y sintéticos)'),
                            ('huber_val', naranja, 'Validación (pares reales de los disparos de prueba)')]:
            t = g.pivot(index='epoca', columns='pliegue', values=col)
            a.plot(t.index, t.median(axis=1), color=c, label=lab)
            a.fill_between(t.index, t.quantile(.25, axis=1), t.quantile(.75, axis=1), color=c, alpha=.15, lw=0)
        a.axvline(40, color=gris, ls='--', lw=1.2)
        a.set_title(f'({letra}) {red}'); a.set_xlabel('Época'); a.yaxis.set_major_formatter(coma)
    ax[0].set_ylabel('Pérdida de Huber (ms)'); ax[0].legend(loc='upper right', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURAS / 'figura08_redes.png', bbox_inches='tight'); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    z = np.load(SALIDA / 'mlp_curvas.npz')
    for modo, c, lab in [('directo', azul, 'MLP directo'), ('hibrido', naranja, 'Híbrido MLP')]:
        cs = [z[k] for k in z.files if k.startswith(modo)]
        M = np.full((len(cs), max(map(len, cs))), np.nan)
        for k, x in enumerate(cs):
            M[k, :len(x)] = x
        ok = np.sum(~np.isnan(M), 0) >= len(cs) // 2
        it = np.arange(1, M.shape[1] + 1)
        ax[0].plot(it[ok], np.nanmedian(M, 0)[ok], color=c, label=lab)
        ax[0].fill_between(it[ok], np.nanpercentile(M, 10, 0)[ok], np.nanpercentile(M, 90, 0)[ok], color=c, alpha=.15, lw=0)
    ax[0].axvline(3000, color=gris, ls='--', lw=1.2)
    ax[0].set_yscale('log'); ax[0].set_xlabel('Iteración'); ax[0].set_ylabel('Pérdida de entrenamiento (log)')
    ax[0].set_title('(a) Perceptrón multicapa'); ax[0].legend(loc='upper right', fontsize=9)
    gb = np.load(SALIDA / 'gb_etapas.npz')
    n = np.arange(1, gb['error_validacion'].shape[1] + 1)
    ax[1].plot(n, np.median(gb['error_validacion'], 0), color=azul, label='Mediana del error de validación')
    ax[1].plot(n, np.sqrt(4 * np.median(gb['perdida_entrenamiento'].mean(1), 0)), color=naranja,
               label='Error de entrenamiento (RMS)')
    ax[1].axvline(200, color=gris, ls='--', lw=1.2)
    ax[1].set_ylim(0, 100); ax[1].set_xlabel('Número de árboles'); ax[1].set_ylabel('Error (m)')
    ax[1].set_title('(b) Gradient boosting directo'); ax[1].legend(loc='center right', fontsize=9)
    et = pd.read_csv(SALIDA / 'et_arboles.csv')
    for col, c, lab in [('hibrido_mediana', naranja, 'Híbrido ET'), ('et_con_fisico_mediana', azul, 'ET con físico')]:
        g = et.groupby('n_arboles')[col]
        ax[2].plot(g.mean().index, g.mean(), color=c, marker='o', ms=5, label=lab)
        ax[2].fill_between(g.mean().index, g.min(), g.max(), color=c, alpha=.15, lw=0)
    ax[2].axvline(300, color=gris, ls='--', lw=1.2); ax[2].set_xscale('log')
    ax[2].set_xticks([10, 30, 100, 300, 1000]); ax[2].set_xticklabels(['10', '30', '100', '300', '1000'])
    ax[2].set_xlabel('Número de árboles'); ax[2].set_ylabel('Mediana del error (m)')
    ax[2].set_title('(c) Extra-Trees'); ax[2].legend(loc='upper right', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURAS / 'figura09_sensibilidad.png', bbox_inches='tight'); plt.close(fig)

    hist = RUTA_RESULTADOS / 'diffwave' / 'dw_80_20_cpu_prueba_perdida.npy'
    if hist.exists():
        h = np.load(hist)
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(np.arange(1, len(h) + 1), h, color=azul, alpha=.25, lw=.8, label='Pérdida por paso')
        ax.plot(np.arange(1, len(h) + 1), pd.Series(h).rolling(100).mean(), color=azul, label='Media móvil (100 pasos)')
        ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(coma)
        ax.set_xlabel('Paso de entrenamiento'); ax.set_ylabel('Pérdida L1 sobre el ruido'); ax.legend(fontsize=9)
        fig.tight_layout(); fig.savefig(FIGURAS / 'figura10_diffwave.png', bbox_inches='tight'); plt.close(fig)

    A = pd.read_csv(SALIDA / 'curva_aprendizaje.csv')
    s = A.groupby(['n_train', 'rep']).agg(h=('hibrido', 'median'), f=('et_con_fisico', 'median'),
                                           fis=('fisico', 'median')).groupby('n_train').agg(['mean', 'min', 'max'])
    x = s.index.values
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for col, c, lab in [('f', azul, 'ET con físico'), ('h', naranja, 'Híbrido ET')]:
        ax.plot(x, s[(col, 'mean')], color=c, marker='o', ms=6, label=lab)
        ax.fill_between(x, s[(col, 'min')], s[(col, 'max')], color=c, alpha=.15, lw=0)
    ax.axhline(s[('fis', 'mean')].iloc[0], color=gris, ls='--', lw=1.5, label='Físico robusto (sin entrenamiento)')
    ax.axhline(10, color='#bbbbbb', ls=':', lw=1.2)
    ax.set_yscale('log'); ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(['5', '10', '20', '50', '100'])
    ax.set_xticks(x); ax.set_xlabel('Disparos de entrenamiento'); ax.set_ylabel('Mediana del error (m, escala log.)')
    ax.legend(loc='upper right', fontsize=9)
    fig.tight_layout(); fig.savefig(FIGURAS / 'figura11_aprendizaje.png', bbox_inches='tight'); plt.close(fig)
    print(f'  figuras en {FIGURAS}')


PASOS = {'redes': paso_redes, 'sensibilidad': paso_sensibilidad, 'aprendizaje': paso_aprendizaje,
         'figuras': paso_figuras}

if __name__ == '__main__':
    SALIDA.mkdir(parents=True, exist_ok=True)
    pedidos = sys.argv[1:] or list(PASOS)
    for p in pedidos:
        if p not in PASOS:
            sys.exit(f'Paso desconocido: {p}. Opciones: {", ".join(PASOS)}')
    for p in pedidos:
        print(f'=== {p} ===', flush=True)
        t0 = time.time()
        PASOS[p]()
        print(f'({time.time() - t0:.0f} s)')

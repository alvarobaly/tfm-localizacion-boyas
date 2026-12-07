"""Figuras por evento: boyas, impacto real y puntos estimados por los modelos principales (TFM)."""
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from ...config import ESCENARIO, N_MIN_CAMPANA, RUTA_RESULTADOS                    # noqa: E402

CAMPANAS = {'junio24': 'Junio 2024', 'historico': 'Histórico', 'febrero26': 'Febrero 2026', 'mayo': 'Mayo', 'julio': 'Julio'}
MODELOS = [('Físico robusto', '#2a78d6', 'o'),
           ('S4 · bayesiano', '#eb6834', 's'),
           ('Híbrido conmutado', '#1baf7a', '^'),
           ('Bayesiano + retardos aprendidos', '#eda100', 'D')]
TINTA, TINTA_2, BOYA = '#0b0b0b', '#52514e', '#8a8986'
CARPETA = RUTA_RESULTADOS / 'figuras'


def predicciones(eventos, ids, recalcular=False):
    """Predicción (N, E) de cada modelo para cada evento, con «todos − 1» dentro de su campaña."""
    ruta = CARPETA / 'predicciones_loeo.csv'
    if ruta.exists() and not recalcular:
        return pd.read_csv(ruta)
    from ...evaluation import aumento_protocolos as ap, evaluacion as evl
    from ...models.localization import combinacion as cb
    from ...models.localization.localizacion import LocalizadorFisico
    bancos, P = ap.cargar_bancos() if ap.ruta_bancos().exists() else ({}, None)
    opt = ap.modelos('sin', bancos, P)
    fabricas = {'Físico robusto': lambda: LocalizadorFisico('env_gcc', True),
                'S4 · bayesiano': cb.LocalizadorBayesiano,
                'Híbrido conmutado': opt['Híbrido conmutado'],
                'Bayesiano + retardos aprendidos': opt['Bayesiano + retardos aprendidos']}
    filas = []
    for camp in CAMPANAS:
        sub = [i for i in ids if eventos[i]['campana'] == camp]
        if not sub:
            continue
        entreno = sub if len(sub) >= N_MIN_CAMPANA else list(ids)
        for nombre, f in fabricas.items():
            for e in sub:
                m = f()
                m.ajustar([eventos[i] for i in entreno if i != e])
                p = m.predecir(evl.preparar_evento(eventos[e], eventos[e]['registrada'], ocultar_etiqueta=True))
                rehusa = p is None or not np.all(np.isfinite(p))
                if rehusa:
                    p = np.nanmean(eventos[e]['pos_boyas_ne'][eventos[e]['registrada']], 0)
                filas.append(dict(id=e, campana=camp, modelo=nombre, pred_n=p[0], pred_e=p[1], rehusa=rehusa,
                                  error_m=float(np.hypot(*(np.asarray(p) - eventos[e]['impacto_ne'])))))
            print(f'  {camp} · {nombre}')
    D = pd.DataFrame(filas)
    CARPETA.mkdir(parents=True, exist_ok=True)
    D.to_csv(ruta, index=False)
    return D


def dibujar(ax, ev_completo, ev, preds, compacto=False):
    """Dibuja las boyas, el impacto real y las estimaciones de un evento."""
    reg_all = np.asarray(ev_completo['registrada'], bool)
    reg = np.asarray(ev['registrada'], bool)
    P = np.asarray(ev_completo['pos_boyas_ne'], float)
    c = np.nanmean(P[reg], 0)
    real = np.asarray(ev['impacto_ne']) - c
    for b in np.flatnonzero(reg_all):
        x, y = P[b, 1] - c[1], P[b, 0] - c[0]
        if reg[b]:
            ax.scatter(x, y, s=70 if not compacto else 30, color=BOYA, edgecolor='white', linewidth=1, zorder=3)
        else:
            ax.scatter(x, y, s=70 if not compacto else 30, facecolor='white', edgecolor=BOYA, linewidth=1.5,
                       zorder=3, hatch='xxx')
        ax.annotate(f'B{b + 1}' + ('' if reg[b] else ' (desinc.)'), (x, y), xytext=(4, 4),
                    textcoords='offset points', fontsize=7 if compacto else 9, color=TINTA_2)
    puntos = [real]
    for nombre, color, marca in MODELOS:
        r = preds[preds.modelo == nombre]
        if not len(r):
            continue
        r = r.iloc[0]
        p = np.array([r.pred_n, r.pred_e]) - c
        puntos.append(p)
        ax.plot([real[1], p[1]], [real[0], p[0]], color=color, lw=1, alpha=0.6, zorder=2)
        if marca == 'o':
            ax.scatter(p[1], p[0], s=150 if not compacto else 60, marker='o', facecolor='none', edgecolor=color,
                       linewidth=2, zorder=4, label=f'{nombre}: {r.error_m:.1f} m')
        else:
            ax.scatter(p[1], p[0], s=60 if not compacto else 28, marker=marca, color=color, edgecolor='white',
                       linewidth=1, zorder=4, label=f'{nombre}: {r.error_m:.1f} m')
    ax.scatter(real[1], real[0], s=180 if not compacto else 80, marker='*', color=TINTA, edgecolor='white',
               linewidth=0.8, zorder=5, label='Impacto real')
    xy = np.vstack([np.c_[P[reg_all, 1] - c[1], P[reg_all, 0] - c[0]]] + [np.array([[p[1], p[0]]]) for p in puntos])
    lo, hi = xy.min(0), xy.max(0)
    centro, lado = (lo + hi) / 2, max((hi - lo).max() * 1.15, 60)
    ax.set_xlim(centro[0] - lado / 2, centro[0] + lado / 2)
    ax.set_ylim(centro[1] - lado / 2, centro[1] + lado / 2)
    ax.set_aspect('equal')
    ax.grid(True, color='#e6e5e1', lw=0.6)
    for s in ax.spines.values():
        s.set_color('#d0cfca')
    ax.tick_params(colors=TINTA_2, labelsize=7 if compacto else 8)


def figura_evento(ev_completo, ev, preds, ruta):
    fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=130)
    dibujar(ax, ev_completo, ev, preds)
    d = float(np.hypot(*(np.asarray(ev['impacto_ne']) - np.nanmean(ev['pos_boyas_ne'][ev['registrada']], 0))))
    ax.set_title(f"{ev['id']} · {CAMPANAS[ev['campana']]} · impacto a {d:.0f} m del centro de la red",
                 fontsize=11, color=TINTA, loc='left')
    ax.set_xlabel('Este (m, respecto al centro de la red)', color=TINTA_2, fontsize=9)
    ax.set_ylabel('Norte (m)', color=TINTA_2, fontsize=9)
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False, labelcolor=TINTA)
    fig.savefig(ruta, facecolor='#fcfcfb', bbox_inches='tight')
    plt.close(fig)


def mosaico(evs_completos, evs, D, camp, ruta, columnas=4):
    ids = [i for i in evs if evs[i]['campana'] == camp]
    filas = math.ceil(len(ids) / columnas)
    alto = 3.6 * filas + 1.2
    fig, axs = plt.subplots(filas, columnas, figsize=(3.6 * columnas, alto), dpi=110, squeeze=False)
    for ax, e in zip(axs.flat, ids):
        dibujar(ax, evs_completos[e], evs[e], D[D.id == e], compacto=True)
        err = D[(D.id == e) & (D.modelo == 'Físico robusto')].error_m
        ax.set_title(f'{e}  ·  error del físico {err.iloc[0]:.0f} m' if len(err) else e, fontsize=9, color=TINTA,
                     loc='left')
    for ax in list(axs.flat)[len(ids):]:
        ax.axis('off')
    h = [plt.Line2D([], [], marker='*', ls='', color=TINTA, ms=12, label='Impacto real'),
         plt.Line2D([], [], marker='o', ls='', color=BOYA, ms=7, label='Boya sincronizada' if ESCENARIO == 'admisibles' else 'Boya registrada'),
         ] + ([plt.Line2D([], [], marker='o', ls='', mfc='white', mec=BOYA, ms=7, label='Boya desincronizada (no se usa)')]
              if ESCENARIO == 'admisibles' else [])
    h += [plt.Line2D([], [], marker=m, ls='-', color=c, ms=7, mfc='none' if m == 'o' else c, mew=2 if m == 'o' else 1,
                     label=n) for n, c, m in MODELOS]
    fig.suptitle(f'{CAMPANAS[camp]}: boyas, impacto real y estimaciones (validación todos − 1, m respecto al centro '
                 f'de la red)', fontsize=12, color=TINTA, x=0.01, ha='left', y=1 - 0.15 / alto)
    fig.legend(handles=h, loc='upper left', ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.01, 1 - 0.45 / alto))
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.04, top=1 - 1.15 / alto, hspace=0.35, wspace=0.25)
    fig.savefig(ruta, facecolor='#fcfcfb')
    plt.close(fig)


def main(recalcular=False):
    from ...evaluation import evaluacion as evl
    eventos, ids, adm, des, ds = evl.cargar_eventos(ESCENARIO)
    D = predicciones(eventos, ids, recalcular)
    completos = {i: ds.evento(i) for i in ids}
    (CARPETA / 'eventos').mkdir(parents=True, exist_ok=True)
    for e in [i for i in ids if i in set(D.id)]:
        figura_evento(completos[e], eventos[e], D[D.id == e], CARPETA / 'eventos' / f'{e}.png')
    for camp in CAMPANAS:
        if not any(eventos[i]['campana'] == camp for i in D.id.unique()):
            continue
        mosaico(completos, eventos, D, camp, CARPETA / f'mosaico_{camp}.png')
    print(f'{len(set(D.id))} figuras en {CARPETA / "eventos"} y 3 mosaicos en {CARPETA}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--recalcular', action='store_true')
    main(p.parse_args().recalcular)

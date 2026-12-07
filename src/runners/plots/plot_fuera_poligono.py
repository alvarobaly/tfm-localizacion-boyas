"""Disparos cuyo impacto real cae fuera del polígono (envolvente convexa) de las boyas que lo registraron."""
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from scipy.spatial import ConvexHull  # noqa: E402

from ...config import RUTA_RESULTADOS          # noqa: E402
from ...preprocessing.datos import Dataset     # noqa: E402

CAMPANAS = {'historico': 'Histórico', 'mayo': 'Mayo', 'julio': 'Julio'}
TINTA, TINTA_2, BOYA, POLI, ROJO = '#0b0b0b', '#52514e', '#8a8986', '#2a78d6', '#d0342c'
CARPETA = RUTA_RESULTADOS / 'figuras' / 'poligono'


def dentro_poligono(P, p):
    """(dentro, distancia firmada al borde en m: positiva fuera)."""
    eq = ConvexHull(P).equations
    d = float((eq[:, :2] @ p + eq[:, 2]).max())
    return d <= 0, d


def tabla(ds):
    filas = []
    for e in ds.ids:
        ev = ds.evento(e)
        P = ev['pos_boyas_ne'][ev['registrada']]
        dentro, d = dentro_poligono(P, ev['impacto_ne'])
        filas.append(dict(id=e, campana=ev['campana'], n_boyas=len(P), dentro_poligono=dentro,
                          dist_borde_m=round(d, 1), dist_centro_m=round(float(ev['dist_centro_m']), 1)))
    return pd.DataFrame(filas)


def dibujar(ax, ev, d_borde, compacto=False):
    reg = np.asarray(ev['registrada'], bool)
    P = np.asarray(ev['pos_boyas_ne'], float)
    c = P[reg].mean(0)
    Q = P[reg] - c
    real = np.asarray(ev['impacto_ne']) - c
    h = ConvexHull(Q)
    v = np.r_[h.vertices, h.vertices[:1]]
    ax.fill(Q[v, 1], Q[v, 0], color=POLI, alpha=0.10, zorder=1)
    ax.plot(Q[v, 1], Q[v, 0], color=POLI, lw=1.5, zorder=2, label='Polígono de boyas')
    for b in np.flatnonzero(reg):
        x, y = P[b, 1] - c[1], P[b, 0] - c[0]
        ax.scatter(x, y, s=30 if compacto else 70, color=BOYA, edgecolor='white', lw=1, zorder=3)
        ax.annotate(f'B{b + 1}', (x, y), xytext=(4, 4), textcoords='offset points',
                    fontsize=7 if compacto else 9, color=TINTA_2)
    best = None
    for s in h.simplices:
        a, b_ = Q[s[0]], Q[s[1]]
        t = np.clip(np.dot(real - a, b_ - a) / np.dot(b_ - a, b_ - a), 0, 1)
        q = a + t * (b_ - a)
        if best is None or np.hypot(*(real - q)) < np.hypot(*(real - best)):
            best = q
    ax.plot([best[1], real[1]], [best[0], real[0]], color=ROJO, lw=1, ls='--', zorder=2,
            label=f'Distancia al polígono: {d_borde:.0f} m')
    ax.scatter(real[1], real[0], s=80 if compacto else 180, marker='*', color=ROJO, edgecolor='white',
               lw=0.8, zorder=5, label='Impacto real')
    xy = np.vstack([Q[:, ::-1], real[::-1][None]])
    lo, hi = xy.min(0), xy.max(0)
    centro, lado = (lo + hi) / 2, max((hi - lo).max() * 1.15, 60)
    ax.set_xlim(centro[0] - lado / 2, centro[0] + lado / 2)
    ax.set_ylim(centro[1] - lado / 2, centro[1] + lado / 2)
    ax.set_aspect('equal')
    ax.grid(True, color='#e6e5e1', lw=0.6)
    for s in ax.spines.values():
        s.set_color('#d0cfca')
    ax.tick_params(colors=TINTA_2, labelsize=7 if compacto else 8)


def main():
    ds = Dataset()
    T = tabla(ds)
    (CARPETA / 'fuera').mkdir(parents=True, exist_ok=True)
    T.to_csv(CARPETA / 'poligono.csv', index=False)
    F = T[~T.dentro_poligono].reset_index(drop=True)
    for _, r in F.iterrows():
        ev = ds.evento(r.id)
        fig, ax = plt.subplots(figsize=(7.2, 6.4), dpi=130)
        dibujar(ax, ev, r.dist_borde_m)
        ax.set_title(f'{r.id} · {CAMPANAS[r.campana]} · impacto {r.dist_borde_m:.0f} m fuera del polígono '
                     f'({r.n_boyas} boyas)', fontsize=11, color=TINTA, loc='left')
        ax.set_xlabel('Este (m, respecto al centro de la red)', color=TINTA_2, fontsize=9)
        ax.set_ylabel('Norte (m)', color=TINTA_2, fontsize=9)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
        fig.savefig(CARPETA / 'fuera' / f'{r.id}.png', facecolor='#fcfcfb', bbox_inches='tight')
        plt.close(fig)
    col = 5
    filas = math.ceil(len(F) / col)
    alto = 3.4 * filas + 1.0
    fig, axs = plt.subplots(filas, col, figsize=(3.4 * col, alto), dpi=110, squeeze=False)
    for ax, (_, r) in zip(axs.flat, F.iterrows()):
        dibujar(ax, ds.evento(r.id), r.dist_borde_m, compacto=True)
        ax.set_title(f'{r.id} · {r.dist_borde_m:.0f} m fuera', fontsize=9, color=TINTA, loc='left')
    for ax in list(axs.flat)[len(F):]:
        ax.axis('off')
    h = [plt.Line2D([], [], marker='*', ls='', color=ROJO, ms=12, label='Impacto real'),
         plt.Line2D([], [], marker='o', ls='', color=BOYA, ms=7, label='Boya que registró el disparo'),
         plt.Line2D([], [], color=POLI, lw=1.5, label='Polígono (envolvente convexa) de las boyas'),
         plt.Line2D([], [], color=ROJO, lw=1, ls='--', label='Distancia al polígono')]
    fig.suptitle(f'Disparos con el impacto fuera del polígono de boyas: {len(F)} de {len(T)} '
                 f'(m respecto al centro de la red)', fontsize=12, color=TINTA, x=0.01, ha='left', y=1 - 0.12 / alto)
    fig.legend(handles=h, loc='upper left', ncol=4, fontsize=9, frameon=False, bbox_to_anchor=(0.01, 1 - 0.4 / alto))
    fig.subplots_adjust(left=0.04, right=0.99, bottom=0.03, top=1 - 1.0 / alto, hspace=0.35, wspace=0.25)
    fig.savefig(CARPETA / 'mosaico_fuera.png', facecolor='#fcfcfb')
    plt.close(fig)
    print(f'{len(F)} de {len(T)} fuera; figuras en {CARPETA}')


if __name__ == '__main__':
    main()

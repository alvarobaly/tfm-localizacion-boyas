"""Informe final de resultados con el conjunto DATA/datos_finales (HTML autónomo, se ve sin conexión)."""
import argparse
import base64
import glob
import html
import os
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import RAIZ

NOMBRES = {'centro_red': 'Centro de la red', 'media_entrenamiento': 'Media de entrenamiento', 'fisico_env_gcc': 'Físico',
           'fisico_env_gcc_robusto': 'Físico robusto', 'fisico': 'Físico robusto', 'et_directo': 'ET directo',
           'gb_directo': 'GB directo', 'mlp_directo': 'MLP directo', 'et_con_fisico': 'ET con físico',
           'hibrido_et': 'Híbrido ET', 'hibrido_mlp': 'Híbrido MLP',
           'et_con_fisico__aum_perdida': 'ET con físico + pérdida de boya', 'hibrido_et__aum_perdida': 'Híbrido ET + pérdida de boya',
           'et_con_fisico__aum_geometria': 'ET con físico + geometría', 'hibrido_et__aum_geometria': 'Híbrido ET + geometría',
           'hibrido_et__aum_sim100': 'Híbrido ET + simulación', 'hibrido_et__aum_sim100_geometria10': 'Híbrido ET + simulación + geometría',
           'hibrido_et__aum_gauss_local30_geometria10': 'Híbrido ET + simulación local + geometría',
           'et_con_fisico__aum_audio30_geometria': 'ET con físico + audio real', 'hibrido_et__aum_audio30_geometria': 'Híbrido ET + audio real',
           'fisico_retardos_aprendidos': 'Físico + retardos aprendidos', 'S1': 'S1 · promedio físico/híbrido',
           'S2': 'S2 · regla adaptativa', 'S3': 'S3 · retardos por fuente', 'S4': 'S4 · bayesiano',
           'S5': 'S5 · bayesiano + retardos por fuente', 'S6': 'S6 · S5 + híbrido'}
CAMP = {'junio24': 'Junio 2024', 'historico': 'Histórico', 'febrero26': 'Febrero 2026', 'mayo': 'Mayo', 'julio': 'Julio',
        'todas': 'Todas'}
PROT = {'loeo': 'Todos − 1', '80_20': '80/20', '80_20_lt10': '80/20 &lt; 10 m'}
AUM = {'—': '—', 'sin': 'sin aumento', 'geometria': 'geometría', 'fisica': 'simulación física', 'audio': 'audio real'}


def f(x, d=1):
    return '—' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{d}f}'.replace('.', ',')


def celda(m, s, med, mejor=False):
    c = ' class="best"' if mejor else ''
    return f'<td{c}>{f(m)} ± {f(s)}<br><span class="small">med. {f(med)}</span></td>'


def img(ruta, alt):
    if not os.path.exists(ruta):
        return ''
    b = base64.b64encode(open(ruta, 'rb').read()).decode()
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b}">'


def barras(T, col='mediana_m', etiqueta='metodo', titulo=''):
    """Barras horizontales (una serie): mediana del error por método."""
    T = T.sort_values(col)
    vmax = float(T[col].max()) or 1
    filas = []
    for _, r in T.iterrows():
        w = 100 * r[col] / vmax
        tip = f"{r[etiqueta]}: mediana {f(r[col])} m · media {f(r.get('media_m', np.nan))} m"
        filas.append(f'<div class="bar-row" title="{html.escape(tip)}"><span class="bar-lab">{html.escape(r[etiqueta])}</span>'
                     f'<span class="bar-track"><span class="bar" style="width:{w:.1f}%"></span></span>'
                     f'<span class="bar-val">{f(r[col])} m</span></div>')
    return f'<figure class="chart"><figcaption>{titulo}</figcaption>' + ''.join(filas) + '</figure>'


def tabla_metricas(T, cols=('n', 'mediana_m', 'media_m', 'dt_m', 'p90_m', 'max_m', '<10m_%', '<20m_%'), destacar='mediana_m'):
    cab = {'n': 'n', 'mediana_m': 'Mediana (m)', 'media_m': 'Media (m)', 'dt_m': 'DT (m)', 'p90_m': 'P90 (m)', 'max_m': 'Máx. (m)',
           '<10m_%': '&lt; 10 m (%)', '<20m_%': '&lt; 20 m (%)', 'campana': 'Campaña'}
    cols = [c for c in cols if c in T]
    mejor = T[destacar].idxmin() if destacar in T else None
    h = ['<div class="table-wrap"><table><thead><tr><th>Método</th>' + ''.join(f'<th>{cab.get(c, c)}</th>' for c in cols) + '</tr></thead><tbody>']
    for i, r in T.iterrows():
        cls = ' class="best"' if i == mejor else ''
        h.append(f'<tr{cls}><td>{html.escape(NOMBRES.get(r.metodo, r.metodo))}</td>' +
                 ''.join(f'<td>{CAMP.get(r[c], r[c]) if c == "campana" else (int(r[c]) if c == "n" else f(r[c]))}</td>' for c in cols) + '</tr>')
    h.append('</tbody></table></div>')
    return '\n'.join(h)


def leer(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def construir(R, D, anterior, salida):
    R, D = Path(R), Path(D)
    X = R / 'experimentos'
    disp = pd.read_csv(D / 'disparos.csv')
    umb = pd.read_csv(D / 'umbrales_por_fecha.csv', dtype={'fecha': str})
    lb = leer(X / 'lineas_base_metricas.csv')
    sf = leer(X / 'sistema_final_metricas.csv')
    sfc = leer(X / 'sistema_final_por_campana.csv')
    sfct = leer(X / 'sistema_final_contrastes.csv')
    boot = leer(X / 'sistema_final_bootstrap.csv')
    a5 = [leer(X / n) for n in ('aumento_05a_metricas.csv', 'simulacion_05b_metricas.csv', 'senales_05c_metricas.csv')]
    ra = leer(X / 'retardo_aprendido_06_por_campana.csv')
    rep = leer(X / 'reparto_80_20' / 'metricas.csv')
    pro = leer(R / 'protocolos' / 'resumen.csv')
    ret = pd.read_csv(R / 'retardos' / 'resumen_tecnicas.csv', header=[0, 1], index_col=0) if (R / 'retardos' / 'resumen_tecnicas.csv').exists() else None
    fa = [pd.read_csv(p) for p in glob.glob(str(R / 'aumento_protocolos' / 'resumen_*.csv'))]
    aum = pd.concat(fa, ignore_index=True) if fa else None
    regA, regB = leer(R / 'registro' / 'tabla_A.csv'), leer(R / 'registro' / 'tabla_B.csv')
    V = disp[disp.valido]
    fis = sf.set_index('metodo').loc['fisico'] if sf is not None else None
    mejor_sf = sf.loc[sf.mediana_m.idxmin()] if sf is not None else None

    H = []
    H.append(f'''<header><h1>Informe final de resultados</h1>
<p class="sub">Localización del punto de impacto con boyas acústicas · conjunto <code>DATA/datos_finales</code> ({len(V)} disparos válidos) ·
generado el {pd.Timestamp.today():%d/%m/%Y}</p></header>''')
    tarjetas = [(f'{len(V)}', f'disparos válidos<br>de {len(disp)} utilizables y 78 documentados'),
                (f'{f(fis.mediana_m)} m', 'físico robusto (sin entrenar)<br>mediana, todos − 1'),
                (f'{f(mejor_sf.mediana_m)} m', f'{html.escape(NOMBRES.get(mejor_sf.metodo, mejor_sf.metodo))}<br>mejor mediana del sistema final'),
                (f'{f(fis.p90_m)} m', 'físico robusto · P90<br>(90 % de los disparos por debajo)')]
    H.append('<section class="cards">' + ''.join(f'<div class="card"><b>{a}</b><span>{b}</span></div>' for a, b in tarjetas) + '</section>')

    H.append('<h2>Resumen</h2><ul>')
    H.append(f'<li><b>Datos:</b> {len(V)} disparos con etiqueta documentada, todas sus boyas sincronizadas (comprobado boya a boya) e impacto dentro del polígono de boyas (+50-60 m). Julio aporta {int((V.campana == "julio").sum())}, Mayo {int((V.campana == "mayo").sum())}, junio de 2024 {int((V.campana == "junio24").sum())} y el Histórico {int((V.campana == "historico").sum())}.</li>')
    H.append(f'<li><b>El localizador físico</b> (envolvente de Hilbert + GCC-PHAT + multilateración robusta, sin entrenar) da {f(fis.mediana_m)} m de mediana y {f(fis.media_m)} ± {f(fis.dt_m)} m de media; el {f(fis["<10m_%"], 0)} % de los disparos queda a menos de 10 m.</li>')
    if sfct is not None:
        n_ = sfct.n.iloc[0]
        mejora = sfct[sfct.significativa & (sfct.mediana_dif_m < 0) & (sfct.a_mejor_en.str.split('/').str[0].astype(int) > n_ / 2)]
        peor = sfct[sfct.significativa & ~sfct.index.isin(mejora.index)]
        H.append(f'<li><b>Sistema final:</b> el mejor es {html.escape(NOMBRES.get(mejor_sf.metodo, mejor_sf.metodo))} con {f(mejor_sf.mediana_m)} m de mediana. '
                 f'Mejora significativa frente al físico (Wilcoxon + Holm): {", ".join(NOMBRES.get(c.split(" vs ")[0], c) for c in mejora.contraste) or "ninguna"}'
                 + (f'; significativamente peores: {", ".join(NOMBRES.get(c.split(" vs ")[0], c) for c in peor.contraste)}' if len(peor) else '') + '.</li>')
    if pro is not None:
        lo = pro[(pro.protocolo == 'loeo') & (pro.n > 0)]
        partes = []
        for c in ('julio', 'mayo', 'todas'):
            g = lo[lo.campana == c]
            if len(g):
                b = g.loc[g.mediana.idxmin()]
                fz = g[g.modelo == 'Físico robusto'].iloc[0]
                partes.append(f'{CAMP[c]}: {html.escape(b.modelo)} {f(b['media'])} ± {f(b['dt'])} m (mediana {f(b['mediana'])}), frente a {f(fz['media'])} ± {f(fz['dt'])} m ({f(fz['mediana'])}) del físico robusto')
        H.append('<li><b>Mejor modelo por campaña</b> (todos − 1): ' + '; '.join(partes) + '.</li>')
    H.append('<li><b>El ML directo</b> (ET, GB, MLP sin física) sigue siendo el peor: con tan pocos disparos no aprende la geometría. Lo que funciona es la física con correcciones aprendidas.</li>')
    H.append('<li><b>Respecto a los resultados anteriores</b>, la mejora viene de los datos: hora de cada grabación corregida en origen (segundo GPS, boya 5 sin PPS), boya física por fila y selección de disparos válidos. La media deja de estar dominada por unos pocos disparos con errores de cientos de metros.</li></ul>')

    H.append('<h2>1. Datos</h2>')
    H.append('<p>De las grabaciones brutas (<code>raw_data</code>, 552 grabaciones únicas) a los disparos válidos:</p>')
    emb = [('Disparos documentados (con posición del impacto o de la detonación)', 78),
           ('Con grabaciones de al menos 3 boyas con hora fiable y etiqueta coherente', len(disp)),
           ('Con al menos 3 boyas sincronizadas (umbral por fecha)', int((disp.n_boyas_validas >= 3).sum())),
           ('Dentro del polígono de boyas con margen (válidos)', len(V))]
    H.append('<div class="table-wrap"><table><thead><tr><th>Paso</th><th>Disparos</th></tr></thead><tbody>' +
             ''.join(f'<tr><td>{a}</td><td>{b}</td></tr>' for a, b in emb) + '</tbody></table></div>')
    H.append('<h3>Umbrales por fecha</h3><p>Sincronía: max(15 ms, 4σ robusta de los residuos de la fecha), redondeado a 5 ms, ≤ 40 ms. Margen del polígono: 0,3 × radio equivalente (√(área/π)), entre 50 y 100 m.</p>')
    u = umb.copy()
    u['fecha'] = pd.to_datetime(u.fecha.astype(str)).dt.strftime('%Y-%m-%d')
    cuenta = disp.groupby('fecha').agg(utilizables=('id', 'size'), validos=('valido', 'sum'))
    H.append('<div class="table-wrap"><table><thead><tr><th>Fecha</th><th>Área (ha)</th><th>Radio eq. (m)</th><th>σ (ms)</th><th>Umbral (ms)</th><th>Margen (m)</th><th>Utilizables</th><th>Válidos</th></tr></thead><tbody>' +
             ''.join(f'<tr><td>{r.fecha}</td><td>{f(r.area_m2 / 1e4)}</td><td>{f(r.radio_equivalente_m, 0)}</td><td>{f(r.sigma_ms)}</td><td>{f(r.umbral_residuo_ms, 0)}</td><td>{f(r.margen_poligono_m, 0)}</td>'
                     f'<td>{int(cuenta.utilizables.get(r.fecha, 0))}</td><td><b>{int(cuenta.validos.get(r.fecha, 0))}</b></td></tr>' for _, r in u.iterrows()) + '</tbody></table></div>')
    H.append('<div class="note"><b>Correcciones aplicadas en origen.</b> (1) Segundo GPS desfasado: +1 s si la hora queda antes de la última solución de navegación (iTOW); acierta en el 100 % de las grabaciones con hora de referencia. (2) Boya 5 sin PPS: su contador es libre (16 bits); en Julio se corrige calibrando su fase con las demás boyas, sin etiqueta (3-5 ms de error); en Mayo no se puede y se excluye. (3) Etiquetas validadas con los tiempos de llegada.</div>')
    if ret is not None:
        H.append('<h3>Error de los retardos entre boyas (ms, frente a la etiqueta)</h3>')
        t = ret.copy()
        t.columns = [f'{a} · {CAMP.get(b, b)}' for a, b in t.columns]
        cols = [c for c in t.columns if c.startswith('mediana')]
        H.append('<div class="table-wrap"><table><thead><tr><th>Técnica</th>' + ''.join(f'<th>{c.replace("mediana · ", "")}</th>' for c in cols) +
                 '</tr></thead><tbody>' + ''.join(f'<tr><td>{i}</td>' + ''.join(f'<td>{f(t.loc[i, c])}</td>' for c in cols) + '</tr>'
                                                  for i in t.index) + '</tbody></table></div><p class="small">Mediana del error absoluto por par de boyas. env_gcc (envolvente + GCC-PHAT) es la técnica de todos los localizadores.</p>')

    H.append('<h2>2. Líneas base y aprendizaje automático (todos − 1, 36 disparos)</h2>')
    if lb is not None:
        H.append(barras(lb.assign(metodo=lb.metodo.map(lambda m: NOMBRES.get(m, m))), titulo='Mediana del error de localización (m), menor es mejor'))
        H.append(tabla_metricas(lb))
    H.append('<h2>3. Aumento de datos (05a, 05b, 05c)</h2>')
    A = pd.concat([a for a in a5 if a is not None], ignore_index=True).drop_duplicates('metodo') if any(a is not None for a in a5) else None
    if A is not None:
        H.append(tabla_metricas(A))
    if ra is not None:
        H.append('<h2>4. Retardos aprendidos (06), por campaña</h2>' + tabla_metricas(ra, cols=('campana', 'n', 'mediana_m', 'media_m', 'dt_m', 'p90_m', 'max_m', '<10m_%')))
    H.append('<h2>5. Sistema final (S1-S6)</h2>')
    if sf is not None:
        H.append(barras(sf.assign(metodo=sf.metodo.map(lambda m: NOMBRES.get(m, m))), titulo='Mediana del error (m) del sistema final, todos − 1'))
        H.append(tabla_metricas(sf))
    if sfct is not None:
        H.append('<h3>Contrastes frente al físico robusto (Wilcoxon emparejado + Holm)</h3><div class="table-wrap"><table><thead><tr><th>Contraste</th><th>Dif. mediana (m)</th><th>Mejor en</th><th>p (Holm)</th><th>Resultado</th></tr></thead><tbody>' +
                 ''.join(f'<tr><td>{html.escape(NOMBRES.get(r.contraste.split(" vs ")[0], r.contraste))} vs físico</td><td>{f(r.mediana_dif_m)}</td><td>{r.a_mejor_en}</td><td>{f(r.p_holm, 3)}</td><td>{("mejor" if r.mediana_dif_m < 0 and int(r.a_mejor_en.split("/")[0]) > int(r.n) / 2 else "peor") + " (significativo)" if r.significativa else "sin diferencia significativa"}</td></tr>' for _, r in sfct.iterrows()) +
                 '</tbody></table></div>')
    if boot is not None:
        H.append('<p class="small">IC 95 % de la mediana (bootstrap): ' + '; '.join(f'{html.escape(NOMBRES.get(r.metodo, r.metodo))} {r.ic95_mediana.replace("np.float64(", "").replace(")", "")}'.replace('((', '(') + ')' for _, r in boot.iterrows()) + '.</p>')
    if sfc is not None:
        H.append('<h3>Por campaña</h3>')
        piv = sfc.pivot_table(index='metodo', columns='campana', values='mediana_m')
        cols = [c for c in ('junio24', 'historico', 'mayo', 'julio') if c in piv.columns]
        n = sfc.groupby('campana').n.first()
        H.append('<div class="table-wrap"><table><thead><tr><th>Método (mediana, m)</th>' + ''.join(f'<th>{CAMP[c]} ({int(n[c])})</th>' for c in cols) + '</tr></thead><tbody>' +
                 ''.join(f'<tr><td>{html.escape(NOMBRES.get(m, m))}</td>' + ''.join(f'<td>{f(piv.loc[m, c])}</td>' for c in cols) + '</tr>' for m in piv.index) + '</tbody></table></div>')

    if pro is not None:
        H.append('<h2>6. Experimentos por campaña: tres protocolos, todos los modelos, sin aumento</h2>')
        H.append('<p>(1) Todos − 1; (2) 80/20 repetido 50 veces; (3) 80/20 solo con los disparos que el físico sitúa a &lt; 10 m en (1). Celdas: media ± DT (mediana). Histórico y junio de 2024 tienen 2 disparos: solo entran en «Todas».</p>')
        camps = [c for c in ('mayo', 'julio', 'todas') if c in set(pro.campana)]
        ev = pro.groupby('campana').eventos_conjunto.max() if 'eventos_conjunto' in pro else None
        H.append('<div class="table-wrap"><table class="exp"><thead><tr><th rowspan="2">Modelo</th>' +
                 ''.join(f'<th colspan="3" class="grp">{CAMP[c]}' + (f' ({int(ev[c])})' if ev is not None and c in ev else '') + '</th>' for c in camps) +
                 '</tr><tr>' + ''.join(f'<th>{PROT[p]}</th>' for _ in camps for p in PROT) + '</tr></thead><tbody>')
        best = {(c, p): g.loc[g.mediana.idxmin(), 'modelo'] for (c, p), g in pro[pro.n > 0].groupby(['campana', 'protocolo'])}
        for m in pro.modelo.unique():
            fila = f'<tr><td>{html.escape(m)}</td>'
            for c in camps:
                for p in PROT:
                    r = pro[(pro.campana == c) & (pro.protocolo == p) & (pro.modelo == m) & (pro.n > 0)]
                    fila += '<td class="na">—</td>' if not len(r) else celda(r['media'].iloc[0], r['dt'].iloc[0], r['mediana'].iloc[0], best.get((c, p)) == m)
            H.append(fila + '</tr>')
        H.append('</tbody></table></div>')

    if aum is not None:
        H.append('<h2>7. Híbrido conmutado y aumento moderado con optimización anidada</h2>')
        H.append('<p>Aumento en proporción +50/100/200 % (simetría geométrica, simulación física con aleatorización del dominio, síntesis con audio real) y optimización anidada (KFold interno de 3) de hojas, variables, proporción y puerta del conmutado.</p>')
        camps = [c for c in ('mayo', 'julio', 'todas') if c in set(aum.campana)]
        prots = [p for p in ('loeo', '80_20') if p in set(aum.protocolo)]
        best = {(c, p): tuple(g.loc[g.mediana.idxmin(), ['modelo', 'metodo']]) for (c, p), g in aum.groupby(['campana', 'protocolo'])}
        H.append('<div class="table-wrap"><table class="exp"><thead><tr><th rowspan="2">Modelo</th><th rowspan="2">Aumento</th>' +
                 ''.join(f'<th colspan="{len(prots)}" class="grp">{CAMP[c]}</th>' for c in camps) + '</tr><tr>' +
                 ''.join(f'<th>{PROT[p]}</th>' for _ in camps for p in prots) + '</tr></thead><tbody>')
        for (m, k), _ in aum.groupby(['modelo', 'metodo'], sort=False):
            fila = f'<tr><td>{html.escape(m)}</td><td>{AUM.get(k, k)}</td>'
            for c in camps:
                for p in prots:
                    r = aum[(aum.campana == c) & (aum.protocolo == p) & (aum.modelo == m) & (aum.metodo == k)]
                    fila += '<td class="na">—</td>' if not len(r) else celda(r['media'].iloc[0], r['dt'].iloc[0], r['mediana'].iloc[0], best.get((c, p)) == (m, k))
            H.append(fila + '</tr>')
        H.append('</tbody></table></div>')

    if regA is not None:
        H.append('<h2>8. Registro por subconjunto de campañas (todos − 1 dentro de cada subconjunto)</h2>')
        for nom, T in (('A · sin aumento', regA), ('B · con aumento', regB)):
            if T is None:
                continue
            subs = list(dict.fromkeys(T.subconjunto))
            piv = T.pivot_table(index='modelo', columns='subconjunto', values='mediana', aggfunc='first')
            mp = T.pivot_table(index='modelo', columns='subconjunto', values='media', aggfunc='first')
            H.append(f'<h3>Tabla {nom}</h3><div class="table-wrap"><table><thead><tr><th>Modelo · media (mediana), m</th>' + ''.join(f'<th>{s}</th>' for s in subs) + '</tr></thead><tbody>' +
                     ''.join(f'<tr><td>{html.escape(m)}</td>' + ''.join(f'<td>{f(mp.loc[m, s])} ({f(piv.loc[m, s])})</td>' for s in subs) + '</tr>' for m in piv.index) + '</tbody></table></div>')
    if rep is not None:
        H.append('<h2>9. Reparto fijo 80/20 por calidad (sin etiqueta)</h2>' + tabla_metricas(rep.rename(columns={'mediana_m': 'mediana_m'}), cols=('mediana_m', 'media_m', 'p90_m', '<20m_%')))

    if anterior:
        P0 = leer(Path(anterior) / 'protocolos' / 'resumen.csv')
        if P0 is not None and pro is not None:
            H.append('<h2>10. Comparación con los resultados anteriores</h2><p>Antes: <code>DATA/datos_TFM</code>, escenario «solo boyas sincronizadas» (decidido con la etiqueta), 51 disparos. Ahora: <code>DATA/datos_finales</code>. Todos − 1, por campaña.</p>')
            filas = []
            for c in ('mayo', 'julio'):
                for m in ('Físico robusto', 'S4 · bayesiano', 'Híbrido ET', 'Bayesiano + retardos aprendidos'):
                    a = P0[(P0.campana == c) & (P0.protocolo == 'loeo') & (P0.modelo == m)]
                    b = pro[(pro.campana == c) & (pro.protocolo == 'loeo') & (pro.modelo == m)]
                    if len(a) and len(b):
                        filas.append(f'<tr><td>{CAMP[c]}</td><td>{m}</td><td>{int(a.n.iloc[0])}</td>{celda(a['media'].iloc[0], a['dt'].iloc[0], a['mediana'].iloc[0])}'
                                     f'<td>{int(b.n.iloc[0])}</td>{celda(b['media'].iloc[0], b['dt'].iloc[0], b['mediana'].iloc[0])}</tr>')
            H.append('<div class="table-wrap"><table><thead><tr><th>Campaña</th><th>Modelo</th><th>n antes</th><th>Antes</th><th>n ahora</th><th>Ahora</th></tr></thead><tbody>' + ''.join(filas) + '</tbody></table></div>')

    fig = R / 'figuras'
    mos = sorted(glob.glob(str(fig / 'mosaico_*.png')))
    if mos:
        H.append('<h2>11. Visualización por disparo</h2><p>Boyas, impacto real (estrella) y estimaciones de los modelos principales (todos − 1 dentro de cada campaña), en metros respecto al centro de la red.</p>')
        for m in mos:
            c = Path(m).stem.replace('mosaico_', '')
            H.append(f'<details open><summary><b>{CAMP.get(c, c)}</b></summary>{img(m, c)}</details>')

    H.append('<h2>12. Conclusiones y limitaciones</h2><ul>')
    H.append('<li>La calidad de los datos manda: con la hora corregida en origen y los disparos bien seleccionados, el localizador físico, sin entrenar, ya está en pocos metros. Los modelos aprendidos aportan poco sobre él y solo cuando lo corrigen.</li>')
    H.append('<li>El problema de sincronización no era acústico: era la reconstrucción de la hora (segundo GPS desfasado) y una boya sin PPS. Corregirlo recupera la boya 5 de Julio sin usar etiquetas.</li>')
    H.append(f'<li>Limitaciones: {len(V)} disparos, concentrados en Julio; Histórico y junio de 2024 con 2 cada uno; las etiquetas de Mayo son las menos precisas (umbral de 40 ms) y la boya 5 de Mayo no tiene corrección posible. Los resultados por campaña pequeña tienen mucha incertidumbre.</li>')
    H.append('<li>Siguiente paso: aplicar en operación las mismas comprobaciones sin etiqueta (cota física entre boyas, residuo del ajuste) y conseguir los datos de reloj de la boya 5 de Mayo.</li></ul>')
    H.append('<footer>Datos del proyecto de prácticas: no difundir. Coordenadas locales en metros; sin ubicación de las pruebas.</footer>')

    css = '''
:root{--ink:#172033;--muted:#5b6475;--line:#dbe2ec;--blue:#2a78d6;--green:#087443;--bg:#f6f8fb;--card:#fff;--note:#eef4ff}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--ink:#e7eaf0;--muted:#a3abba;--line:#2c3443;--blue:#5b9be6;--green:#4cc38a;--bg:#11151c;--card:#181d26;--note:#1a2436}}
:root[data-theme="dark"]{--ink:#e7eaf0;--muted:#a3abba;--line:#2c3443;--blue:#5b9be6;--green:#4cc38a;--bg:#11151c;--card:#181d26;--note:#1a2436}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1200px;margin:0 auto;padding:32px 16px 60px}h1{margin:0 0 6px;font-size:30px}h2{margin:34px 0 10px;font-size:21px}h3{margin:20px 0 8px;font-size:16px}
.sub,.small{color:var(--muted)}.small{font-size:13px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:18px}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}
.card b{display:block;font-size:24px;color:var(--blue)}.card span{color:var(--muted);font-size:13px}
.note{background:var(--note);border-left:4px solid var(--blue);padding:12px 15px;border-radius:6px;margin:12px 0}
.table-wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px;margin:8px 0}
table{border-collapse:collapse;width:100%;font-size:13.5px}th,td{border-bottom:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top}
th{background:color-mix(in srgb,var(--line) 45%,transparent);white-space:nowrap}tr:last-child td{border-bottom:0}
table.exp{min-width:1000px;font-size:12.5px}table.exp td{white-space:nowrap}th.grp{text-align:center}td.na{color:var(--muted);text-align:center}
.best,.best td{color:var(--green);font-weight:650}code{background:color-mix(in srgb,var(--line) 60%,transparent);border-radius:4px;padding:1px 4px}
img{max-width:100%;border:1px solid var(--line);border-radius:8px;background:#fff;margin:6px 0}
.chart{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:10px 0}
.chart figcaption{color:var(--muted);font-size:13px;margin-bottom:8px}
.bar-row{display:grid;grid-template-columns:minmax(150px,280px) 1fr 70px;align-items:center;gap:8px;padding:3px 0}
.bar-row:hover{background:color-mix(in srgb,var(--line) 35%,transparent)}.bar-lab{font-size:13px}.bar-val{font-size:13px;color:var(--muted);text-align:right}
.bar-track{height:12px}.bar{display:block;height:12px;background:var(--blue);border-radius:0 4px 4px 0;min-width:2px}
footer{margin-top:34px;color:var(--muted);font-size:13px}
@media (max-width:800px){.cards{grid-template-columns:repeat(2,1fr)}.bar-row{grid-template-columns:120px 1fr 60px}}'''
    doc = f'<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Informe final TFM</title><style>{css}</style></head><body><main>' + '\n'.join(H) + '</main></body></html>'
    Path(salida).write_text(doc, encoding='utf-8')
    print('Informe en', salida)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--resultados', default=str(RAIZ / 'results' / 'tfm' / 'datos_finales'))
    p.add_argument('--datos', default=str(RAIZ / 'DATA' / 'datos_finales'))
    p.add_argument('--anterior', default=str(RAIZ / 'results' / 'tfm'))
    p.add_argument('--salida', default=str(RAIZ / 'INFORME_FINAL_TFM.html'))
    a = p.parse_args()
    construir(a.resultados, a.datos, a.anterior, a.salida)

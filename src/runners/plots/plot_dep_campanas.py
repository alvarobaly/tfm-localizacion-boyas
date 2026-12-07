"""Figura 1 del TFM: densidad espectral de potencia mediana por campaña (conjunto final de 36 disparos)."""
import sys, glob, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert, welch
raiz = sys.argv[1] if len(sys.argv) > 1 else 'DATA/datos_finales'
salida = sys.argv[2] if len(sys.argv) > 2 else 'results/tfm/datos_finales/figuras/figura1_dep_por_campana.png'
grupos = {'historico': 'Histórica', 'junio24': 'Junio 2024', 'mayo': 'Mayo', 'julio': 'Julio'}
res = {g: [] for g in grupos}
for f in sorted(glob.glob(f'{raiz}/*/boyas.csv')):
    b = pd.read_csv(f); ev = pd.read_csv(f.replace('boyas.csv', 'eventos.csv')).set_index('id')
    for eid, g in b[b.registrada].groupby('id'):
        z = np.load(f'{raiz}/{f.split("/")[-2]}/senales/{eid}.npz')
        camp = ev.loc[eid, 'campana']
        for _, r in g.iterrows():
            x = z['audio'][int(r.boya) - 1].astype(float); fs = float(r.fs)
            x = x - x.mean()
            sos = butter(4, [20, 0.45 * fs], 'bandpass', fs=fs, output='sos')
            y = sosfiltfilt(sos, x)
            e = np.abs(hilbert(y)); k = int(fs * 1e-3); e = np.convolve(e, np.ones(k) / k, 'same')
            fondo, pico = np.median(e), e.max()
            i0 = int(np.argmax(e > fondo + 0.2 * (pico - fondo)))
            a, bb = max(0, i0 - int(0.1 * fs)), min(len(x), i0 + int(0.9 * fs))
            fr, P = welch(x[a:bb], fs=fs, nperseg=4096)
            res[camp].append((fr, P / P.sum()))
out = {}
for g, l in res.items():
    fr = l[0][0]; M = np.median([P for _, P in l], axis=0)
    out[g] = (fr, 10 * np.log10(M), len(l))
    pk = fr[1:][np.argmax(M[1:])]
    print(g, 'n =', len(l), ' pico en %.0f Hz' % pk)
estilo = [('historico', 'Histórica (impactos)', '#A84A22', '-'),
          ('junio24', 'Junio de 2024 (impactos)', '#E0956B', '--'),
          ('mayo', 'Mayo (cargas)', '#1F4E79', '-'),
          ('julio', 'Julio (cargas)', '#5B8E3A', '-')]
fig, ax = plt.subplots(figsize=(6.25, 850/300), dpi=300)
for k, lab, c, ls in estilo:
    f, db, n = out[k]; m = f > 0
    ax.semilogx(f[m], db[m], color=c, ls=ls, lw=1.1, label=f'{lab} (n = {n} registros)')
ax.set_xlim(10, 20000); ax.set_xlabel('Frecuencia (Hz)'); ax.set_ylabel('DEP normalizada (dB)')
ax.grid(True, which='both', alpha=0.3, lw=0.4)
for s in ['top', 'right']: ax.spines[s].set_visible(False)
ax.legend(loc='lower left', fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(salida)
for k in out:
    f, db, n = out[k]; m = (f > 100)
    i = np.argmax(db[m]); print(k, 'pico >100 Hz: %.0f Hz' % f[m][i], ' -10 dB band:', f[m][db[m] > db[m][i]-10].min().round(), '-', f[m][db[m] > db[m][i]-10].max().round())

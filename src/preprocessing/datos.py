"""Conjunto de datos unificado de las tres campañas (Histórico, Mayo y Julio)."""
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import C_SONIDO, CORREGIR_SEGUNDO_GPS, N_BOYAS, RUTA_DATOS, RUTA_ORIGEN

PARES = [(i, j) for i in range(1, N_BOYAS + 1) for j in range(i + 1, N_BOYAS + 1)]

FUENTES = {
    'historico': dict(mat='historico/Postprocesado.mat', prefijo='H', fuente='impacto', zona='Histórico'),
    'mayo': dict(mat='mayo/DatosMayoBoyas.mat', prefijo='M', fuente='detonacion', zona='Mayo'),
    'julio': dict(mat='julio/DatosJulioBoyas.mat', prefijo='J', fuente='detonacion', zona=None),
}
TIROS_MAYO = [2, 3] + list(range(5, 15))                     # no hay tiro 4
TIROS_JULIO = list(range(1, 31)) + list(range(32, 36))       # el tiro 31 no tiene grabación
DUPLICADOS = {'J18': 'Grabación duplicada de J19 (descartada)'}
UMBRAL_SATURACION = 0.999


def _celda(x):
    return np.asarray(x, dtype=float).ravel() if np.size(x) else np.array([])


def _invertir_tdoa(P, tau, c=C_SONIDO):
    """Punto (N, E) tal que (r_j - r_i) / c = tau_ij para los pares compactos de las boyas de P (k x 2)."""
    from scipy.optimize import least_squares
    pares = [(a, b) for a in range(len(P)) for b in range(a + 1, len(P))]
    obs = np.asarray(tau[:len(pares)], float)

    def res(p):
        r = np.hypot(*(p - P).T)
        return np.array([(r[b] - r[a]) / c for a, b in pares]) - obs

    centro = P.mean(0)
    mejores = []
    for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        for radio in (0.0, 100.0, 400.0, 1200.0):
            s = least_squares(res, centro + radio * np.array([np.cos(ang), np.sin(ang)]), xtol=1e-12, ftol=1e-14)
            mejores.append((float(np.abs(s.fun).max()), s.x))
    err, x = min(mejores, key=lambda t: t[0])
    return x, err


def _leer_mat(ruta):
    import scipy.io as sio
    m = sio.loadmat(ruta)
    ned = [k for k in m if k.startswith('NED')][0]
    return m['Canal_audio1_sync'], m['Tiempo_Canal_sync'], m[ned], m['tbi_tbj']


def _tabla_horas(origen, campana):
    """Fecha y hora de cada tiro (Histórico: tabla de tiros; Mayo y Julio: hora GPS de la primera boya)."""
    if campana == 'historico':
        f = origen / 'Otras_cosas' / 'Tabla_Tiros.csv'
        if not f.exists():
            return {}
        t = pd.read_csv(f)
        return {int(r.Tiro): pd.Timestamp(int(r.Year), int(r.Month), int(r.Day), int(r.Hour), int(r.Minute),
                                           int(float(r.Second))) for r in t.itertuples()}
    f = origen / 'csvs' / campana / 'TiroTable.csv'
    if not f.exists():
        return {}
    t = pd.read_csv(f).drop_duplicates('event')
    return {int(r.event): pd.Timestamp(int(r.Year), int(r.Month), int(r.Day), int(r.Hour), int(r.Minute),
                                        int(r.Second)) for r in t.itertuples()}


def construir_dataset(origen=RUTA_ORIGEN, destino=RUTA_DATOS, verbose=True):
    """Genera la carpeta del conjunto de datos unificado desde los .mat originales."""
    origen, destino = Path(origen), Path(destino)
    (destino / 'senales').mkdir(parents=True, exist_ok=True)
    eventos, boyas, tdoa = [], [], []
    for campana, cfg in FUENTES.items():
        A, T, P, TB = _leer_mat(origen / cfg['mat'])
        horas = _tabla_horas(origen, campana)
        if campana == 'historico':
            splash = pd.read_csv(origen / 'historico' / 'NED_Splash.csv', header=None)[0]
            tiros = list(range(1, A.shape[0] + 1))
        else:
            tiros = TIROS_MAYO if campana == 'mayo' else TIROS_JULIO
        for fila, tiro in enumerate(tiros):
            eid = f"{cfg['prefijo']}{tiro:02d}"
            reg = np.array([np.size(A[fila, b]) > 0 for b in range(N_BOYAS)])
            pos = np.full((N_BOYAS, 2), np.nan)
            for b in range(N_BOYAS):
                p = _celda(P[fila, b])
                if reg[b] and p.size >= 2:
                    pos[b] = p[:2]
            reg &= np.isfinite(pos[:, 0])
            n = max([np.size(A[fila, b]) for b in range(N_BOYAS)] + [0])
            audio = np.full((N_BOYAS, n), np.nan, np.float32)
            fs = np.full(N_BOYAS, np.nan)
            for b in np.flatnonzero(reg):
                x, t = _celda(A[fila, b]), _celda(T[fila, b])
                audio[b, :x.size] = x
                fs[b] = 1.0 / np.median(np.diff(t))
            impacto, err_inv = np.full(2, np.nan), np.nan
            if campana == 'historico':
                v = np.array([float(s) for s in str(splash[fila]).split(',')])
                if np.any(v[:2] != 0):
                    impacto = v[:2]
            else:
                tb = np.array([_celda(x)[0] if np.size(x) else np.nan for x in TB[fila]])
                if reg.sum() >= 3 and np.isfinite(tb[0]):
                    impacto, err_inv = _invertir_tdoa(pos[reg], tb)
            motivo = ''
            if eid in DUPLICADOS:
                motivo = DUPLICADOS[eid]
            elif reg.sum() == 0:
                motivo = 'Sin grabaciones procesadas'
            elif not np.all(np.isfinite(impacto)):
                motivo = 'Sin etiqueta de impacto'
            elif reg.sum() < 3:
                motivo = f'Solo {reg.sum()} boya(s) con grabación'
            centro = np.nanmean(pos[reg], 0) if reg.any() else np.full(2, np.nan)
            radio = float(np.nanmax(np.hypot(*(pos[reg] - centro).T))) if reg.any() else np.nan
            dist = float(np.hypot(*(impacto - centro))) if np.all(np.isfinite(impacto)) else np.nan
            hora = horas.get(fila + 1 if campana != 'historico' else tiro)
            zona = cfg['zona'] or ('Julio-A' if hora is not None and hora.day == 30 else 'Julio-B')
            eventos.append(dict(id=eid, campana=campana, tiro=tiro, fuente=cfg['fuente'], zona=zona, fecha_hora=hora,
                                n_boyas=int(reg.sum()), boyas_registradas=''.join(str(b + 1) for b in np.flatnonzero(reg)),
                                utilizable=motivo == '', motivo_no_utilizable=motivo,
                                north_impacto_m=impacto[0], east_impacto_m=impacto[1],
                                dist_centro_m=dist, radio_red_m=radio, dentro_red=bool(dist <= radio) if np.isfinite(dist) else False,
                                duracion_s=float(n / np.nanmean(fs)) if reg.any() else np.nan, fs_media=float(np.nanmean(fs)) if reg.any() else np.nan,
                                boyas_saturadas=int(sum(np.nanmax(np.abs(audio[b])) >= UMBRAL_SATURACION for b in np.flatnonzero(reg))),
                                error_inversion_tdoa_s=err_inv))
            for b in range(N_BOYAS):
                x = audio[b][np.isfinite(audio[b])] if reg[b] else np.array([])
                boyas.append(dict(id=eid, boya=b + 1, registrada=bool(reg[b]),
                                  north_m=pos[b, 0], east_m=pos[b, 1], fs=fs[b], n_muestras=int(x.size),
                                  muestras_saturadas=int((np.abs(x) >= UMBRAL_SATURACION).sum()) if x.size else 0,
                                  amp_max=float(np.abs(x).max()) if x.size else np.nan,
                                  rms=float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan))
            for i, j in PARES:
                ok = reg[i - 1] and reg[j - 1] and np.all(np.isfinite(impacto))
                tau = (np.hypot(*(impacto - pos[j - 1])) - np.hypot(*(impacto - pos[i - 1]))) / C_SONIDO if ok else np.nan
                tdoa.append(dict(id=eid, boya_i=i, boya_j=j, tau_s=tau))
            if reg.any():
                np.savez_compressed(destino / 'senales' / f'{eid}.npz', audio=audio, fs=fs)
            if verbose:
                print(f"{eid}: {reg.sum()} boyas · {'utilizable' if motivo == '' else motivo}")
    pd.DataFrame(eventos).to_csv(destino / 'eventos.csv', index=False)
    pd.DataFrame(boyas).to_csv(destino / 'boyas.csv', index=False)
    pd.DataFrame(tdoa).to_csv(destino / 'tdoa_referencia.csv', index=False)
    resumen = pd.DataFrame(eventos).groupby('campana').agg(tiros=('id', 'size'), utilizables=('utilizable', 'sum'))
    resumen.to_csv(destino / 'resumen_campanas.csv')
    return resumen


class Dataset:
    """Acceso a los eventos del conjunto de datos unificado."""

    def __init__(self, ruta=RUTA_DATOS, campanas=None, solo_utilizables=True):
        self.ruta = Path(ruta)
        carpetas = [self.ruta] if (self.ruta / 'eventos.csv').exists() else sorted(
            c for c in self.ruta.iterdir() if (c / 'eventos.csv').exists()) if self.ruta.is_dir() else []
        if not carpetas:
            raise FileNotFoundError(f'No existe {self.ruta / "eventos.csv"}. Genera el conjunto con '
                                    f'`python -m src.runners.tfm_experimentos datos` (construir_dataset).')
        leer = lambda f, **kw: pd.concat([pd.read_csv(c / f, **kw) for c in carpetas], ignore_index=True)
        ev = leer('eventos.csv', parse_dates=['fecha_hora'])
        self._carpeta = {i: c for c in carpetas for i in pd.read_csv(c / 'eventos.csv', usecols=['id']).id}
        if campanas is not None:
            ev = ev[ev.campana.isin(campanas)]
        if solo_utilizables:
            ev = ev[ev.utilizable]
        self.eventos = ev.set_index('id', drop=False)
        self.boyas = leer('boyas.csv')
        self.tdoa_referencia = leer('tdoa_referencia.csv')
        self._cache = {}
        self.recargar_correcciones()

    def recargar_correcciones(self):
        """Correcciones de segundo GPS {id: {boya: s}} (``calidad.detectar_segundo_gps``), si existen."""
        f = self.ruta / 'correcciones_reloj.csv'
        c = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['id', 'boya', 'correccion_s'])
        self.correcciones = {i: {int(b): float(s) for b, s in zip(g.boya, g.correccion_s)} for i, g in c.groupby('id')}
        self._cache = {k: v for k, v in self._cache.items() if not k[1]}

    @property
    def ids(self):
        return self.eventos.id.tolist()

    def __len__(self):
        return len(self.eventos)

    def evento(self, eid, corregir=CORREGIR_SEGUNDO_GPS):
        """Evento como diccionario."""
        clave = (eid, bool(corregir) and eid in self.correcciones)
        if clave not in self._cache:
            fila = self.eventos.loc[eid]
            b = self.boyas[self.boyas.id == eid].sort_values('boya')
            reg = b.registrada.values.astype(bool)
            d = np.load(self._carpeta.get(eid, self.ruta) / 'senales' / f'{eid}.npz')
            audio = d['audio'].copy()
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768
                audio[~d['grabada']] = np.nan
            if clave[1]:
                from .calidad import aplicar_correccion
                for boya, s in self.correcciones[eid].items():
                    audio[boya - 1] = aplicar_correccion(audio[boya - 1], float(d['fs'][boya - 1]), s)
            self._cache[clave] = dict(
                id=eid, campana=fila.campana, zona=fila.zona, fuente=fila.fuente,
                dentro_red=bool(fila.dentro_red), dist_centro_m=float(fila.dist_centro_m),
                registrada=reg, pos_boyas_ne=np.where(reg[:, None], b[['north_m', 'east_m']].values, np.nan),
                impacto_ne=np.array([fila.north_impacto_m, fila.east_impacto_m]),
                audio=audio, fs=d['fs'])
        e = self._cache[clave]
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in e.items()}

    def tdoa_ref(self, eid):
        """Retardos de referencia {(i, j): t_j - t_i}."""
        t = self.tdoa_referencia[(self.tdoa_referencia.id == eid) & self.tdoa_referencia.tau_s.notna()]
        return {(int(i), int(j)): float(v) for i, j, v in zip(t.boya_i, t.boya_j, t.tau_s)}

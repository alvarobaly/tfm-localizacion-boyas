"""Aumento de datos A: transformaciones de los eventos reales y modelo entrenado con aumento."""
import pickle
import zlib

import numpy as np

from ..config import C_SONIDO, RUTA_RESULTADOS, UMBRAL_SINCRONIA_S
from ..models.localization.localizacion import ModeloML, centro_red, retardos_evento
from ..preprocessing.signal_algorithms.retardos import llegada_envolvente, tdoa_dict
from ..preprocessing.signal_algorithms.senal import limpiar, pasabanda

N_COPIAS = 10
SUBFAMILIAS_SENAL = ('ruido', 'filtro', 'saturacion')
SUBFAMILIAS_GEOMETRIA = ('desplazamiento', 'giro')
CONDICIONES = {
    'senal': list(SUBFAMILIAS_SENAL),
    'perdida': ['perdida'],
    'geometria': list(SUBFAMILIAS_GEOMETRIA),
    'todas': list(SUBFAMILIAS_SENAL) + ['perdida'] + list(SUBFAMILIAS_GEOMETRIA),
    'sim': ['sim'],
    'gauss_local': ['gauss_local'],
    'audio': ['audio'],
}
R_DESPLAZAMIENTO_M = 100.0
SALTO_MAX_S = UMBRAL_SINCRONIA_S


def _rng(eid, subfamilia, k):
    return np.random.default_rng(zlib.crc32(f'{eid}|{subfamilia}|{k}'.encode()))


def g(p, P, i, j, c=C_SONIDO):
    """Retardo geométrico t_j - t_i de una fuente en p."""
    return (np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / c


def ruido_de_fondo(x, fs, margen_s=0.05):
    """Tramo de la grabación anterior a la llegada (menos un margen)."""
    x = limpiar(x)
    t = llegada_envolvente(x, fs)
    return x[:max(0, int((t - margen_s) * fs))]


def ruido_con_espectro(fondo, n, rng):
    """Ruido de n muestras con el espectro de amplitud de `fondo` y fases aleatorias."""
    A = np.abs(np.fft.rfft(fondo - fondo.mean(), n))
    fase = np.exp(2j * np.pi * rng.random(A.size))
    fase[0] = 1.0
    r = np.fft.irfft(A * fase, n)
    return r * (fondo.std() / (r.std() + 1e-15))


def _copia(ev, subfamilia, k, reg, P, impacto, tau):
    return dict(id=f"{ev['id']}~{subfamilia}{k}", origen=ev['id'], origenes=frozenset({ev['id']}),
                subfamilia=subfamilia, campana=ev['campana'], zona=ev.get('zona'), registrada=np.asarray(reg, bool),
                pos_boyas_ne=np.asarray(P, float), impacto_ne=np.asarray(impacto, float),
                tau={p: float(t) for p, t in tau.items()})


_LLEGADAS = {}


def _llegada_original(ev, b):
    if (ev['id'], b) not in _LLEGADAS:
        _LLEGADAS[(ev['id'], b)] = llegada_envolvente(limpiar(ev['audio'][b]), float(ev['fs'][b]))
    return _LLEGADAS[(ev['id'], b)]


def copia_senal(ev, subfamilia, k, tecnica='env_gcc'):
    rng = _rng(ev['id'], subfamilia, k)
    audio = np.array(ev['audio'], dtype=np.float64, copy=True)
    reg = np.asarray(ev['registrada'], bool).copy()
    for b in np.flatnonzero(reg):
        x, fs = audio[b], float(ev['fs'][b])
        ok = np.isfinite(x)
        y = x[ok]
        if subfamilia == 'ruido':
            fondo = ruido_de_fondo(y, fs)
            if fondo.size > int(0.1 * fs):
                db = rng.uniform(6, 18)
                y = y + ruido_con_espectro(fondo, y.size, rng) * np.sqrt(10 ** (db / 10) - 1)
        elif subfamilia == 'filtro':
            y = pasabanda(y - y.mean(), fs, rng.uniform(20, 300), rng.uniform(1500, 0.45 * fs))
        elif subfamilia == 'saturacion':
            a = rng.uniform(0.1, 0.5) * np.max(np.abs(y))
            y = np.clip(y, -a, a)
        audio[b, ok] = y
    e = dict(ev, audio=audio, id=f"{ev['id']}~{subfamilia}{k}", tau=None)
    for b in np.flatnonzero(reg):
        fs = float(ev['fs'][b])
        if abs(llegada_envolvente(limpiar(audio[b]), fs) - _llegada_original(ev, b)) > SALTO_MAX_S:
            reg[b] = False
    if reg.sum() < 3:
        return None
    e['registrada'] = reg
    tau = tdoa_dict(e, tecnica)
    P = np.where(reg[:, None], ev['pos_boyas_ne'], np.nan)
    return _copia(ev, subfamilia, k, reg, P, ev['impacto_ne'], tau)


def copia_perdida(ev, k, tecnica='env_gcc'):
    reg = np.asarray(ev['registrada'], bool).copy()
    if reg.sum() < 4:
        return None
    rng = _rng(ev['id'], 'perdida', k)
    reg[rng.choice(np.flatnonzero(reg))] = False
    tau = {p: t for p, t in retardos_evento(ev, tecnica).items() if reg[p[0] - 1] and reg[p[1] - 1]}
    return _copia(ev, 'perdida', k, reg, np.where(reg[:, None], ev['pos_boyas_ne'], np.nan), ev['impacto_ne'], tau)


def copia_desplazamiento(ev, k, tecnica='env_gcc'):
    rng = _rng(ev['id'], 'desplazamiento', k)
    P = np.asarray(ev['pos_boyas_ne'], float)
    p = np.asarray(ev['impacto_ne'], float)
    r, a = R_DESPLAZAMIENTO_M * np.sqrt(rng.random()), 2 * np.pi * rng.random()
    p2 = p + r * np.array([np.cos(a), np.sin(a)])
    tau = {(i, j): t + g(p2, P, i, j) - g(p, P, i, j) for (i, j), t in retardos_evento(ev, tecnica).items()}
    return _copia(ev, 'desplazamiento', k, ev['registrada'], P, p2, tau)


def girar(ev, rng):
    """Giro aleatorio (y reflexión con p = 0,5) de la escena alrededor del centro de la red."""
    reg = np.asarray(ev['registrada'], bool)
    P = np.asarray(ev['pos_boyas_ne'], float)
    centro = centro_red(ev)
    a = 2 * np.pi * rng.random()
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if rng.random() < 0.5:
        R = R @ np.diag([1.0, -1.0])
    Pm = (P - centro) @ R.T + centro
    Pm[~reg] = np.nan
    return R, centro, Pm


def copia_giro(ev, k, tecnica='env_gcc'):
    rng = _rng(ev['id'], 'giro', k)
    R, centro, Pm = girar(ev, rng)
    p2 = (np.asarray(ev['impacto_ne'], float) - centro) @ R.T + centro
    return _copia(ev, 'giro', k, ev['registrada'], Pm, p2, retardos_evento(ev, tecnica))


def copias_evento(ev, subfamilia, n=N_COPIAS, tecnica='env_gcc'):
    out = []
    for k in range(n):
        if subfamilia in SUBFAMILIAS_SENAL:
            c = copia_senal(ev, subfamilia, k, tecnica)
        elif subfamilia == 'perdida':
            c = copia_perdida(ev, k, tecnica)
        elif subfamilia == 'desplazamiento':
            c = copia_desplazamiento(ev, k, tecnica)
        elif subfamilia == 'giro':
            c = copia_giro(ev, k, tecnica)
        else:
            raise ValueError(subfamilia)
        if c is not None:
            out.append(c)
    return out


class Banco:
    """Copias aumentadas {id_origen: {subfamilia: [copia, ...]}}."""

    def __init__(self, copias=None):
        self.copias = copias or {}

    def unir(self, otro):
        for eid, sf in otro.copias.items():
            self.copias.setdefault(eid, {}).update(sf)
        return self

    def subfamilias(self):
        return sorted({s for sf in self.copias.values() for s in sf})

    def seleccionar(self, ids_train, condicion, n=N_COPIAS):
        """Copias para entrenar: hasta n por evento de entrenamiento y condición."""
        train = set(ids_train)
        if isinstance(condicion, str):
            partes = [(CONDICIONES.get(condicion, [condicion]), n)]
        else:
            partes = [(CONDICIONES.get(c, [c]), m) for c, m in condicion]
        out = []
        for eid in sorted(train):
            sf = self.copias.get(eid, {})
            for subs, m in partes:
                listas = [[c for c in sf.get(s, []) if c['origenes'] <= train] for s in subs]
                elegidas, k = [], 0
                while len(elegidas) < m and any(k < len(l) for l in listas):
                    for l in listas:
                        if k < len(l) and len(elegidas) < m:
                            elegidas.append(l[k])
                    k += 1
                out += elegidas
        assert all(c['origenes'] <= train for c in out), 'Fuga: copia con orígenes fuera del entrenamiento'
        return out

    def guardar(self, ruta):
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with open(ruta, 'wb') as f:
            pickle.dump(self.copias, f)
        return ruta

    @classmethod
    def cargar(cls, ruta):
        with open(ruta, 'rb') as f:
            return cls(pickle.load(f))


def ruta_banco(escenario='admisibles'):
    return RUTA_RESULTADOS / 'aumento' / f'banco_{escenario}.pkl'


def generar_banco(eventos, ids=None, subfamilias=CONDICIONES['todas'], n=N_COPIAS, tecnica='env_gcc', verbose=True):
    banco = Banco()
    for k, eid in enumerate(ids or list(eventos)):
        banco.copias[eid] = {s: copias_evento(eventos[eid], s, n, tecnica) for s in subfamilias}
        if verbose and (k + 1) % 10 == 0:
            print(f'  banco 05a: {k + 1} eventos')
    return banco


class ModeloAumentado:
    """ModeloML entrenado con los eventos reales de entrenamiento más sus copias aumentadas."""

    def __init__(self, nombre, fabrica, banco, condicion, tecnica='env_gcc', con_fisico=False, modo='directo',
                 n_copias=N_COPIAS):
        self.base = ModeloML(nombre, fabrica, tecnica, con_fisico=con_fisico, modo=modo)
        self.banco, self.condicion, self.n_copias = banco, condicion, n_copias
        self.nombre = nombre

    def ajustar(self, eventos):
        ids = {e['id'] for e in eventos}
        copias = self.banco.seleccionar(ids, self.condicion, self.n_copias)
        self.n_aumentados_ = len(copias)
        self.base.ajustar(list(eventos) + copias)
        return self

    def predecir(self, ev):
        return self.base.predecir(ev)

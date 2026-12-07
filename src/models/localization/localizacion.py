"""Localizadores del TFM: físico (multilateración TDOA), físico robusto y modelos de aprendizaje automático."""
import numpy as np
from scipy.optimize import least_squares

from ...config import C_SONIDO, N_BOYAS, RADIO_VIGILANCIA_M
from ...preprocessing.signal_algorithms.retardos import tdoa_dict

F_SCALE_S = 0.005
MARGEN_COTA_S = 0.010
UMBRAL_RESIDUO_S = 0.010
_CACHE = {}
_CACHE_FISICO = {}


def boyas_de(ev):
    return [int(b) + 1 for b in np.flatnonzero(ev['registrada'])]


def centro_red(ev):
    return np.nanmean(np.asarray(ev['pos_boyas_ne'])[np.asarray(ev['registrada'], bool)], axis=0)


def retardos_evento(ev, tecnica='env_gcc'):
    """{(i, j): tau_ij} para los pares de boyas registradas del evento (i < j, numeradas desde 1)."""
    boyas = set(boyas_de(ev))
    if ev.get('tau') is not None:
        return {p: t for p, t in ev['tau'].items() if p[0] in boyas and p[1] in boyas and np.isfinite(t)}
    clave = (ev['id'], tecnica)
    tau = _CACHE.setdefault(clave, {})
    pares = {(i, j) for i in boyas for j in boyas if i < j}
    if not pares <= set(tau):
        tau.update(tdoa_dict(ev, tecnica))
    return {p: tau[p] for p in pares}


def limpiar_cache():
    _CACHE.clear()
    _CACHE_FISICO.clear()


def residuos_pares(p, P, tau, c=C_SONIDO):
    """Residuo (s) de cada par: (r_j - r_i) / c - tau_ij."""
    return np.array([(np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / c - t for (i, j), t in tau.items()])


def multilaterar(P, tau, c=C_SONIDO, f_scale=F_SCALE_S, previa=None):
    """Posición [N, E] que mejor explica los retardos `tau` ({(i, j): t_j - t_i}) con las boyas en P (5 x 2)."""
    boyas = sorted({b for par in tau for b in par})
    Pb = P[np.array(boyas) - 1]
    centro = Pb.mean(0)
    radio = max(float(np.max(np.hypot(*(Pb - centro).T))), 50.0)
    pares = list(tau.items())

    def fun(p):
        r = np.array([(np.hypot(*(p - P[j - 1])) - np.hypot(*(p - P[i - 1]))) / c - t for (i, j), t in pares]) / f_scale
        if previa is not None:
            r = np.concatenate([r, previa[1] @ (p - previa[0])])
        return r

    arranques = [centro] + [centro + radio * np.array([np.cos(a), np.sin(a)])
                            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    mejor = None
    for x0 in arranques:
        s = least_squares(fun, x0, loss='soft_l1', f_scale=1.0, max_nfev=200)
        if mejor is None or s.cost < mejor.cost * (1 - 1e-3) - 1e-9:
            mejor = s
    return mejor.x


def incoherentes_cota(P, tau, c=C_SONIDO, margen=MARGEN_COTA_S):
    """Pares que incumplen la cota física |tau_ij| <= d_ij / c + margen."""
    return [(i, j) for (i, j), t in tau.items() if abs(t) > np.hypot(*(P[i - 1] - P[j - 1])) / c + margen]


def quitar_por_cota(P, tau, boyas, c=C_SONIDO, margen=MARGEN_COTA_S):
    """Quita, una a una, la boya con más pares incoherentes (desempate: mayor exceso total)."""
    boyas = list(boyas)
    while len(boyas) >= 3:
        sub = {p: t for p, t in tau.items() if p[0] in boyas and p[1] in boyas}
        malos = incoherentes_cota(P, sub, c, margen)
        if not malos:
            break
        cuenta = {b: 0.0 for b in boyas}
        for (i, j) in malos:
            exceso = abs(sub[(i, j)]) - np.hypot(*(P[i - 1] - P[j - 1])) / c
            for b in (i, j):
                cuenta[b] += 1 + 1e-3 * exceso
        boyas.remove(max(cuenta, key=cuenta.get))
    return boyas


class LocalizadorFisico:
    def __init__(self, tecnica='env_gcc', robusto=False, c=C_SONIDO, vigilancia_m=RADIO_VIGILANCIA_M):
        self.tecnica, self.robusto, self.c, self.vigilancia = tecnica, robusto, c, vigilancia_m

    def ajustar(self, eventos):
        return self

    def localizar(self, ev):
        """Devuelve (posición o None, boyas usadas)."""
        tau_ev = ev.get('tau')
        clave = (ev['id'], self.tecnica, self.robusto, self.c, self.vigilancia, tuple(boyas_de(ev)),
                 tuple(np.round(np.asarray(ev['pos_boyas_ne'], float)[np.asarray(ev['registrada'], bool)], 6).ravel()),
                 None if tau_ev is None else tuple(sorted(tau_ev.items())))
        if clave not in _CACHE_FISICO:
            pos, boyas = self._localizar(ev)
            _CACHE_FISICO[clave] = (None if pos is None else pos.copy(), list(boyas))
        pos, boyas = _CACHE_FISICO[clave]
        return (None if pos is None else pos.copy()), list(boyas)

    def _localizar(self, ev):
        P = np.asarray(ev['pos_boyas_ne'], float)
        tau = retardos_evento(ev, self.tecnica)
        boyas = boyas_de(ev)
        boyas = [b for b in boyas if any(b in par for par in tau)]
        if self.robusto:
            boyas = quitar_por_cota(P, tau, boyas, self.c)
        if len(boyas) < 3:
            return None, boyas
        while True:
            sub = {p: t for p, t in tau.items() if p[0] in boyas and p[1] in boyas}
            pos = multilaterar(P, sub, self.c)
            if not self.robusto or len(boyas) <= 3:
                break
            res = residuos_pares(pos, P, sub, self.c)
            por_boya = {b: np.sqrt(np.mean([r ** 2 for (p, r) in zip(sub, res) if b in p])) for b in boyas}
            peor = max(por_boya, key=por_boya.get)
            if por_boya[peor] <= UMBRAL_RESIDUO_S:
                break
            boyas.remove(peor)
        centro = centro_red(ev)
        if np.hypot(*(pos - centro)) > self.vigilancia:
            return None, boyas
        return pos, boyas

    def predecir(self, ev):
        return self.localizar(ev)[0]

    def residuo_rms(self, ev):
        """RMS (s) de los residuos de los pares de las boyas que conserva el localizador."""
        pos, boyas = self.localizar(ev)
        if pos is None:
            return np.nan
        tau = {p: t for p, t in retardos_evento(ev, self.tecnica).items() if p[0] in boyas and p[1] in boyas}
        return float(np.sqrt(np.mean(residuos_pares(pos, np.asarray(ev['pos_boyas_ne'], float), tau, self.c) ** 2)))


PARES = [(i, j) for i in range(1, N_BOYAS + 1) for j in range(i + 1, N_BOYAS + 1)]


def caracteristicas(ev, tecnica='env_gcc', fisico=None):
    """Vector de características de longitud fija de un evento."""
    reg = np.asarray(ev['registrada'], bool)
    centro = centro_red(ev)
    P = np.where(reg[:, None], np.asarray(ev['pos_boyas_ne'], float) - centro, 0.0)
    tau = retardos_evento(ev, tecnica)
    t = np.array([tau.get(p, 0.0) for p in PARES]) * 1e3          # ms
    x = [P.ravel(), reg.astype(float), t]
    pf = None
    if fisico is not None:
        pf = fisico.predecir(ev)
        x.append(np.r_[(pf - centro) if pf is not None else np.zeros(2), float(pf is None)])
    return np.concatenate(x), centro, pf


class ModeloML:
    """Modelo de aprendizaje automático sobre las características de ``caracteristicas``."""

    def __init__(self, nombre, fabrica, tecnica='env_gcc', con_fisico=False, modo='directo'):
        self.nombre, self.fabrica, self.tecnica, self.modo = nombre, fabrica, tecnica, modo
        self.con_fisico = con_fisico or modo == 'correccion'

    def _fisico(self):
        return LocalizadorFisico(self.tecnica, robusto=True) if self.con_fisico else None

    def _xy(self, eventos):
        X, Y = [], []
        f = self._fisico()
        for ev in eventos:
            x, centro, pf = caracteristicas(ev, self.tecnica, f)
            base = pf if (self.modo == 'correccion' and pf is not None) else centro
            X.append(x)
            Y.append(np.asarray(ev['impacto_ne']) - base)
        return np.array(X), np.array(Y)

    def ajustar(self, eventos):
        X, Y = self._xy(eventos)
        self.modelo_ = self.fabrica().fit(X, Y)
        return self

    def predecir(self, ev):
        x, centro, pf = caracteristicas(ev, self.tecnica, self._fisico())
        base = pf if (self.modo == 'correccion' and pf is not None) else centro
        return base + self.modelo_.predict(x[None])[0]

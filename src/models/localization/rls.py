"""Híbrido con corrector adaptativo por mínimos cuadrados recursivos (RLS) (Haykin, 2014)."""
import numpy as np

from .localizacion import LocalizadorFisico, caracteristicas


class HibridoRLS:
    def __init__(self, olvido=1.0, delta=1.0, tecnica='env_gcc'):
        self.olvido, self.delta, self.tecnica = olvido, delta, tecnica

    def _xy(self, ev, f):
        x, centro, pf = caracteristicas(ev, self.tecnica, f)
        return x, (pf if pf is not None else centro)

    def ajustar(self, eventos):
        f = LocalizadorFisico(self.tecnica, robusto=True)
        eventos = sorted(eventos, key=lambda e: e['id'])
        X, B = zip(*[self._xy(e, f) for e in eventos])
        X = np.array(X)
        Y = np.array([np.asarray(e['impacto_ne']) - b for e, b in zip(eventos, B)])
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[(X - self.mu_) / self.sd_, np.ones(len(X))]
        n = Z.shape[1]
        P = np.eye(n) / self.delta
        W = np.zeros((n, 2))
        for z, y in zip(Z, Y):
            Pz = P @ z
            k = Pz / (self.olvido + z @ Pz)
            W += np.outer(k, y - z @ W)
            P = (P - np.outer(k, Pz)) / self.olvido
        self.W_ = W
        return self

    def predecir(self, ev):
        x, base = self._xy(ev, LocalizadorFisico(self.tecnica, robusto=True))
        z = np.r_[(x - self.mu_) / self.sd_, 1.0]
        return base + z @ self.W_

"""Redes neuronales 1D (CNN 1D y TCN) implementadas con NumPy, para el estimador de retardos aprendido."""
import numpy as np

N_CANALES, N_PUNTOS = 3, 121


class _Param:
    def __init__(self, v):
        self.v, self.g = v, np.zeros_like(v)
        self.m, self.s = np.zeros_like(v), np.zeros_like(v)


class Conv1D:
    def __init__(self, cin, cout, k, dil=1, causal=False, rng=None):
        lim = np.sqrt(6.0 / (cin * k + cout * k))
        self.W = _Param(rng.uniform(-lim, lim, (cout, cin, k)))
        self.b = _Param(np.zeros(cout))
        self.k, self.d, self.causal = k, dil, causal

    def params(self):
        return [self.W, self.b]

    def _pads(self):
        tot = (self.k - 1) * self.d
        return (tot, 0) if self.causal else (tot // 2, tot - tot // 2)

    def forward(self, x):
        self.L = x.shape[2]
        self.xp = np.pad(x, ((0, 0), (0, 0), self._pads()))
        y = np.zeros((x.shape[0], self.W.v.shape[0], self.L)) + self.b.v[None, :, None]
        for t in range(self.k):
            y += np.einsum('oc,bcl->bol', self.W.v[:, :, t], self.xp[:, :, t * self.d:t * self.d + self.L], optimize=True)
        return y

    def backward(self, dy):
        dxp = np.zeros_like(self.xp)
        self.b.g += dy.sum((0, 2))
        for t in range(self.k):
            xt = self.xp[:, :, t * self.d:t * self.d + self.L]
            self.W.g[:, :, t] += np.einsum('bol,bcl->oc', dy, xt, optimize=True)
            dxp[:, :, t * self.d:t * self.d + self.L] += np.einsum('oc,bol->bcl', self.W.v[:, :, t], dy, optimize=True)
        a, _ = self._pads()
        return dxp[:, :, a:a + self.L]


class Dense:
    def __init__(self, nin, nout, rng):
        lim = np.sqrt(6.0 / (nin + nout))
        self.W = _Param(rng.uniform(-lim, lim, (nin, nout)))
        self.b = _Param(np.zeros(nout))

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        self.x = x
        return x @ self.W.v + self.b.v

    def backward(self, dy):
        self.W.g += self.x.T @ dy
        self.b.g += dy.sum(0)
        return dy @ self.W.v.T


class ReLU:
    def params(self):
        return []

    def forward(self, x):
        self.m = x > 0
        return x * self.m

    def backward(self, dy):
        return dy * self.m


class Flatten:
    def params(self):
        return []

    def forward(self, x):
        self.s = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dy):
        return dy.reshape(self.s)


class Secuencia:
    def __init__(self, capas):
        self.capas = capas

    def params(self):
        return [p for c in self.capas for p in c.params()]

    def forward(self, x):
        for c in self.capas:
            x = c.forward(x)
        return x

    def backward(self, dy):
        for c in reversed(self.capas):
            dy = c.backward(dy)
        return dy


class BloqueResidual:
    """Bloque TCN: dos convoluciones causales dilatadas con ReLU y suma residual (1x1 si cambian los canales)."""

    def __init__(self, cin, cout, k, dil, rng):
        self.ramal = Secuencia([Conv1D(cin, cout, k, dil, True, rng), ReLU(), Conv1D(cout, cout, k, dil, True, rng)])
        self.atajo = Conv1D(cin, cout, 1, 1, True, rng) if cin != cout else None
        self.relu = ReLU()

    def params(self):
        return self.ramal.params() + (self.atajo.params() if self.atajo else [])

    def forward(self, x):
        r = self.atajo.forward(x) if self.atajo else x
        return self.relu.forward(self.ramal.forward(x) + r)

    def backward(self, dy):
        dy = self.relu.backward(dy)
        dx = self.ramal.backward(dy)
        return dx + (self.atajo.backward(dy) if self.atajo else dy)


class _RedBase:
    epocas, lote, tasa, delta_huber = 40, 128, 1e-3, 1.0

    def __init__(self, semilla=0):
        self.semilla = semilla

    def _construir(self, rng):
        raise NotImplementedError

    def _x(self, X):
        X = np.asarray(X, float).reshape(-1, N_CANALES, N_PUNTOS)
        return (X - self.mu_) / self.sd_

    def fit(self, X, y):
        rng = np.random.default_rng(self.semilla)
        X = np.asarray(X, float).reshape(-1, N_CANALES, N_PUNTOS)
        self.mu_ = X.mean((0, 2), keepdims=True)
        self.sd_ = X.std((0, 2), keepdims=True) + 1e-9
        X = (X - self.mu_) / self.sd_
        y = np.asarray(y, float) * 1e3                      # ms
        self.red_ = self._construir(rng)
        ps = self.red_.params()
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        n = len(X)
        for _ in range(self.epocas):
            orden = rng.permutation(n)
            for s in range(0, n, self.lote):
                idx = orden[s:s + self.lote]
                for p in ps:
                    p.g[...] = 0.0
                out = self.red_.forward(X[idx])[:, 0]
                r = out - y[idx]
                g = np.where(np.abs(r) <= self.delta_huber, r, self.delta_huber * np.sign(r)) / len(idx)
                self.red_.backward(g[:, None])
                t += 1
                for p in ps:
                    p.m = b1 * p.m + (1 - b1) * p.g
                    p.s = b2 * p.s + (1 - b2) * p.g ** 2
                    p.v -= self.tasa * (p.m / (1 - b1 ** t)) / (np.sqrt(p.s / (1 - b2 ** t)) + eps)
        return self

    def predict(self, X):
        out = []
        X = self._x(X)
        for s in range(0, len(X), 1024):
            out.append(self.red_.forward(X[s:s + 1024])[:, 0])
        return np.concatenate(out) / 1e3                    # s


class CNN1D(_RedBase):
    def _construir(self, rng):
        return Secuencia([Conv1D(N_CANALES, 16, 7, 1, False, rng), ReLU(), Conv1D(16, 16, 5, 1, False, rng), ReLU(),
                          Flatten(), Dense(16 * N_PUNTOS, 32, rng), ReLU(), Dense(32, 1, rng)])


class TCN(_RedBase):
    def _construir(self, rng):
        return Secuencia([BloqueResidual(N_CANALES, 16, 3, 1, rng), BloqueResidual(16, 16, 3, 2, rng),
                          BloqueResidual(16, 16, 3, 4, rng), Flatten(), Dense(16 * N_PUNTOS, 1, rng)])

"""DiffWave condicionado para generar pulsos acústicos."""
import copy
import math
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAY_TORCH = True
except ImportError:
    HAY_TORCH = False

CAMPANAS = ['historico', 'mayo', 'julio', 'junio24', 'febrero26']
BETA_TRAIN = np.linspace(1e-4, 0.05, 50)
BETA_INFER = np.array([1e-4, 1e-3, 1e-2, 5e-2, 2e-1, 5e-1])
EMA = 0.999
PRE_S, FS_GEN = 0.04, 12000.0

CONFIG = {
    'cpu': dict(canales=32, capas=10, ciclo=10, pasos=20000, lote=16, lr=2e-4),
    'gpu': dict(canales=64, capas=20, ciclo=10, pasos=30000, lote=32, lr=2e-4),
    'humo': dict(canales=8, capas=4, ciclo=4, pasos=20, lote=4, lr=2e-4),   # solo para comprobar que corre
}


def dispositivo():
    return 'cuda' if HAY_TORCH and torch.cuda.is_available() else 'cpu'


def condicion(campanas, distancias_m):
    """Vector de condición (N, len(CAMPANAS) + 1): one-hot de campaña + log10(r / 100 m)."""
    c = np.zeros((len(campanas), len(CAMPANAS) + 1), np.float32)
    for k, (camp, r) in enumerate(zip(campanas, distancias_m)):
        c[k, CAMPANAS.index(camp)] = 1.0
        c[k, -1] = np.log10(max(float(r), 1.0) / 100.0)
    return c


if HAY_TORCH:
    def _incrustacion_paso(t, dim=128):
        """Incrustación sinusoidal del paso de difusión (admite pasos fraccionarios, para la generación rápida)."""
        mitad = dim // 2
        f = torch.exp(-math.log(10000.0) * torch.arange(mitad, device=t.device) / (mitad - 1))
        a = t.float()[:, None] * f[None] * 10.0          # 10x: los pasos van de 0 a 49
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)

    class _CapaResidual(nn.Module):
        def __init__(self, C, dilatacion, d_emb=512):
            super().__init__()
            self.conv = nn.Conv1d(C, 2 * C, 3, padding=dilatacion, dilation=dilatacion)
            self.emb = nn.Linear(d_emb, C)
            self.salida = nn.Conv1d(C, 2 * C, 1)
            nn.init.kaiming_normal_(self.conv.weight)
            nn.init.kaiming_normal_(self.salida.weight)

        def forward(self, x, e):
            y = self.conv(x + self.emb(e)[:, :, None])
            a, b = y.chunk(2, dim=1)
            y = self.salida(torch.tanh(a) * torch.sigmoid(b))
            res, salto = y.chunk(2, dim=1)
            return (x + res) / math.sqrt(2.0), salto

    class DiffWave(nn.Module):
        def __init__(self, canales=32, capas=10, ciclo=10, d_cond=len(CAMPANAS) + 1, **_):
            super().__init__()
            self.entrada = nn.Conv1d(1, canales, 1)
            self.mlp_paso = nn.Sequential(nn.Linear(128, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU())
            self.mlp_cond = nn.Sequential(nn.Linear(d_cond, 512), nn.SiLU(), nn.Linear(512, 512))
            self.capas = nn.ModuleList([_CapaResidual(canales, 2 ** (i % ciclo)) for i in range(capas)])
            self.salto = nn.Conv1d(canales, canales, 1)
            self.final = nn.Conv1d(canales, 1, 1)
            nn.init.zeros_(self.final.weight)
            nn.init.zeros_(self.final.bias)

        def forward(self, x, t, c):
            h = F.relu(self.entrada(x[:, None, :]))
            e = self.mlp_paso(_incrustacion_paso(t)) + self.mlp_cond(c)
            salto = 0.0
            for capa in self.capas:
                h, s = capa(h, e)
                salto = salto + s
            h = F.relu(self.salto(salto / math.sqrt(len(self.capas))))
            return self.final(h)[:, 0, :]


def entrenar(X, C, config='cpu', semilla=0, verbose=True, cada=500, inicial=None, pasos=None):
    """Entrena DiffWave con las ventanas X (N, L) normalizadas a pico 1 y sus condiciones C (N, 4)."""
    if not HAY_TORCH:
        raise ImportError('DiffWave necesita PyTorch: pip install torch')
    cfg = dict(CONFIG[config]) if isinstance(config, str) else dict(config)
    if inicial is not None:
        cfg.update({k: inicial.cfg_[k] for k in ('canales', 'capas', 'ciclo')})
    n_pasos = pasos or cfg['pasos']
    torch.manual_seed(semilla)
    rng = np.random.default_rng(semilla)
    dev = dispositivo()
    modelo = DiffWave(**cfg).to(dev)
    if inicial is not None:
        modelo.load_state_dict(inicial.state_dict())
    ema = copy.deepcopy(modelo).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.Adam(modelo.parameters(), lr=cfg['lr'])
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    Ct = torch.tensor(C, dtype=torch.float32, device=dev)
    abar = torch.tensor(np.cumprod(1 - BETA_TRAIN), dtype=torch.float32, device=dev)
    hist, t0 = [], time.time()
    modelo.train()
    for paso in range(n_pasos):
        idx = torch.as_tensor(rng.integers(0, len(Xt), cfg['lote']), device=dev)
        x0, c = Xt[idx], Ct[idx]
        t = torch.randint(0, len(BETA_TRAIN), (len(idx),), device=dev)
        ruido = torch.randn_like(x0)
        a = abar[t][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * ruido
        perdida = F.l1_loss(modelo(xt, t, c), ruido)
        opt.zero_grad()
        perdida.backward()
        nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), modelo.parameters()):
                pe.mul_(EMA).add_(pm.detach(), alpha=1 - EMA)
        hist.append(float(perdida))
        if verbose and (paso + 1) % cada == 0:
            print(f'  paso {paso + 1}/{n_pasos} · pérdida {np.mean(hist[-cada:]):.4f} · {time.time() - t0:.0f} s')
    cfg['pasos_totales'] = n_pasos + (inicial.cfg_.get('pasos_totales', inicial.cfg_['pasos']) if inicial is not None else 0)
    ema.cfg_ = cfg
    return ema, np.array(hist)


def _pasos_inferencia():
    """Pasos fraccionarios del entrenamiento equivalentes a cada paso de la tabla rápida (algoritmo del artículo)."""
    ta = np.cumprod(1 - BETA_TRAIN)
    a = np.cumprod(1 - BETA_INFER)
    T = []
    for s in range(len(BETA_INFER)):
        for t in range(len(BETA_TRAIN) - 1):
            if ta[t + 1] <= a[s] <= ta[t]:
                tw = (ta[t] ** 0.5 - a[s] ** 0.5) / (ta[t] ** 0.5 - ta[t + 1] ** 0.5)
                T.append(t + tw)
                break
        else:
            T.append(float(len(BETA_TRAIN) - 1))
    return np.array(T, np.float32)


def _limpiar(x):
    """Quita el nivel medio de antes de la llegada y normaliza a pico 1, como las ventanas reales."""
    n0 = int(PRE_S * FS_GEN)
    x = x - x[:, :n0].mean(axis=1, keepdims=True)
    return x / (np.abs(x).max(axis=1, keepdims=True) + 1e-12)


def generar(modelo, C, L, semilla=0, lote=256, modo='completo'):
    """Genera len(C) ventanas de longitud L con las condiciones C (N, 4)."""
    if not HAY_TORCH:
        raise ImportError('DiffWave necesita PyTorch: pip install torch')
    dev = next(modelo.parameters()).device
    if modo == 'completo':
        beta, T = BETA_TRAIN, np.arange(len(BETA_TRAIN), dtype=np.float32)
    else:
        beta, T = BETA_INFER, _pasos_inferencia()
    alpha = 1 - beta
    abar = np.cumprod(alpha)
    g = torch.Generator(device=dev).manual_seed(int(semilla))
    out = []
    with torch.no_grad():
        for k in range(0, len(C), lote):
            c = torch.tensor(C[k:k + lote], dtype=torch.float32, device=dev)
            x = torch.randn(len(c), L, generator=g, device=dev)
            for n in range(len(beta) - 1, -1, -1):
                t = torch.full((len(c),), float(T[n]), device=dev)
                eps = modelo(x, t, c)
                x = (x - beta[n] / math.sqrt(1 - abar[n]) * eps) / math.sqrt(alpha[n])
                if n > 0:
                    sigma = math.sqrt((1 - abar[n - 1]) / (1 - abar[n]) * beta[n])
                    x = x + sigma * torch.randn(x.shape, generator=g, device=dev)
                x = x.clamp(-1.0, 1.0)
            out.append(x.cpu().numpy())
    return _limpiar(np.concatenate(out))


def guardar(modelo, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'cfg': modelo.cfg_, 'pesos': modelo.state_dict()}, ruta)


def cargar(ruta):
    d = torch.load(ruta, map_location=dispositivo())
    m = DiffWave(**d['cfg']).to(dispositivo())
    m.load_state_dict(d['pesos'])
    m.eval()
    m.cfg_ = d['cfg']
    return m

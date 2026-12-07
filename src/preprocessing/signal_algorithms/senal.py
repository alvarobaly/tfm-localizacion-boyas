"""Operaciones básicas de señal para los experimentos del TFM: prefiltrado, envolvente y espectro del fondo."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

BANDA_PREFILTRO_HZ = (20.0, 0.45)      # (Hz, fracción de fs)
SUAVIZADO_ENVOLVENTE_S = 0.001


def limpiar(x):
    """Quita los NaN de relleno del final y el nivel medio."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return x - x.mean() if x.size else x


def prefiltrar(x, fs, banda=BANDA_PREFILTRO_HZ):
    """Pasa-banda de fase cero 20 Hz - 0,45 fs (Butterworth de orden 4)."""
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    y = np.zeros_like(x)
    if ok.sum() < 64:
        return y
    sos = butter(4, [banda[0], banda[1] * fs], btype='bandpass', fs=fs, output='sos')
    y[ok] = sosfiltfilt(sos, x[ok] - x[ok].mean())
    return y


def pasabanda(x, fs, f1, f2, orden=4):
    sos = butter(orden, [f1, min(f2, 0.49 * fs)], btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def envolvente(x, fs, suavizado_s=SUAVIZADO_ENVOLVENTE_S):
    """Envolvente analítica (módulo de la transformada de Hilbert) suavizada con media móvil."""
    e = np.abs(hilbert(np.nan_to_num(np.asarray(x, dtype=np.float64))))
    n = max(1, int(round(suavizado_s * fs)))
    return uniform_filter1d(e, n) if n > 1 else e


def snr_db(x, fs, t_llegada, pre_s=0.2):
    """Relación pico / fondo (dB) usando el tramo anterior a la llegada como fondo."""
    e = envolvente(x, fs)
    i = int(t_llegada * fs)
    fondo = e[max(0, i - int(pre_s * fs)):max(1, i - int(0.01 * fs))]
    return float(20 * np.log10(e[i:].max() / (np.median(fondo) + 1e-12))) if fondo.size else np.nan

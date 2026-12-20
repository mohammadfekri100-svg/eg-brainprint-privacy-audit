"""nMSE-matched noise control. Memory-safe: float32, chunked, no full-size float64 copies."""
import numpy as np


def _bandlimit(noise, fs, lo, hi):
    F = np.fft.rfft(noise, axis=-1)
    f = np.fft.rfftfreq(noise.shape[-1], d=1.0 / fs)
    F[..., (f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, n=noise.shape[-1], axis=-1).astype(np.float32)


def match_noise_nmse(X, target_nmse, seed, mode="band", fs=160.0, band=(1.0, 40.0), chunk=256):
    """Return (X_noisy float32, realized per-trial nMSE).
    nMSE_i = mean(noise_i^2) / mean(X_i^2)  (noise is rescaled per trial to hit target exactly).
    mode='white': white noise up to Nyquist | mode='band': noise restricted to `band` Hz."""
    N = len(X)
    target = np.broadcast_to(np.asarray(target_nmse, dtype=np.float64), (N,))
    rng = np.random.default_rng(seed)
    out = np.empty(X.shape, dtype=np.float32)
    realized = np.empty(N, dtype=np.float64)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        x = X[a:b].astype(np.float32, copy=False)
        n = rng.standard_normal(x.shape, dtype=np.float32)
        if mode == "band":
            n = _bandlimit(n, fs, *band)
        p_sig = (x.astype(np.float64) ** 2).mean(axis=(1, 2))
        p_noi = (n.astype(np.float64) ** 2).mean(axis=(1, 2))
        scale = np.sqrt(target[a:b] * p_sig / np.maximum(p_noi, 1e-20)).astype(np.float32)
        n *= scale[:, None, None]
        out[a:b] = x + n
        realized[a:b] = (n.astype(np.float64) ** 2).mean(axis=(1, 2)) / p_sig
    return out, realized


def match_gaussian_noise_nmse(X, target_nmse, seed=0, **kw):  # backward-compatible name
    return match_noise_nmse(X, target_nmse, seed, mode=kw.pop("mode", "white"), **kw)

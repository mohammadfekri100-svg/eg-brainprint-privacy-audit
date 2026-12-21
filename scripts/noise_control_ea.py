"""Matched-perturbation controls. Memory-safe: float32, chunked, no full-size float64 copies.
modes: 'band'  band-limited (1-40 Hz) Gaussian noise | 'white' white Gaussian noise | 'gain'  X*(1+sqrt(nMSE))
For all modes nMSE_i = mean((X_out-X_in)^2)/mean(X_in^2) per trial equals the target."""
import numpy as np


def _bandlimit(noise, fs, lo, hi):
    F = np.fft.rfft(noise, axis=-1)
    f = np.fft.rfftfreq(noise.shape[-1], d=1.0 / fs)
    F[..., (f < lo) | (f > hi)] = 0
    return np.fft.irfft(F, n=noise.shape[-1], axis=-1).astype(np.float32)


def match_noise_nmse(X, target_nmse, seed, mode="band", fs=160.0, band=(1.0, 40.0), chunk=256):
    N = len(X)
    target = np.broadcast_to(np.asarray(target_nmse, dtype=np.float64), (N,))
    rng = np.random.default_rng(seed)
    out = np.empty(X.shape, dtype=np.float32)
    realized = np.empty(N, dtype=np.float64)
    for lo_i in range(0, N, chunk):
        hi_i = min(lo_i + chunk, N)
        x = X[lo_i:hi_i].astype(np.float32, copy=False)
        if mode == "gain":
            g = (1.0 + np.sqrt(target[lo_i:hi_i])).astype(np.float32)
            out[lo_i:hi_i] = x * g[:, None, None]
            realized[lo_i:hi_i] = (g.astype(np.float64) - 1.0) ** 2
            continue
        n = rng.standard_normal(x.shape, dtype=np.float32)
        if mode == "band":
            n = _bandlimit(n, fs, *band)
        p_sig = (x.astype(np.float64) ** 2).mean(axis=(1, 2))
        p_noi = (n.astype(np.float64) ** 2).mean(axis=(1, 2))
        n *= np.sqrt(target[lo_i:hi_i] * p_sig / np.maximum(p_noi, 1e-20)).astype(np.float32)[:, None, None]
        out[lo_i:hi_i] = x + n
        realized[lo_i:hi_i] = (n.astype(np.float64) ** 2).mean(axis=(1, 2)) / p_sig
    return out, realized


def match_gaussian_noise_nmse(X, target_nmse, seed=0, **kw):  # backward-compatible name
    return match_noise_nmse(X, target_nmse, seed, mode=kw.pop("mode", "white"), **kw)

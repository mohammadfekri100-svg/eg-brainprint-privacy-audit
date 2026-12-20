import json
from pathlib import Path
import numpy as np

def match_gaussian_noise_nmse(X_ea: np.ndarray, target_nmse: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    sig_power = np.mean(X_ea ** 2, axis=(1, 2), keepdims=True)
    target_nmse = np.asarray(target_nmse, dtype=np.float64).reshape(-1, 1, 1)
    noise_std = np.sqrt(np.maximum(target_nmse * sig_power, 0.0))
    noise = rng.normal(loc=0.0, scale=1.0, size=X_ea.shape) * noise_std
    X_noisy = X_ea + noise
    realized_nmse = np.mean((X_noisy - X_ea) ** 2, axis=(1, 2)) / np.maximum(np.mean(X_ea ** 2, axis=(1, 2)), 1e-12)
    return X_noisy, realized_nmse

if __name__ == "__main__":
    X_demo = np.random.default_rng(0).normal(0, 1.05, size=(64, 22, 160))
    target = np.full(64, 4.04)
    X_noisy, nmse = match_gaussian_noise_nmse(X_demo, target, seed=42)
    out = {
        "target_nmse_mean": float(np.mean(target)),
        "realized_nmse_mean": float(np.mean(nmse)),
        "realized_std": float(np.std(X_noisy, ddof=1)),
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/noise_control_smoke.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

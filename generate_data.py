"""Generate data/hypercube.zarr — run once with `pixi run generate`."""
import numpy as np
import xarray as xr
from pathlib import Path


def make_dataset(rng: np.random.Generator) -> xr.Dataset:
    T, LP, SS, FD, FI = 20, 3, 3, 3, 3
    H, W, N_PTS = 32, 32, 60

    time         = np.arange(T)
    laser_power  = np.array([100.0, 200.0, 300.0])   # mW
    scan_speed   = np.array([1.0,   5.0,   10.0])    # mm/s
    focus_depth  = np.array([0.0,   0.5,   1.0])     # mm
    filter_id    = np.array([0,     1,     2])        # categorical

    # ── Broadcast indices for vectorised generation ──
    t_  = np.arange(T) [:, None, None, None, None]   # (T,1,1,1,1)
    li_ = np.arange(LP)[None, :, None, None, None]
    si_ = np.arange(SS)[None, None, :, None, None]
    fi_ = np.arange(FD)[None, None, None, :, None]
    fli_= np.arange(FI)[None, None, None, None, :]

    # ── Signal: damped cosine, params shift amplitude/decay/phase ──
    amp   = li_ + 1                                   # 1..3
    decay = 0.1 + 0.05 * si_
    freq  = 0.3 + 0.1  * fi_
    phase = fli_ * np.pi / 4
    signal = amp * np.exp(-decay * t_) * np.cos(2 * np.pi * freq * t_ / T + phase)
    signal += rng.normal(0, 0.05, signal.shape)
    signal = signal.astype(np.float32)

    # ── Spatial coords shared by image vars ──
    y_c = np.linspace(-1.0, 1.0, H)
    x_c = np.linspace(-1.0, 1.0, W)
    xx, yy = np.meshgrid(x_c, y_c)                   # (H, W)

    # Add broadcast axes for (T,LP,SS,FD,FI,H,W)
    t6_  = t_ [..., None, None]
    li6_ = li_[..., None, None]
    si6_ = si_[..., None, None]
    fi6_ = fi_[..., None, None]
    fli6_= fli_[..., None, None]
    xx_  = xx [None, None, None, None, None, :, :]   # (1,1,1,1,1,H,W)
    yy_  = yy [None, None, None, None, None, :, :]

    # ── Intensity map: Gaussian blob with time-varying centre ──
    cx    = 0.3 * np.cos(2 * np.pi * t6_ / T + fli6_ * 0.5)
    cy    = 0.3 * np.sin(2 * np.pi * t6_ / T + fi6_  * 0.3)
    sigma = 0.3 + 0.1 * (li6_ / max(LP - 1, 1)) + 0.05 * (si6_ / max(SS - 1, 1))
    imap  = np.exp(-((xx_ - cx) ** 2 + (yy_ - cy) ** 2) / (2 * sigma ** 2))
    imap += rng.normal(0, 0.02, imap.shape)
    intensity_map = np.clip(imap, 0, 1).astype(np.float32)

    # ── RGB map: three offset blobs, one per channel ──
    offsets = [(-0.3, 0.0), (0.0, 0.3), (0.3, -0.3)]   # (ox, oy) per channel
    rgb_map = np.zeros((T, LP, SS, FD, FI, H, W, 3), dtype=np.uint8)
    for ch, (ox, oy) in enumerate(offsets):
        cx_ch = ox * (1 + 0.2 * np.sin(2 * np.pi * t6_ / T + fli6_))
        cy_ch = oy * (1 + 0.2 * np.cos(2 * np.pi * t6_ / T + fi6_ * 0.3))
        sig_ch = 0.25 + 0.05 * (li6_ / max(LP - 1, 1))
        blob   = np.exp(-((xx_ - cx_ch) ** 2 + (yy_ - cy_ch) ** 2) / (2 * sig_ch ** 2))
        blob  += rng.normal(0, 0.01, blob.shape)
        rgb_map[..., ch] = (np.clip(blob, 0, 1) * 255).astype(np.uint8)

    # ── Pointcloud: cluster + outliers, centre animated with params ──
    pointcloud = np.zeros((T, LP, SS, FD, FI, N_PTS, 3), dtype=np.float32)
    for ti in range(T):
        for li in range(LP):
            for si in range(SS):
                for fi_i in range(FD):
                    for fli_i in range(FI):
                        centre = np.array([
                            0.3 * np.cos(2 * np.pi * ti / T + fli_i * 0.5),
                            0.3 * np.sin(2 * np.pi * ti / T + fi_i  * 0.3),
                            focus_depth[fi_i] - 0.5,
                        ])
                        spread = 0.15 + 0.05 * (li / max(LP - 1, 1))
                        pts = rng.normal(centre, spread, (N_PTS, 3))
                        n_out = max(1, N_PTS // 10)
                        pts[:n_out] = rng.uniform(-1, 1, (n_out, 3))
                        pointcloud[ti, li, si, fi_i, fli_i] = pts.astype(np.float32)

    return xr.Dataset(
        {
            "signal": (
                ["time", "laser_power", "scan_speed", "focus_depth", "filter_id"],
                signal,
            ),
            "intensity_map": (
                ["time", "laser_power", "scan_speed", "focus_depth", "filter_id", "y", "x"],
                intensity_map,
            ),
            "rgb_map": (
                ["time", "laser_power", "scan_speed", "focus_depth", "filter_id", "y", "x", "channel"],
                rgb_map,
            ),
            "pointcloud": (
                ["time", "laser_power", "scan_speed", "focus_depth", "filter_id", "pt_idx", "pt_coord"],
                pointcloud,
            ),
        },
        coords={
            "time":        time,
            "laser_power": laser_power,
            "scan_speed":  scan_speed,
            "focus_depth": focus_depth,
            "filter_id":   filter_id,
            "y":           y_c,
            "x":           x_c,
            "channel":     ["R", "G", "B"],
            "pt_idx":      np.arange(N_PTS),
            "pt_coord":    ["px", "py", "pz"],
        },
    )


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    ds = make_dataset(np.random.default_rng(42))
    ds.to_zarr("data/hypercube.zarr", mode="w")
    print(f"Saved data/hypercube.zarr\n{ds}")

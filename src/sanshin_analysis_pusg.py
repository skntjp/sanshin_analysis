import json
import math
import time
from types import SimpleNamespace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


if "__file__" in globals():
    SCRIPT_DIR = Path(__file__).resolve().parent
else:
    SCRIPT_DIR = Path.cwd().resolve()
DEFAULT_OUTPUT_DIR = SCRIPT_DIR

GPU_DEVICE_IDS = (0,)
DEVICES = tuple(f"cuda:{idx}" for idx in GPU_DEVICE_IDS)

RHO_AIR = 1.205
C_AIR = 343.0
K_AIR = RHO_AIR * C_AIR * C_AIR

NX = 500
NY = 500
NZ = 500
DX = 0.002
DY = 0.002
DZ = 0.002
COURANT = 0.85
SANSHIN_BOX_REFERENCE_COURANT = 0.99
SIM_TIME = 0.30

# 外周の吸収層: 分離型 PML (Berenger 1994 / Liu & Tao 1997). p = px + py + pz に分け, 各成分と u_i を
# その軸方向の sigma_i(x_i) だけで減衰させる. sigma = sigma_max (d / L)^PML_ORDER,
# sigma_max = -(PML_ORDER + 1) c ln(PML_R0) / (2 L)  (L = PML_WIDTH * dx, 外周は剛壁)
PML_WIDTH = 50          # 層の厚み [セル]
PML_ORDER = 3           # sigma 分布の次数
PML_R0 = 1e-6           # 垂直入射の理論反射率 (層を往復したときの振幅比)

# 膜サイズ (x: 横, y: 棹方向). dx = dy = 2 mm で膜は奇数セルに丸められる (build_geometry)
MEMBRANE_SIZE_X_M = 0.156
MEMBRANE_SIZE_Y_M = 0.162
BODY_DEPTH_M = 0.080
MEMBRANE_TENSION = 15000.0
BACK_TENSION_RATIO = 0.8
MEMBRANE_THICKNESS_M = 0.0006
MEMBRANE_DENSITY_VOL = 1150.0
MEMBRANE_DAMPING = 10.0
BACK_MEMBRANE_DAMPING = 10.0

BRIDGE_WIDTH_M = 0.016

# 胴側面の端の扱い
#   "infinite": 胴の厚み (z) 分の剛体スラブが xy 全域に広がる (無限バッフル)
#   "finite":   胴の周囲のみ厚さ SIDE_WALL_THICKNESS_M の完全剛体の側壁とし, その外側は空気 (有限バッフル)
# choices: "infinite", "finite"
BAFFLE_TYPE = "finite"
SIDE_WALL_THICKNESS_M = 20e-3

# 心 (棹が胴内部を貫通する部分). 全反射の剛体として扱う
# choices: True, False
ENABLE_SHIN = True
SHIN_X_M = 16e-3
SHIN_Z_M = 18e-3

# choices: "center", "real"
KOMA_POSITION = "real"

BRIDGE_FORCE_AMPLITUDE_N = 1.0
KOMA_FORCE_SCALE = 1000.0
SOUND_BRIDGE_FORCE_N = 1.0

# choices: "impulse", "sound"
INPUT_MODE = "impulse"

# choices: "delta", "ricker", "band_limited_noise", "hann_sine", band_limited_sinc"
#sincの有効幅 at least 2 / fl  [s]
IMPULSE_PROFILE = "band_limited_sinc"
IMPULSE_DISPLACEMENT_M = 0.001
IMPULSE_CENTER_FREQ_HZ = 463.899
IMPULSE_LOW_FREQ_HZ = 150.0
IMPULSE_HIGH_FREQ_HZ = 2000.0
IMPULSE_DELAY_SEC = 0.006
IMPULSE_DURATION_SEC = 0.060
IMPULSE_FADE_SEC = 0.004
IMPULSE_RANDOM_SEED = 1234

SOUND_FILE = SCRIPT_DIR.parent / "sound_source" / "GenSound1.txt"
SOUND_SAMPLE_RATE_HZ = 20000.0
SOUND_GAIN = 0.0005
# choices: True, False
SOUND_ONSET_DETECT = True
# 立ち上がり閾値 = 先頭 SOUND_ONSET_NOISE_SEC 秒 (無音区間とみなす) の RMS × SOUND_ONSET_NOISE_FACTOR
SOUND_ONSET_NOISE_SEC = 0.10
SOUND_ONSET_NOISE_FACTOR = 10.0
# 立ち上がり探索範囲 [s]. None でファイル全長
SOUND_ONSET_MAX_SEC = None
# 立ち上がりの何秒手前から切り出すか (矩形窓). 切り出し点はノイズレベルなので段差は無視できる
SOUND_ONSET_PREROLL_SEC = 0.005

NUM_FIELD_FRAMES = 8
NUM_MEMBRANE_FRAMES = 8
TARGET_RESOLUTION = 100
NUM_VOLUME_SAVES = 3700
# 3次元音圧ボリューム ({OUTPUT_STEM}.npy). 大容量 (現設定で約15 GB) かつ RAM にも溜め込む
# choices: True, False
SAVE_NPY = False
# 観測点の音圧波形 ({OUTPUT_STEM}_front_obs_pressure.npy / _back_obs_pressure.npy).
# 観測点はキルヒホッフ面積分面 (z- / z+ 面) 上の表膜/裏膜中心の真正面. 全ステップ・間引きなし (各約0.4 MB). SAVE_NPY とは独立
# choices: True, False
SAVE_OBS_NPY = True
# choices: True, False
SAVE_JSON = True
# choices: True, False
SAVE_NPZ = False
# choices: True, False
SAVE_PNG = True
ENERGY_INTERVAL = 500
# choices: True, False
ENABLE_COOLING_SLEEP = False
COOL_EVERY_STEPS = 5
COOL_SLEEP_SEC = 0.03
# choices: True, False
SAVE_FARFIELD_SURFACE = False
FARFIELD_SURFACE_HALF_EXTENT_M = 0.32
FARFIELD_SURFACE_STRIDE = 2
FARFIELD_SURFACE_SAVE_INTERVAL = 16

# 表膜/裏膜の変位 w(x, y, t) の時系列記録.
# 間引き後の記録レート fs = 1/(dt * MEMBRANE_HISTORY_SAVE_INTERVAL) で,
# 評価可能な上限は fs/2. 膜の空間解像度 (dx=2mm, 裏膜 c=sqrt(0.8T/sigma_s))
# から信用できるのは 6.5kHz 程度なので, interval=16 (fs=21.8kHz, Nyquist 10.9kHz)
# なら十分な余裕がある. farfield surface と同じ間引きなので時間軸も揃う.
# choices: True, False
SAVE_MEMBRANE_HISTORY = True
MEMBRANE_HISTORY_SAVE_INTERVAL = 16
MEMBRANE_HISTORY_STRIDE = 1
# True にすると interval 分を移動平均 (箱型窓) してから 1 フレーム書く (アンチエイリアス).
# 既定は False (単純間引き). solver は定数係数の線形時不変系なので入力に無い周波数は
# 生成されず, 加振波形は 10.9kHz 以上が -157dB (float32 の量子化床) まで落ちている.
# つまり折り返す元の成分が存在しないため, 平均化は 5kHz で -0.76dB の垂れを持ち込むだけ.
# choices: True, False
MEMBRANE_HISTORY_BOXCAR = False


def _compact_number(value: float) -> str:
    text = f"{value:.6g}"
    return text.replace(".", "p").replace("-", "m")


def _source_tag(input_mode: str) -> str:
    mode = str(input_mode).lower()
    if mode == "impulse":
        return "imp"
    if mode == "sound":
        return "sound"
    raise ValueError(f"unknown input mode for output naming: {input_mode}")


def _koma_tag(koma_position: str) -> str:
    pos = str(koma_position).lower()
    if pos in ("center", "real"):
        return pos
    raise ValueError(f"unknown koma position for output naming: {koma_position}")


def _tension_tag(tension_n_m: float) -> str | None:
    tension_kn = tension_n_m / 1000.0
    if abs(tension_kn - 15.0) < 1e-9:
        return None
    return f"t{_compact_number(tension_kn)}k"
def _back_tension_ratio_tag(back_tension_ratio: float) -> str | None:
    if abs(back_tension_ratio - 0.8) < 1e-9:
        return None
    return f"btr{_compact_number(back_tension_ratio)}"

def _thickness_tag(thickness_m: float) -> str | None:
    thickness_mm = thickness_m * 1000.0
    if abs(thickness_mm - 0.6) < 1e-9:
        return None
    return f"h{_compact_number(thickness_mm)}mm"


# 出力ファイル名の基準寸法 (2026-12-18 時点の値). これと違うときだけファイル名にタグを付ける
NAME_DEFAULT_MEMBRANE_SIZE_M = (0.156, 0.162)
NAME_DEFAULT_BODY_DEPTH_M = 0.080
NAME_DEFAULT_BRIDGE_WIDTH_M = 0.016
NAME_DEFAULT_SHIN_M = (16e-3, 18e-3)          # (x, z)
NAME_DEFAULT_BAFFLE_TYPE = "finite"
NAME_DEFAULT_SIDE_WALL_THICKNESS_M = 20e-3
NAME_DEFAULT_PML_WIDTH = 50                   # [セル]


def _same(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) < 1e-9


def _membrane_size_tag(membrane_size_m) -> str | None:
    sx, sy = membrane_size_m
    if _same(sx, NAME_DEFAULT_MEMBRANE_SIZE_M[0]) and _same(sy, NAME_DEFAULT_MEMBRANE_SIZE_M[1]):
        return None
    return f"mem{_compact_number(sx * 1000.0)}x{_compact_number(sy * 1000.0)}mm"


def _body_depth_tag(body_depth_m: float) -> str | None:
    if _same(body_depth_m, NAME_DEFAULT_BODY_DEPTH_M):
        return None
    return f"d{_compact_number(body_depth_m * 1000.0)}mm"


def _bridge_width_tag(bridge_width_m: float) -> str | None:
    if _same(bridge_width_m, NAME_DEFAULT_BRIDGE_WIDTH_M):
        return None
    return f"bw{_compact_number(bridge_width_m * 1000.0)}mm"


def _shin_tag(enable_shin: bool, shin_x_m: float, shin_z_m: float) -> str | None:
    if not enable_shin:
        return "noshin"
    if _same(shin_x_m, NAME_DEFAULT_SHIN_M[0]) and _same(shin_z_m, NAME_DEFAULT_SHIN_M[1]):
        return None
    return f"shin{_compact_number(shin_x_m * 1000.0)}x{_compact_number(shin_z_m * 1000.0)}mm"


def _baffle_tag(baffle_type: str, side_wall_thickness_m: float) -> str | None:
    kind = str(baffle_type).lower()
    if kind == "infinite":
        return "ib"
    if kind == "finite":
        if kind == NAME_DEFAULT_BAFFLE_TYPE and _same(side_wall_thickness_m, NAME_DEFAULT_SIDE_WALL_THICKNESS_M):
            return None
        return f"fb{_compact_number(side_wall_thickness_m * 1000.0)}mm"
    raise ValueError(f"unknown baffle type for output naming: {baffle_type}")


def _pml_tag(pml_width: int) -> str | None:
    if int(pml_width) == NAME_DEFAULT_PML_WIDTH:
        return None
    return f"pml{int(pml_width)}"


def _sim_time_tag(sim_time_sec: float) -> str | None:
    if abs(sim_time_sec - 0.3) < 1e-9:
        return None
    return f"s{_compact_number(sim_time_sec)}"


def build_output_stem(
    input_mode: str,
    tension_n_m: float,
    back_tension_ratio: float,
    thickness_m: float,
    koma_position: str,
    sim_time_sec: float,
    enable_shin: bool,
    shin_x_m: float,
    shin_z_m: float,
    membrane_size_m=NAME_DEFAULT_MEMBRANE_SIZE_M,
    baffle_type: str = NAME_DEFAULT_BAFFLE_TYPE,
    side_wall_thickness_m: float = NAME_DEFAULT_SIDE_WALL_THICKNESS_M,
    body_depth_m: float = NAME_DEFAULT_BODY_DEPTH_M,
    bridge_width_m: float = NAME_DEFAULT_BRIDGE_WIDTH_M,
    pml_width: int = NAME_DEFAULT_PML_WIDTH,
) -> str:
    parts = ["sanshin_force", _source_tag(input_mode)]
    for tag in (
        _tension_tag(tension_n_m),
        _back_tension_ratio_tag(back_tension_ratio),
        _thickness_tag(thickness_m),
        _membrane_size_tag(membrane_size_m),
        _body_depth_tag(body_depth_m),
        _bridge_width_tag(bridge_width_m),
        _koma_tag(koma_position),
        _shin_tag(enable_shin, shin_x_m, shin_z_m),
        _baffle_tag(baffle_type, side_wall_thickness_m),
        _pml_tag(pml_width),
        _sim_time_tag(sim_time_sec),
    ):
        if tag:
            parts.append(tag)
    return "_".join(parts)


OUTPUT_STEM = build_output_stem(
    input_mode=INPUT_MODE,
    tension_n_m=MEMBRANE_TENSION,
    back_tension_ratio=BACK_TENSION_RATIO,
    thickness_m=MEMBRANE_THICKNESS_M,
    koma_position=KOMA_POSITION,
    sim_time_sec=SIM_TIME,
    enable_shin=ENABLE_SHIN,
    membrane_size_m=(MEMBRANE_SIZE_X_M, MEMBRANE_SIZE_Y_M),
    shin_x_m=SHIN_X_M,
    shin_z_m=SHIN_Z_M,
    baffle_type=BAFFLE_TYPE,
    side_wall_thickness_m=SIDE_WALL_THICKNESS_M,
    body_depth_m=BODY_DEPTH_M,
    bridge_width_m=BRIDGE_WIDTH_M,
    pml_width=PML_WIDTH,
)
OUTPUT_NPY = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}.npy"
OUTPUT_JSON_PATH = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}_summary.json"
OUTPUT_PNG_PATH = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}_diagnostics.png"
OUTPUT_FARFIELD_SURFACE = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}_farfield_surface.json"
OUTPUT_MEMBRANE_HISTORY = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}_membrane_history.json"
RUN_NAME = OUTPUT_STEM

SEAM_REL_WARM = 0.02

METRIC_KEYS = (
    "peak_front_obs_pressure_pa",
    "peak_back_obs_pressure_pa",
    "peak_front_center_w_m",
    "peak_back_center_w_m",
    "peak_front_jump_pa",
    "peak_back_jump_pa",
)

HISTORY_COMPARE_KEYS = (
    "front_obs_pressure",
    "back_obs_pressure",
    "front_center_w",
    "back_center_w",
    "front_jump",
    "back_jump",
)


def spectrum_peak(signal: np.ndarray, dt: float, min_hz: float = 20.0):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.size < 8:
        return None
    peak = float(np.max(np.abs(signal)))
    if peak == 0.0:
        return None
    window = np.hanning(signal.size)
    freq = np.fft.rfftfreq(signal.size, dt)
    spec = np.abs(np.fft.rfft((signal - signal.mean()) * window))
    valid = freq >= min_hz
    if not np.any(valid):
        return None
    idxs = np.flatnonzero(valid)
    idx = int(idxs[np.argmax(spec[valid])])
    return {"frequency_hz": float(freq[idx]), "amplitude": float(spec[idx])}


def peak_value(signal: np.ndarray, t_axis: np.ndarray):
    signal = np.asarray(signal, dtype=np.float64)
    if signal.size == 0:
        return None
    idx = int(np.argmax(np.abs(signal)))
    return {"time_sec": float(t_axis[idx]), "value": float(signal[idx])}


def window_signal_stats(signal: np.ndarray, t_axis: np.ndarray, dt: float, start_sec: float, end_sec=None):
    signal = np.asarray(signal, dtype=np.float64)
    t_axis = np.asarray(t_axis, dtype=np.float64)
    if end_sec is None:
        mask = t_axis >= start_sec
    else:
        mask = (t_axis >= start_sec) & (t_axis < end_sec)
    if not np.any(mask):
        return {
            "start_sec": float(start_sec),
            "end_sec": None if end_sec is None else float(end_sec),
            "samples": 0,
            "peak_abs": None,
            "rms": None,
            "peak_time": None,
            "spectrum_peak": None,
            "peak_abs_over_global_peak": None,
        }
    seg = signal[mask]
    seg_t = t_axis[mask]
    return {
        "start_sec": float(start_sec),
        "end_sec": None if end_sec is None else float(end_sec),
        "samples": int(seg.size),
        "peak_abs": float(np.max(np.abs(seg))),
        "rms": float(np.sqrt(np.mean(seg * seg))),
        "peak_time": peak_value(seg, seg_t),
        "spectrum_peak": spectrum_peak(seg, dt),
    }


def post_drive_analysis(histories: dict, t_axis: np.ndarray, dt: float) -> dict:
    drive = np.asarray(histories["drive"], dtype=np.float64)
    active = np.flatnonzero(np.abs(drive) > 1e-15)
    if active.size:
        drive_start = float(t_axis[int(active[0])])
        drive_end = float(t_axis[int(active[-1])] + dt)
    else:
        drive_start = None
        drive_end = 0.0

    end_time = float(t_axis[-1] + dt) if t_axis.size else 0.0
    windows = [
        ("post_drive_all", drive_end, None),
        ("post_066_100ms", 0.066, 0.100),
        ("post_100_150ms", 0.100, 0.150),
        ("post_150_200ms", 0.150, 0.200),
    ]
    signals = ["front_obs_pressure", "back_obs_pressure", "front_center_w", "back_center_w", "front_jump", "back_jump"]
    result = {
        "drive_start_sec": drive_start,
        "drive_end_sec": drive_end,
        "sim_end_sec": end_time,
        "signals": {},
    }
    for signal_name in signals:
        signal = np.asarray(histories[signal_name], dtype=np.float64)
        global_peak = float(np.max(np.abs(signal))) if signal.size else 0.0
        per_window = {}
        for window_name, start_sec, end_sec in windows:
            stats = window_signal_stats(signal, t_axis, dt, start_sec, end_sec)
            peak_abs = stats["peak_abs"]
            stats["peak_abs_over_global_peak"] = (
                None if peak_abs is None or global_peak == 0.0 else float(peak_abs / global_peak)
            )
            per_window[window_name] = stats
        result["signals"][signal_name] = {
            "global_peak_abs": global_peak,
            "windows": per_window,
        }
    return result


# 吸収層の係数の並び (update_velocity / update_pressure の ab 引数)
ABSORBER_KEYS = ("a_ux", "b_ux", "a_uy", "b_uy", "a_uz", "b_uz", "a_px", "b_px", "a_py", "b_py", "a_pz", "b_pz")


def pml_sigma_1d(n: int, width: int, d: float, order: float, r0: float, c: float, faces: bool) -> np.ndarray:
    """1 軸分の PML 減衰率 sigma [1/s]. faces=False: セル中心 (p, n 点), True: 面 (u, n+1 点, 位置 i-0.5).
    層の内側の境界は面 width と面 n-width. そこからの深さ dep [セル] で sigma = sigma_max (dep/width)^order."""
    x = (np.arange(n + 1, dtype=np.float64) - 0.5) if faces else np.arange(n, dtype=np.float64)
    if width <= 0:
        return np.zeros_like(x)
    lo = (width - 0.5) - x
    hi = x - (n - width - 0.5)
    dep = np.clip(np.maximum(lo, hi), 0.0, float(width))
    sigma_max = -(order + 1.0) * c * math.log(r0) / (2.0 * width * d)
    return sigma_max * (dep / width) ** order


def build_pml(shape, width, spacing, dt, c, order=3.0, r0=1e-6, device="cpu"):
    """PML の係数 (ABSORBER_KEYS の順の tuple) と説明 dict を返す.
    u_new = a_u * u - b_u * (dt/rho) grad p,   p_i_new = a_p * p_i - b_p * K dt d(u_i)/dx_i,   p = sum p_i.
    a = (1 - sigma dt/2)/(1 + sigma dt/2), b = 1/(1 + sigma dt/2) の 1 次元分布 (ブロードキャスト)."""
    out = []
    sig_max = []
    for axis, (n, d) in enumerate(zip(shape, spacing)):
        view = [1, 1, 1]
        pair = {}
        for faces in (True, False):
            sig = pml_sigma_1d(n, width, d, order, r0, c, faces)
            a = (1.0 - 0.5 * sig * dt) / (1.0 + 0.5 * sig * dt)
            b = 1.0 / (1.0 + 0.5 * sig * dt)
            view[axis] = sig.size
            pair[faces] = tuple(torch.from_numpy(v.astype(np.float32)).reshape(view).to(device) for v in (a, b))
        out.append(pair)
        sig_max.append(float(pml_sigma_1d(n, width, d, order, r0, c, True).max()))
    ab = (*out[0][True], *out[1][True], *out[2][True], *out[0][False], *out[1][False], *out[2][False])
    info = {"type": "pml", "width_cells": int(width), "order": float(order), "r0": float(r0),
            "sigma_max_per_s": sig_max, "sigma_max_dt": [v * dt for v in sig_max]}
    return ab, info


def update_velocity(p, ux, uy, uz, ab, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float,
                    dt: float, rho_air: float):
    """空気の粒子速度の更新 (吸収層込み). 外周の面は剛壁 (u = 0)."""
    a_ux, b_ux, a_uy, b_uy, a_uz, b_uz = ab[:6]
    ux[1:nx, :, :] = a_ux[1:nx] * ux[1:nx, :, :] - b_ux[1:nx] * ((dt / (rho_air * dx)) * (p[1:, :, :] - p[:-1, :, :]))
    uy[:, 1:ny, :] = a_uy[:, 1:ny] * uy[:, 1:ny, :] - b_uy[:, 1:ny] * ((dt / (rho_air * dy)) * (p[:, 1:, :] - p[:, :-1, :]))
    uz[:, :, 1:nz] = a_uz[:, :, 1:nz] * uz[:, :, 1:nz] - b_uz[:, :, 1:nz] * ((dt / (rho_air * dz)) * (p[:, :, 1:] - p[:, :, :-1]))
    ux[0, :, :] = 0.0; ux[nx, :, :] = 0.0
    uy[:, 0, :] = 0.0; uy[:, ny, :] = 0.0
    uz[:, :, 0] = 0.0; uz[:, :, nz] = 0.0


def update_pressure(p, px, py, pz, ux, uy, uz, ab, air, dx: float, dy: float, dz: float, dt: float, k_air: float):
    """音圧の更新 (吸収層込み). p = (px + py + pz) * air. 吸収層の外では a = b = 1 なので通常の更新と同じ."""
    a_px, b_px, a_py, b_py, a_pz, b_pz = ab[6:]
    px.mul_(a_px).sub_(b_px * ((k_air * dt / dx) * (ux[1:, :, :] - ux[:-1, :, :])))
    py.mul_(a_py).sub_(b_py * ((k_air * dt / dy) * (uy[:, 1:, :] - uy[:, :-1, :])))
    pz.mul_(a_pz).sub_(b_pz * ((k_air * dt / dz) * (uz[:, :, 1:] - uz[:, :, :-1])))
    if air is None:
        p.copy_(px + py + pz)
    else:
        p.copy_((px + py + pz) * air)


def centered_patch(total_cells: int, patch_cells: int):
    start = (total_cells - patch_cells) // 2
    end = start + patch_cells
    if start < 2 or end > total_cells - 2:
        raise ValueError("patch is too large for the grid")
    return start, end


def centered_span(lo: int, hi: int, cells: int):
    cells = max(1, int(cells))
    if cells > hi - lo:
        raise ValueError("span is too large for the available region")
    start = lo + (hi - lo - cells) // 2
    return start, start + cells


def farfield_surface_z_bounds(z_front_face: int, body_depth_m: float, dx: float, dz: float):
    """キルヒホッフ面積分面の z- / z+ 面のセル番号 (build_farfield_surface_layout と共通)."""
    half_cells = int(round(FARFIELD_SURFACE_HALF_EXTENT_M / dx))
    cz = int(round(int(z_front_face) + 0.5 * float(body_depth_m) / dz))
    return cz - half_cells, cz + half_cells


def build_geometry(
    nx, ny, nz, dx, dy, dz, membrane_size_m, body_depth_m, koma_position="center",
    enable_shin=False, shin_x_m=0.0, shin_z_m=0.0,
    baffle_type="infinite", side_wall_thickness_m=0.0,
):
    # membrane_size_m: (x, y) [m] (スカラーなら正方形)
    size_x_m, size_y_m = (membrane_size_m, membrane_size_m) if np.isscalar(membrane_size_m) else membrane_size_m
    mem_cells_x = max(5, int(round(size_x_m / dx)))
    mem_cells_y = max(5, int(round(size_y_m / dy)))
    if mem_cells_x % 2 == 0:
        mem_cells_x += 1
    if mem_cells_y % 2 == 0:
        mem_cells_y += 1

    mx0, mx1 = centered_patch(nx, mem_cells_x)
    my0, my1 = centered_patch(ny, mem_cells_y)

    depth_cells = max(2, int(round(body_depth_m / dz)))

    z_front_face = nz // 2
    z_back_face = z_front_face + depth_cells
    if z_back_face >= nz - 2:
        raise ValueError("body depth is too large for the current nz")

    cavity_mask = np.zeros((nx, ny, nz), dtype=bool)
    cavity_mask[mx0:mx1, my0:my1, z_front_face:z_back_face] = True

    # 心: 胴内部を y 方向に貫通する剛体の直方体. x/z は胴内部の中央に配置する.
    # cavity から取り除くことで下の solid_mask に入り, 面速度が 0 になって全反射になる.
    shin = None
    if enable_shin:
        shin_x0, shin_x1 = centered_span(mx0, mx1, round(shin_x_m / dx))
        shin_z0, shin_z1 = centered_span(z_front_face, z_back_face, round(shin_z_m / dz))
        if shin_z0 <= z_front_face or shin_z1 >= z_back_face:
            raise ValueError("shin touches a membrane face; reduce shin_z_m or increase body_depth_m")
        cavity_mask[shin_x0:shin_x1, my0:my1, shin_z0:shin_z1] = False
        shin = {
            "x": [int(shin_x0), int(shin_x1)],
            "y": [int(my0), int(my1)],
            "z": [int(shin_z0), int(shin_z1)],
            "size_m": [
                float((shin_x1 - shin_x0) * dx),
                float((my1 - my0) * dy),
                float((shin_z1 - shin_z0) * dz),
            ],
        }

    solid_mask = np.zeros((nx, ny, nz), dtype=bool)
    baffle_type = str(baffle_type).lower()
    side_wall = None
    if baffle_type == "infinite":
        solid_mask[:, :, z_front_face:z_back_face] = True
    elif baffle_type == "finite":
        # 胴の周囲だけを完全剛体の側壁とする. 壁セルは air_mask 外になるので
        # 壁に接する面の粒子速度は 0 (全反射) になり, 壁の外側は空気として音が回り込む.
        wall_x = max(1, int(round(side_wall_thickness_m / dx)))
        wall_y = max(1, int(round(side_wall_thickness_m / dy)))
        wx0, wx1 = mx0 - wall_x, mx1 + wall_x
        wy0, wy1 = my0 - wall_y, my1 + wall_y
        if wx0 < 2 or wx1 > nx - 2 or wy0 < 2 or wy1 > ny - 2:
            raise ValueError("side wall is too thick for the grid")
        solid_mask[wx0:wx1, wy0:wy1, z_front_face:z_back_face] = True
        side_wall = {
            "x": [int(wx0), int(wx1)],
            "y": [int(wy0), int(wy1)],
            "z": [int(z_front_face), int(z_back_face)],
            "thickness_m": [float(wall_x * dx), float(wall_y * dy)],
        }
    else:
        raise ValueError(f"unknown baffle type: {baffle_type}")
    solid_mask[cavity_mask] = False

    air_mask = ~solid_mask

    # 観測点: x, y は皮の中心, z はキルヒホッフ面積分面の z- 面 (表膜側) / z+ 面 (裏膜側).
    obs_x = mx0 + mem_cells_x // 2
    obs_y = my0 + mem_cells_y // 2
    front_obs_z, back_obs_z = farfield_surface_z_bounds(z_front_face, body_depth_m, dx, dz)
    if front_obs_z <= 1 or back_obs_z >= nz - 1:
        raise ValueError("observation point would leave the domain")

    bridge_half_width = max(0, int(round((BRIDGE_WIDTH_M / 2.0) / dx)))
    bridge_x_local = mem_cells_x // 2
    bridge_x_l = bridge_x_local - bridge_half_width
    bridge_x_r = bridge_x_local + bridge_half_width

    if str(koma_position) == "real":
        bridge_y_local = round((mem_cells_y - 1) * 2.0 / 3.0)
    else:
        bridge_y_local = mem_cells_y // 2

    return {
        "mx0": mx0,
        "mx1": mx1,
        "my0": my0,
        "my1": my1,
        "mem_cells_x": mem_cells_x,
        "mem_cells_y": mem_cells_y,
        "z_front_face": z_front_face,
        "z_back_face": z_back_face,
        "depth_cells": depth_cells,
        "air_mask": air_mask,
        "solid_mask": solid_mask,
        "cavity_mask": cavity_mask,
        "obs_x": obs_x,
        "obs_y": obs_y,
        "front_obs_z": front_obs_z,
        "back_obs_z": back_obs_z,
        "bridge_x_l": bridge_x_l,
        "bridge_x_r": bridge_x_r,
        "bridge_y_local": bridge_y_local,
        "shin": shin,
        "baffle_type": baffle_type,
        "side_wall": side_wall,
    }


def make_face_masks(air_mask: np.ndarray):
    ux_mask = np.zeros((air_mask.shape[0] + 1, air_mask.shape[1], air_mask.shape[2]), dtype=bool)
    uy_mask = np.zeros((air_mask.shape[0], air_mask.shape[1] + 1, air_mask.shape[2]), dtype=bool)
    uz_mask = np.zeros((air_mask.shape[0], air_mask.shape[1], air_mask.shape[2] + 1), dtype=bool)

    ux_mask[1:-1, :, :] = air_mask[:-1, :, :] & air_mask[1:, :, :]
    uy_mask[:, 1:-1, :] = air_mask[:, :-1, :] & air_mask[:, 1:, :]
    uz_mask[:, :, 1:-1] = air_mask[:, :, :-1] & air_mask[:, :, 1:]
    return ux_mask, uy_mask, uz_mask


def membrane_laplacian_torch(w: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    lap = torch.zeros_like(w)
    lap[1:-1, 1:-1] = (
        (w[2:, 1:-1] - 2.0 * w[1:-1, 1:-1] + w[:-2, 1:-1]) / (dx * dx)
        + (w[1:-1, 2:] - 2.0 * w[1:-1, 1:-1] + w[1:-1, :-2]) / (dy * dy)
    )
    return lap


def membrane_potential_energy_torch(w: torch.Tensor, tension: float, dx: float, dy: float) -> torch.Tensor:
    grad_x = torch.diff(w, dim=0) / dx
    grad_y = torch.diff(w, dim=1) / dy
    return 0.5 * float(tension) * (torch.sum(grad_x * grad_x) + torch.sum(grad_y * grad_y)) * dx * dy


def load_sound_drive(args, nt: int, dt: float):
    path = Path(args.sound_file)
    if not path.exists():
        raise FileNotFoundError(f"sound file not found: {path}")
    src = np.loadtxt(path, dtype=np.float32)
    if src.ndim != 1:
        src = np.ravel(src)
    peak = float(np.max(np.abs(src))) if src.size else 0.0
    if peak > 0.0:
        src = src / peak

    fs_src = float(args.sound_sample_rate)
    start_idx = 0
    onset_idx = None
    noise_rms = None
    onset_thresh = None
    if args.sound_onset_detect:
        noise_n = min(src.size, max(1, int(round(float(args.sound_onset_noise_sec) * fs_src))))
        noise_rms = float(np.sqrt(np.mean(np.square(src[:noise_n], dtype=np.float64))))
        onset_thresh = float(args.sound_onset_noise_factor) * noise_rms
        if args.sound_onset_max_sec is None:
            search_n = src.size
        else:
            search_n = min(src.size, int(round(float(args.sound_onset_max_sec) * fs_src)))
        mask = np.abs(src[:search_n]) >= onset_thresh
        if onset_thresh > 0.0 and np.any(mask):
            onset_idx = int(np.argmax(mask))
            preroll_n = int(round(float(args.sound_onset_preroll_sec) * fs_src))
            start_idx = max(0, onset_idx - preroll_n)
        else:
            print(f"[warn] sound onset not found (thresh={onset_thresh:.4g}); using file from t=0")
    if start_idx > 0:
        src = src[start_idx:]

    t_sim = np.arange(nt, dtype=np.float64) * dt
    t_src = np.arange(src.size, dtype=np.float64) / fs_src
    drive = np.interp(t_sim, t_src, src, left=0.0, right=0.0).astype(np.float32)
    drive *= float(args.sound_gain)
    return drive, {
        "sound_file": str(path),
        "sound_sample_rate_hz": float(args.sound_sample_rate),
        "sound_gain": float(args.sound_gain),
        "sound_onset_detect": bool(args.sound_onset_detect),
        "sound_onset_noise_sec": float(args.sound_onset_noise_sec),
        "sound_onset_noise_factor": float(args.sound_onset_noise_factor),
        "sound_onset_noise_rms": noise_rms,
        "sound_onset_thresh": onset_thresh,
        "sound_onset_sec": onset_idx / fs_src if onset_idx is not None else None,
        "sound_onset_preroll_sec": (onset_idx - start_idx) / fs_src if onset_idx is not None else None,
        "sound_onset_shift_samples": int(start_idx),
        "sound_loaded_samples": int(src.size),
        "active_steps": int(np.count_nonzero(drive)),
    }


def prepare_impulse_drive(args, nt: int, dt: float):
    drive = np.zeros(nt, dtype=np.float32)
    profile = str(args.impulse_profile).lower()

    if profile == "single_step":
        drive[0] = float(args.impulse_displacement)

    elif profile == "delta":
        idx = int(round(float(args.impulse_delay_sec) / dt))
        if 0 <= idx < nt:
            drive[idx] = float(args.impulse_displacement)

    elif profile == "ricker":
        t = np.arange(nt, dtype=np.float64) * dt
        tau = t - float(args.impulse_delay_sec)
        a = np.pi * float(args.impulse_center_freq_hz) * tau
        wave = (1.0 - 2.0 * a * a) * np.exp(-a * a)
        if args.impulse_duration_sec is not None and args.impulse_duration_sec > 0.0:
            active = np.abs(tau) <= (0.5 * float(args.impulse_duration_sec))
            wave = np.where(active, wave, 0.0)
        mx = float(np.max(np.abs(wave))) if wave.size else 0.0
        if mx > 0.0:
            drive[:] = (float(args.impulse_displacement) * wave / mx).astype(np.float32)

    elif profile == "hann_sine":
        n = max(3, int(round(float(args.impulse_duration_sec) / dt)))
        start = max(0, int(round(float(args.impulse_delay_sec) / dt)))
        stop = min(nt, start + n)
        count = max(0, stop - start)
        if count > 0:
            tloc = np.arange(count, dtype=np.float64) * dt
            window = np.hanning(count)
            wave = np.sin(2.0 * np.pi * float(args.impulse_center_freq_hz) * tloc) * window
            mx = float(np.max(np.abs(wave))) if wave.size else 0.0
            if mx > 0.0:
                drive[start:stop] = (float(args.impulse_displacement) * wave / mx).astype(np.float32)

    elif profile == "band_limited_noise":
        n = max(8, int(round(float(args.impulse_duration_sec) / dt)))
        start = max(0, int(round(float(args.impulse_delay_sec) / dt)))
        stop = min(nt, start + n)
        count = max(0, stop - start)
        if count > 0:
            rng = np.random.default_rng(int(args.impulse_random_seed))
            freqs = np.fft.rfftfreq(count, d=dt)
            band = (freqs >= float(args.impulse_low_freq_hz)) & (freqs <= float(args.impulse_high_freq_hz))
            spectrum = np.zeros(len(freqs), dtype=np.complex128)
            phases = rng.uniform(0.0, 2.0 * np.pi, int(np.count_nonzero(band)))
            spectrum[band] = np.exp(1j * phases)
            wave = np.fft.irfft(spectrum, n=count)
            wave -= float(np.mean(wave))
            fade_n = int(round(float(args.impulse_fade_sec) / dt))
            fade_n = max(0, min(fade_n, count // 2))
            if fade_n > 1:
                fade = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade_n))
                wave[:fade_n] *= fade
                wave[-fade_n:] *= fade[::-1]
            mx = float(np.max(np.abs(wave))) if wave.size else 0.0
            if mx > 0.0:
                drive[start:stop] = (float(args.impulse_displacement) * wave / mx).astype(np.float32)
    elif profile == "band_limited_sinc":
        n = max(8, int(round(float(args.impulse_duration_sec) / dt)))
        start = max(0, int(round(float(args.impulse_delay_sec) / dt)))
        stop = min(nt, start + n)
        count = max(0, stop - start)
        if count > 0:
            fl = float(args.impulse_low_freq_hz)
            fh = float(args.impulse_high_freq_hz)
            idx = np.arange(count, dtype=np.float64)
            tau = (idx - (count - 1) * 0.5) * dt
            with np.errstate(divide="ignore", invalid="ignore"):
                wave = np.where(
                    tau == 0.0,
                    2.0 * (fh - fl) * dt, # L'Hôpital: lim_{t->0} = 2(fh-fl)*dt
                    (np.sin(2.0 * np.pi * fh * tau)
                      - np.sin(2.0 * np.pi * fl * tau))
                      / (np.pi * tau),
                )
            wave *= np.hanning(count)
            mx = float(np.max(np.abs(wave))) if wave.size else 0.0
            if mx > 0.0:
                drive[start:stop] = (float(args.impulse_displacement) * wave / mx).astype(np.float32)

    else:
        raise ValueError(f"unknown impulse profile: {args.impulse_profile}")

    meta = {
        "impulse_profile": str(args.impulse_profile),
        "impulse_displacement_m": float(args.impulse_displacement),
        "impulse_center_freq_hz": float(args.impulse_center_freq_hz),
        "impulse_low_freq_hz": float(args.impulse_low_freq_hz),
        "impulse_high_freq_hz": float(args.impulse_high_freq_hz),
        "impulse_delay_sec": float(args.impulse_delay_sec),
        "impulse_duration_sec": float(args.impulse_duration_sec),
        "impulse_fade_sec": float(args.impulse_fade_sec),
        "impulse_random_seed": int(args.impulse_random_seed),
        "active_steps": int(np.count_nonzero(drive)),
    }
    return drive, meta


def save_diagnostic_png(
    path: Path,
    t_axis: np.ndarray,
    histories: dict,
    front_frames: np.ndarray,
    back_frames: np.ndarray,
    pressure_frames: np.ndarray,
    summary: dict,
    koma_position: str,
    impulse_duration_sec: float,
):
    t_ms = t_axis * 1000.0
    dt = float(summary["params"]["dt"])
    fig, ax = plt.subplots(4, 3, figsize=(17, 13), constrained_layout=True)
    axes = ax.ravel()

    axes[0].plot(t_ms, histories["drive"], color="black")
    axes[0].set_title("drive")
    axes[0].set_ylabel("m")
    axes[0].set_xlim(0.0, float(impulse_duration_sec) * 1000.0)

    axes[1].plot(t_ms, histories["front_obs_pressure"], label="front", color="tab:blue")
    axes[1].plot(t_ms, histories["back_obs_pressure"], label="back", color="tab:cyan")
    axes[1].set_title("observation pressure")
    axes[1].set_ylabel("Pa")
    axes[1].legend()

    axes[2].plot(t_ms, histories["front_center_w"], label="front", color="tab:orange")
    axes[2].plot(t_ms, histories["back_center_w"], label="back", color="tab:green")
    axes[2].set_title("center membrane displacement")
    axes[2].set_ylabel("m")
    axes[2].legend()

    axes[3].plot(t_ms, histories["front_jump"], label="front", color="tab:red")
    axes[3].plot(t_ms, histories["back_jump"], label="back", color="tab:purple")
    axes[3].set_title("mean pressure jump")
    axes[3].set_ylabel("Pa")
    axes[3].legend()

    axes[4].plot(t_ms, histories["front_center_v"], label="front", color="tab:orange")
    axes[4].plot(t_ms, histories["back_center_v"], label="back", color="tab:green")
    axes[4].set_title("center membrane velocity")
    axes[4].set_ylabel("m/s")
    axes[4].legend()

    for key, label in [
        ("front_total_energy", "front"),
        ("back_total_energy", "back"),
        ("acoustic_energy", "acoustic"),
    ]:
        y = np.asarray(histories[key], dtype=np.float64)
        axes[5].plot(t_ms, np.maximum(y, 1e-30), label=label)
    axes[5].set_yscale("log")
    axes[5].set_title("energy")
    axes[5].set_ylabel("J")
    axes[5].legend()

    axes[6].plot(t_ms, histories["coupling_work_total"], color="tab:brown")
    axes[6].set_title("cumulative coupling work")
    axes[6].set_ylabel("J")

    freq = np.fft.rfftfreq(t_axis.size, dt)
    for key, label in [
        ("front_obs_pressure", "front obs pressure"),
        ("back_obs_pressure", "back obs pressure"),
        ("front_center_w", "front membrane"),
        ("back_center_w", "back membrane"),
    ]:
        signal = np.asarray(histories[key], dtype=np.float64)
        spec = np.abs(np.fft.rfft((signal - signal.mean()) * np.hanning(signal.size)))
        peak = max(float(np.max(spec)), 1e-30)
        axes[7].plot(freq, spec / peak, label=label)
    axes[7].set_xlim(0.0, min(5000.0, float(freq[-1])))
    axes[7].set_title("normalized spectra")
    axes[7].set_ylabel("relative")
    axes[7].legend()

    post = summary["analysis"].get("post_drive", {}).get("signals", {})
    labels = ["66-100", "100-150", "150-200"]
    x = np.arange(len(labels))
    width = 0.15
    for i, key in enumerate(["front_obs_pressure", "back_obs_pressure", "front_center_w", "back_center_w", "front_jump"]):
        windows = post.get(key, {}).get("windows", {})
        vals = [
            windows.get("post_066_100ms", {}).get("rms"),
            windows.get("post_100_150ms", {}).get("rms"),
            windows.get("post_150_200ms", {}).get("rms"),
        ]
        base = vals[0] if vals[0] not in (None, 0.0) else None
        ratios = [0.0 if base is None or v is None else float(v / base) for v in vals]
        axes[8].bar(x + (i - 2.0) * width, ratios, width, label=key)
    axes[8].set_title("post-drive RMS ratio")
    axes[8].set_xticks(x, labels)
    axes[8].legend(fontsize=8)

    if pressure_frames.size > 0:
        peak_idx = int(np.argmax(np.max(np.abs(pressure_frames), axis=(1, 2))))
        p_norm = max(float(np.max(np.abs(pressure_frames))), 1e-12)
        axes[9].imshow(
            pressure_frames[peak_idx].T,
            origin="lower",
            cmap="RdBu_r",
            vmin=-p_norm,
            vmax=p_norm,
            aspect="auto",
        )
        axes[9].set_title(f"pressure x-z peak frame {peak_idx}")
        axes[9].set_xticks([])
        axes[9].set_yticks([])
    else:
        axes[9].axis("off")

    if front_frames.size > 0:
        f_norm = max(float(np.max(np.abs(front_frames))), 1e-15)
        axes[10].imshow(front_frames[-1].T, origin="lower", cmap="RdBu_r", vmin=-f_norm, vmax=f_norm)
        axes[10].set_title("front membrane last")
        axes[10].set_xticks([])
        axes[10].set_yticks([])
    else:
        axes[10].axis("off")

    if back_frames.size > 0:
        b_norm = max(float(np.max(np.abs(back_frames))), 1e-15)
        axes[11].imshow(back_frames[-1].T, origin="lower", cmap="RdBu_r", vmin=-b_norm, vmax=b_norm)
        axes[11].set_title("back membrane last")
        axes[11].set_xticks([])
        axes[11].set_yticks([])
    else:
        axes[11].axis("off")

    for item in axes[:9]:
        item.grid(True, alpha=0.3)
        if item not in (axes[7], axes[8]):
            item.set_xlabel("ms")

    koma_label = "center (L/2)" if koma_position == "center" else "real (2L/3)"
    fig.suptitle(
        f"koma_force  koma={koma_label}  excitation=force",
        fontsize=13,
    )
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _ff_index_tensor(values, device):
    return torch.as_tensor(values, dtype=torch.long, device=device)


def _select_2d(tensor, axis0_indices, axis1_indices):
    return tensor.index_select(0, _ff_index_tensor(axis0_indices, tensor.device)).index_select(
        1, _ff_index_tensor(axis1_indices, tensor.device)
    )


def build_farfield_surface_layout(args, geom: dict, nt: int, dt: float) -> dict:
    half_cells = int(round(FARFIELD_SURFACE_HALF_EXTENT_M / args.dx))
    stride = int(FARFIELD_SURFACE_STRIDE)
    interval = int(FARFIELD_SURFACE_SAVE_INTERVAL)
    cx = int(round((args.nx - 1) * 0.5))
    cy = int(round((args.ny - 1) * 0.5))
    cz = int(round(int(geom["z_front_face"]) + 0.5 * float(args.body_depth) / args.dz))
    ix0, ix1 = cx - half_cells, cx + half_cells
    iy0, iy1 = cy - half_cells, cy + half_cells
    iz0, iz1 = farfield_surface_z_bounds(geom["z_front_face"], args.body_depth, args.dx, args.dz)
    pml = int(args.pml_width)
    if ix0 <= pml or iy0 <= pml or iz0 <= pml or ix1 >= args.nx - pml or iy1 >= args.ny - pml or iz1 >= args.nz - pml:
        raise ValueError(
            "farfield surface is too close to PML or outside physical saved region"
            f"x={ix0}:{ix1}, y={iy0}:{iy1}, z={iz0}:{iz1}, pml_width={pml}"
        )
    x_idx = np.arange(ix0, ix1 + 1, stride, dtype=np.int64)
    y_idx = np.arange(iy0, iy1 + 1, stride, dtype=np.int64)
    z_idx = np.arange(iz0, iz1 + 1, stride, dtype=np.int64)
    nframes = ((nt - 1) // interval) + 1

    coords = []
    normals = []
    face_offsets = {}

    def add_face(name, coord_array, normal):
        start = len(coords)
        flat = coord_array.reshape(-1, 3).astype(np.float32)
        coords.extend(flat)
        normals.extend(np.tile(np.asarray(normal, dtype=np.float32), (flat.shape[0], 1)))
        face_offsets[name] = [int(start), int(start + flat.shape[0])]

    xs = (x_idx - cx).astype(np.float32) * args.dx
    ys = (y_idx - cy).astype(np.float32) * args.dy
    zs = (z_idx - cz).astype(np.float32) * args.dz
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    add_face("x-", np.stack([np.full_like(yy, (ix0 - cx) * args.dx), yy, zz], axis=-1), (-1, 0, 0))
    add_face("x+", np.stack([np.full_like(yy, (ix1 - cx) * args.dx), yy, zz], axis=-1), (1, 0, 0))
    xx, zz = np.meshgrid(xs, zs, indexing="ij")
    add_face("y-", np.stack([xx, np.full_like(xx, (iy0 - cy) * args.dy), zz], axis=-1), (0, -1, 0))
    add_face("y+", np.stack([xx, np.full_like(xx, (iy1 - cy) * args.dy), zz], axis=-1), (0, 1, 0))
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    add_face("z-", np.stack([xx, yy, np.full_like(xx, (iz0 - cz) * args.dz)], axis=-1), (0, 0, -1))
    add_face("z+", np.stack([xx, yy, np.full_like(xx, (iz1 - cz) * args.dz)], axis=-1), (0, 0, 1))

    coords_np = np.asarray(coords, dtype=np.float32)
    normals_np = np.asarray(normals, dtype=np.float32)
    OUTPUT_FARFIELD_SURFACE.parent.mkdir(parents=True, exist_ok=True)
    p_path = OUTPUT_FARFIELD_SURFACE.with_name(OUTPUT_FARFIELD_SURFACE.stem + "_p.npy")
    un_path = OUTPUT_FARFIELD_SURFACE.with_name(OUTPUT_FARFIELD_SURFACE.stem + "_un.npy")
    coords_path = OUTPUT_FARFIELD_SURFACE.with_name(OUTPUT_FARFIELD_SURFACE.stem + "_coords.npy")
    normals_path = OUTPUT_FARFIELD_SURFACE.with_name(OUTPUT_FARFIELD_SURFACE.stem + "_normals.npy")
    p_mem = np.lib.format.open_memmap(p_path, mode="w+", dtype=np.float32, shape=(nframes, coords_np.shape[0]))
    un_mem = np.lib.format.open_memmap(un_path, mode="w+", dtype=np.float32, shape=(nframes, coords_np.shape[0]))
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "far-field closed-surface pressure and outward normal velocity output",
        "simulation": Path(__file__).name if "__file__" in globals() else "sanshin_analysis_pu_backmem_koma_force.py",
        "p_path": str(p_path),
        "un_path": str(un_path),
        "coords_path": str(coords_path),
        "normals_path": str(normals_path),
        "half_extent_m": float(FARFIELD_SURFACE_HALF_EXTENT_M),
        "surface_stride_cells": stride,
        "save_interval_steps": interval,
        "surface_spacing_m": [float(args.dx * stride), float(args.dy * stride), float(args.dz * stride)],
        "surface_element_area_m2": float((args.dx * stride) * (args.dy * stride)),
        "dt_solver_sec": float(dt),
        "dt_surface_sec": float(dt * interval),
        "p_time_alignment": "p_mid = 0.5 * (p_before_update + p_after_update), aligned approximately with u_n half step",
        "u_n_sign": "positive outward from the closed box",
        "center_raw_indices": [int(cx), int(cy), int(cz)],
        "surface_raw_indices": {"x": [int(ix0), int(ix1)], "y": [int(iy0), int(iy1)], "z": [int(iz0), int(iz1)]},
        "surface_point_count": int(coords_np.shape[0]),
        "frame_count": int(nframes),
        "face_offsets": face_offsets,
        "components": ["p_mid_pa", "u_normal_m_per_s"],
        "notes": [
            "Closed-surface p/u_n output for far-field directivity analysis.",
            "The full pressure volume NPY is optional and not required for this transform.",
        ],
    }
    np.save(coords_path, coords_np)
    np.save(normals_path, normals_np)
    return {
        "x_idx": x_idx, "y_idx": y_idx, "z_idx": z_idx,
        "ix0": ix0, "ix1": ix1, "iy0": iy0, "iy1": iy1, "iz0": iz0, "iz1": iz1,
        "interval": interval,
        "frame_cursor": 0,
        "p": p_mem,
        "un": un_mem,
        "meta": meta,
        "meta_path": OUTPUT_FARFIELD_SURFACE.with_suffix(".json"),
    }


def gather_farfield_pressure_faces(layout, p):
    x_idx, y_idx, z_idx = layout["x_idx"], layout["y_idx"], layout["z_idx"]
    ix0, ix1, iy0, iy1, iz0, iz1 = layout["ix0"], layout["ix1"], layout["iy0"], layout["iy1"], layout["iz0"], layout["iz1"]
    faces = []
    faces.append(p[ix0].index_select(0, _ff_index_tensor(y_idx, p.device)).index_select(1, _ff_index_tensor(z_idx, p.device)).to("cpu"))
    faces.append(p[ix1].index_select(0, _ff_index_tensor(y_idx, p.device)).index_select(1, _ff_index_tensor(z_idx, p.device)).to("cpu"))
    faces.append(p.index_select(0, _ff_index_tensor(x_idx, p.device))[:, iy0, :].index_select(1, _ff_index_tensor(z_idx, p.device)).to("cpu"))
    faces.append(p.index_select(0, _ff_index_tensor(x_idx, p.device))[:, iy1, :].index_select(1, _ff_index_tensor(z_idx, p.device)).to("cpu"))
    faces.append(_select_2d(p[:, :, iz0], x_idx, y_idx).to("cpu"))
    faces.append(_select_2d(p[:, :, iz1], x_idx, y_idx).to("cpu"))
    return np.concatenate([face.numpy().reshape(-1) for face in faces]).astype(np.float32, copy=False)


def gather_farfield_un_faces(layout, ux, uy, uz):
    x_idx, y_idx, z_idx = layout["x_idx"], layout["y_idx"], layout["z_idx"]
    ix0, ix1, iy0, iy1, iz0, iz1 = layout["ix0"], layout["ix1"], layout["iy0"], layout["iy1"], layout["iz0"], layout["iz1"]
    faces = []
    faces.append(-ux[ix0].index_select(0, _ff_index_tensor(y_idx, ux.device)).index_select(1, _ff_index_tensor(z_idx, ux.device)).to("cpu"))
    faces.append(ux[ix1 + 1].index_select(0, _ff_index_tensor(y_idx, ux.device)).index_select(1, _ff_index_tensor(z_idx, ux.device)).to("cpu"))
    faces.append(-uy.index_select(0, _ff_index_tensor(x_idx, uy.device))[:, iy0, :].index_select(1, _ff_index_tensor(z_idx, uy.device)).to("cpu"))
    faces.append(uy.index_select(0, _ff_index_tensor(x_idx, uy.device))[:, iy1 + 1, :].index_select(1, _ff_index_tensor(z_idx, uy.device)).to("cpu"))
    faces.append(-_select_2d(uz[:, :, iz0], x_idx, y_idx).to("cpu"))
    faces.append(_select_2d(uz[:, :, iz1 + 1], x_idx, y_idx).to("cpu"))
    return np.concatenate([face.numpy().reshape(-1) for face in faces]).astype(np.float32, copy=False)


def write_farfield_surface_frame(layout, step: int, p_before: np.ndarray, p_after: np.ndarray, un_values: np.ndarray):
    cursor = int(layout["frame_cursor"])
    p_mid = 0.5 * (p_before + p_after)
    layout["p"][cursor, :] = p_mid
    layout["un"][cursor, :] = un_values
    layout["frame_cursor"] = cursor + 1


def finalize_farfield_surface(layout):
    if layout is None:
        return None
    layout["p"].flush()
    layout["un"].flush()
    layout["meta"]["frames_written"] = int(layout["frame_cursor"])
    layout["meta_path"].write_text(json.dumps(layout["meta"], indent=2), encoding="utf-8")
    return layout["meta"]


def build_membrane_history_layout(args, geom: dict, nt: int, dt: float, device) -> dict:
    interval = max(1, int(args.membrane_history_interval))
    stride = max(1, int(args.membrane_history_stride))
    boxcar = bool(args.membrane_history_boxcar)

    mem_nx = int(geom["mem_cells_x"])
    mem_ny = int(geom["mem_cells_y"])
    x_idx = np.arange(0, mem_nx, stride, dtype=np.int64)
    y_idx = np.arange(0, mem_ny, stride, dtype=np.int64)
    nframes = ((nt - 1) // interval) + 1

    # 既存の histories / t_axis と同じく, ソルバのステップ index n を時刻 n*dt とみなす.
    # boxcar 有効時のフレーム時刻はその窓の中心.
    frame_times = np.empty(nframes, dtype=np.float64)
    last_count = interval
    for k in range(nframes):
        start = k * interval
        stop = min(start + interval, nt)
        if boxcar:
            frame_times[k] = 0.5 * (start + stop - 1) * dt
        else:
            frame_times[k] = start * dt
        if k == nframes - 1:
            last_count = stop - start

    OUTPUT_MEMBRANE_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    front_path = OUTPUT_MEMBRANE_HISTORY.with_name(OUTPUT_MEMBRANE_HISTORY.stem + "_front.npy")
    back_path = OUTPUT_MEMBRANE_HISTORY.with_name(OUTPUT_MEMBRANE_HISTORY.stem + "_back.npy")
    t_path = OUTPUT_MEMBRANE_HISTORY.with_name(OUTPUT_MEMBRANE_HISTORY.stem + "_t.npy")
    shape = (nframes, int(x_idx.size), int(y_idx.size))
    front_mem = np.lib.format.open_memmap(front_path, mode="w+", dtype=np.float32, shape=shape)
    back_mem = np.lib.format.open_memmap(back_path, mode="w+", dtype=np.float32, shape=shape)
    np.save(t_path, frame_times)

    fs_record = 1.0 / (dt * interval)
    meta = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "front/back membrane displacement field time history",
        "simulation": Path(__file__).name if "__file__" in globals() else "sanshin_analysis_pusg.py",
        "front_path": str(front_path),
        "back_path": str(back_path),
        "time_path": str(t_path),
        "components": ["w_front_m", "w_back_m"],
        "array_shape": [int(shape[0]), int(shape[1]), int(shape[2])],
        "array_axes": ["frame", "membrane_x", "membrane_y"],
        "save_interval_steps": interval,
        "membrane_stride_cells": stride,
        "boxcar_average": boxcar,
        "dt_solver_sec": float(dt),
        "dt_record_sec": float(dt * interval),
        "record_rate_hz": float(fs_record),
        "record_nyquist_hz": float(0.5 * fs_record),
        "frame_count": int(nframes),
        "last_frame_sample_count": int(last_count),
        "membrane_grid_cells": [mem_nx, mem_ny],
        "membrane_spacing_m": [float(args.dx * stride), float(args.dy * stride)],
        "membrane_size_m": [float(args.membrane_size[0]), float(args.membrane_size[1])],
        "membrane_origin_m": [
            float(-0.5 * (mem_nx - 1) * args.dx),
            float(-0.5 * (mem_ny - 1) * args.dy),
        ],
        "membrane_global_indices": {
            "x": [int(geom["mx0"]), int(geom["mx1"])],
            "y": [int(geom["my0"]), int(geom["my1"])],
            "z_front_face": int(geom["z_front_face"]),
            "z_back_face": int(geom["z_back_face"]),
        },
        "bridge_local_indices": {
            "x": [int(geom["bridge_x_l"]), int(geom["bridge_x_r"])],
            "y": int(geom["bridge_y_local"]),
        },
        "time_alignment": (
            "frame k covers solver steps [k*interval, min((k+1)*interval, nt)-1]; "
            "stored time is the window center (boxcar) or the first step (plain decimation), "
            "with step n treated as time n*dt to match the scalar histories"
        ),
        "boundary_condition": "w = 0 on the membrane rim (clamped), so the outermost row/column is always zero",
        "notes": [
            "Displacement is in meters, positive along +z.",
            f"Usable evaluation band is roughly DC to {0.5 * fs_record:.0f} Hz from the record rate, "
            "but the membrane grid (dx) limits trustworthy physics to about 6.5 kHz.",
            "Boxcar averaging acts as an anti-alias filter whose nulls sit on multiples of the record rate.",
        ],
    }
    return {
        "interval": interval,
        "stride": stride,
        "boxcar": boxcar,
        "nt": int(nt),
        "frame_cursor": 0,
        "acc_front": torch.zeros((mem_nx, mem_ny), dtype=torch.float32, device=device) if boxcar else None,
        "acc_back": torch.zeros((mem_nx, mem_ny), dtype=torch.float32, device=device) if boxcar else None,
        "acc_count": 0,
        "front": front_mem,
        "back": back_mem,
        "meta": meta,
        "meta_path": OUTPUT_MEMBRANE_HISTORY,
    }


def _write_membrane_history_frame(layout, w_front: torch.Tensor, w_back: torch.Tensor):
    cursor = int(layout["frame_cursor"])
    if cursor >= layout["front"].shape[0]:
        return
    stride = layout["stride"]
    sl = (slice(None, None, stride), slice(None, None, stride))
    layout["front"][cursor, :, :] = w_front[sl].detach().cpu().numpy()
    layout["back"][cursor, :, :] = w_back[sl].detach().cpu().numpy()
    layout["frame_cursor"] = cursor + 1


def accumulate_membrane_history(layout, step: int, w_front: torch.Tensor, w_back: torch.Tensor):
    if layout is None:
        return
    interval = layout["interval"]
    if not layout["boxcar"]:
        if step % interval == 0:
            _write_membrane_history_frame(layout, w_front, w_back)
        return

    layout["acc_front"] += w_front
    layout["acc_back"] += w_back
    layout["acc_count"] += 1
    if (step % interval) != interval - 1 and step != layout["nt"] - 1:
        return
    n = float(layout["acc_count"])
    _write_membrane_history_frame(layout, layout["acc_front"] / n, layout["acc_back"] / n)
    layout["acc_front"].zero_()
    layout["acc_back"].zero_()
    layout["acc_count"] = 0


def finalize_membrane_history(layout):
    if layout is None:
        return None
    layout["front"].flush()
    layout["back"].flush()
    layout["meta"]["frames_written"] = int(layout["frame_cursor"])
    layout["meta_path"].write_text(json.dumps(layout["meta"], indent=2), encoding="utf-8")
    return layout["meta"]


def run_simulation(args):
    cuda_count = torch.cuda.device_count()
    if cuda_count < 1:
        raise RuntimeError("At least one CUDA device is required for this simulation.")
    device0 = torch.device(args.devices[0])

    nx, ny, nz = args.nx, args.ny, args.nz
    dx, dy, dz = args.dx, args.dy, args.dz

    dt = args.courant / (C_AIR * math.sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy) + 1.0 / (dz * dz)))
    nt = max(1, int(round(args.sim_time / dt)))

    geom = build_geometry(
        nx, ny, nz, dx, dy, dz, args.membrane_size, args.body_depth, args.koma_position,
        enable_shin=args.enable_shin, shin_x_m=args.shin_x, shin_z_m=args.shin_z,
        baffle_type=args.baffle_type, side_wall_thickness_m=args.side_wall_thickness,
    )
    mx0, mx1 = geom["mx0"], geom["mx1"]
    my0, my1 = geom["my0"], geom["my1"]
    z_front_face, z_back_face = geom["z_front_face"], geom["z_back_face"]

    air_mask_np = geom["air_mask"].astype(np.float32)
    ux_mask_np, uy_mask_np, uz_mask_np = make_face_masks(geom["air_mask"])
    ab, absorber_info = build_pml(
        (nx, ny, nz), int(args.pml_width), (dx, dy, dz), dt, C_AIR,
        order=args.pml_order, r0=args.pml_r0, device=device0,
    )

    air = torch.from_numpy(air_mask_np).to(device=device0)
    ux_mask = torch.from_numpy(ux_mask_np).to(device=device0)
    uy_mask = torch.from_numpy(uy_mask_np).to(device=device0)
    uz_mask = torch.from_numpy(uz_mask_np).to(device=device0)

    p = torch.zeros((nx, ny, nz), dtype=torch.float32, device=device0)
    px = torch.zeros_like(p)   # p = px + py + pz (吸収層用の分離成分)
    py = torch.zeros_like(p)
    pz = torch.zeros_like(p)
    ux = torch.zeros((nx + 1, ny, nz), dtype=torch.float32, device=device0)
    uy = torch.zeros((nx, ny + 1, nz), dtype=torch.float32, device=device0)
    uz = torch.zeros((nx, ny, nz + 1), dtype=torch.float32, device=device0)

    mem_nx, mem_ny = geom["mem_cells_x"], geom["mem_cells_y"]
    sigma_s = args.membrane_density * args.membrane_thickness

    w_front = torch.zeros((mem_nx, mem_ny), dtype=torch.float32, device=device0)
    v_front = torch.zeros_like(w_front)
    w_back = torch.zeros_like(w_front)
    v_back = torch.zeros_like(w_front)

    center = (mem_nx // 2, mem_ny // 2)
    bridge_y_local = geom["bridge_y_local"]
    bridge_x_l = geom["bridge_x_l"]
    bridge_x_r = geom["bridge_x_r"]

    d_area = dx * dy
    d_vol = dx * dy * dz

    accel_per_drive = args.bridge_force_scale / (sigma_s * d_area)

    if args.input_mode == "sound":
        drive_np, drive_meta = load_sound_drive(args, nt, dt)
    else:
        drive_np, drive_meta = prepare_impulse_drive(args, nt, dt)

    frame_steps = sorted(set(np.linspace(0, nt - 1, max(1, args.field_frames), dtype=int).tolist()))
    mem_frame_steps = sorted(set(np.linspace(0, nt - 1, max(1, args.membrane_frames), dtype=int).tolist()))
    calc_area_size = nx - 2 * int(args.pml_width)
    save_grid_step = max(1, int(calc_area_size // int(args.target_resolution)))
    volume_save_interval = max(1, nt // int(args.num_volume_saves))
    sx0 = (nx // 2) - (calc_area_size // 2)
    sx1 = (nx // 2) + (calc_area_size // 2)
    sy0 = (ny // 2) - (calc_area_size // 2)
    sy1 = (ny // 2) + (calc_area_size // 2)
    sz0 = (nz // 2) - (calc_area_size // 2)
    sz1 = (nz // 2) + (calc_area_size // 2)

    pressure_frames = []
    front_frames = []
    back_frames = []
    volume_frames = []

    hist_front_obs_pressure = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_back_obs_pressure = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_front_jump = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_back_jump = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_front_center_w = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_back_center_w = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_front_center_v = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_back_center_v = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_coupling_work_total = torch.empty(nt, dtype=torch.float32, device=device0)
    hist_front_total_energy = np.empty(nt, dtype=np.float64)
    hist_back_total_energy = np.empty(nt, dtype=np.float64)
    hist_acoustic_energy = np.empty(nt, dtype=np.float64)

    cumulative_coupling_work = torch.zeros((), dtype=torch.float32, device=device0)
    front_energy_last = 0.0
    back_energy_last = 0.0
    acoustic_energy_last = 0.0
    t0 = time.perf_counter()
    last_progress_time = t0
    last_progress_step = 0
    sleep_accumulated = 0.0
    jst = timezone(timedelta(hours=9), "JST")
    progress_interval = max(1, nt // 10)
    energy_interval = max(1, int(args.energy_interval))
    cool_every_steps = max(0, int(args.cool_every_steps))
    cool_sleep_sec = max(0.0, float(args.cool_sleep_sec))

    koma_label = "center (L/2)" if args.koma_position == "center" else "real (2L/3)"
    print(f"--- Simulation start (Single GPU) ---")
    print(f"Grid: {nx} x {ny} x {nz}, dt={dt:.3e} s, nt={nt}, device={device0}")
    print(f"Baffle: {geom['baffle_type']}  side_wall={geom['side_wall']}")
    print(f"Absorber: {absorber_info}")
    print(f"Koma position: {koma_label}  bridge_y_local={bridge_y_local}  (global y={my0+bridge_y_local})")
    print(f"Bridge force scale: {args.bridge_force_scale:.3e} N/m  accel_per_drive: {accel_per_drive:.3e} m/s^2/m")
    sleep_budget = (nt // cool_every_steps) * cool_sleep_sec if cool_every_steps > 0 else 0.0
    print(
        f"Outputs: npy={args.save_npy}, obs_npy={args.save_obs_npy}, json={args.save_json}, png={args.save_png}; "
        f"cool_sleep_budget={sleep_budget:.1f}s "
        f"(every {cool_every_steps} steps x {cool_sleep_sec:.3f}s)"
    )
    print(f"Output: {args.out}")
    farfield_surface = None
    if SAVE_FARFIELD_SURFACE:
        farfield_surface = build_farfield_surface_layout(args, geom, nt, dt)
        print(
            "Farfield surface: "
            f"half={FARFIELD_SURFACE_HALF_EXTENT_M}m, stride={FARFIELD_SURFACE_STRIDE}, "
            f"interval={FARFIELD_SURFACE_SAVE_INTERVAL}, "
            f"points={farfield_surface['meta']['surface_point_count']}, "
            f"frames={farfield_surface['meta']['frame_count']}"
        )
    membrane_history = None
    if args.save_membrane_history:
        membrane_history = build_membrane_history_layout(args, geom, nt, dt, device0)
        mh_meta = membrane_history["meta"]
        mh_bytes = 2 * 4 * mh_meta["array_shape"][0] * mh_meta["array_shape"][1] * mh_meta["array_shape"][2]
        print(
            "Membrane history: "
            f"interval={mh_meta['save_interval_steps']}, stride={mh_meta['membrane_stride_cells']}, "
            f"boxcar={mh_meta['boxcar_average']}, "
            f"shape={tuple(mh_meta['array_shape'])} x2, "
            f"rate={mh_meta['record_rate_hz']:.0f} Hz (Nyquist {mh_meta['record_nyquist_hz']:.0f} Hz), "
            f"size={mh_bytes / 1e6:.1f} MB"
        )
    drive_tensor = torch.from_numpy(drive_np).to(device0)

    with torch.no_grad():
        for step in range(nt):
            if step % progress_interval == 0 or step == nt - 1:
                now = time.perf_counter()
                elapsed = now - t0
                interval_elapsed = now - last_progress_time
                interval_steps = max(1, step + 1 - last_progress_step)
                interval_rate = interval_steps / max(interval_elapsed, 1e-12)
                done = (step + 1) / nt
                rem = elapsed / done - elapsed if done > 0.0 else float("nan")
                fin = datetime.fromtimestamp(time.time() + max(rem, 0.0), jst).strftime("%H:%M:%S")
                mem0_gib = torch.cuda.max_memory_allocated(device0) / (1024.0 ** 3)
                vram_text = (
                    f"{mem0_gib:.2f} GiB"
                )
                print(
                    f"Step {step + 1}/{nt} "
                    f"({done * 100:5.1f}%) - Elapsed: {elapsed:7.1f}s, "
                    f"Rem: {rem:7.1f}s, End: {fin}, "
                    f"Interval: {interval_rate:6.1f} step/s, "
                    f"Sleep: {sleep_accumulated:6.1f}s, "
                    f"MaxVRAM: {vram_text}",
                    flush=True,
                )
                last_progress_time = now
                last_progress_step = step + 1

            zf = z_front_face
            zb = z_back_face
            farfield_due = farfield_surface is not None and (step % int(farfield_surface["interval"]) == 0)
            if farfield_due:
                farfield_p_before = gather_farfield_pressure_faces(farfield_surface, p)

            # 時刻n+1の計算
            drive_val = drive_tensor[step]
            delta_p_front, delta_p_back = compiled_core_step(
                p, ux, uy, uz, w_front, v_front, w_back, v_back,
                air, ux_mask, uy_mask, uz_mask, px, py, pz, ab,
                drive_val, nx, ny, nz, dx, dy, dz, dt, RHO_AIR, K_AIR, sigma_s,
                args.tension, args.back_tension_ratio, args.membrane_damping, args.back_membrane_damping,
                accel_per_drive, mx0, mx1, my0, my1, zf, zb, bridge_x_l, bridge_x_r, bridge_y_local
            )
            # 中心差分
            if farfield_due:
                farfield_p_after = gather_farfield_pressure_faces(farfield_surface, p)
                farfield_un = gather_farfield_un_faces(farfield_surface, ux, uy, uz)
                write_farfield_surface_frame(farfield_surface, step, farfield_p_before, farfield_p_after, farfield_un)

            if args.save_npy and step % volume_save_interval == 0:
                volume_frames.append(p[sx0:sx1:save_grid_step, sy0:sy1:save_grid_step, sz0:sz1:save_grid_step].contiguous().cpu().numpy())

            energy_due = (step % energy_interval == 0) or (step == nt - 1)
            coupling_power_front = torch.sum(delta_p_front * v_front) * d_area
            coupling_power_back  = torch.sum(delta_p_back  * v_back)  * d_area
            cumulative_coupling_work += (coupling_power_front + coupling_power_back) * dt

            wf_np = None
            wb_np = None
            if energy_due:
                front_kin = 0.5 * sigma_s * torch.sum(v_front * v_front) * d_area
                back_kin  = 0.5 * sigma_s * torch.sum(v_back  * v_back)  * d_area
                front_pot = membrane_potential_energy_torch(w_front, args.tension, dx, dy)
                back_pot = membrane_potential_energy_torch(w_back, args.tension * args.back_tension_ratio, dx, dy)
                front_energy_last = float((front_kin + front_pot).item())
                back_energy_last  = float((back_kin  + back_pot).item())
                acoustic_energy_last = float(
                    torch.sum((p * p) / (2.0 * K_AIR)).item() * d_vol
                    + 0.5 * RHO_AIR * d_vol * (
                        torch.sum(ux * ux).item() + torch.sum(uy * uy).item() + torch.sum(uz * uz).item()
                    )
                )

            hist_front_obs_pressure[step]   = p[geom["obs_x"], geom["obs_y"], geom["front_obs_z"]]
            hist_back_obs_pressure[step]    = p[geom["obs_x"], geom["obs_y"], geom["back_obs_z"]]
            hist_front_jump[step]           = torch.mean(delta_p_front)
            hist_back_jump[step]            = torch.mean(delta_p_back)
            hist_front_center_w[step]       = w_front[center]
            hist_back_center_w[step]        = w_back[center]
            hist_front_center_v[step]       = v_front[center]
            hist_back_center_v[step]        = v_back[center]
            hist_coupling_work_total[step]  = cumulative_coupling_work
            hist_front_total_energy[step]   = front_energy_last
            hist_back_total_energy[step]    = back_energy_last
            hist_acoustic_energy[step]      = acoustic_energy_last

            accumulate_membrane_history(membrane_history, step, w_front, w_back)

            if step in frame_steps:
                pressure_frames.append(p[:, ny // 2, :].detach().cpu().numpy())
            if step in mem_frame_steps:
                if wf_np is None:
                    wf_np = w_front.detach().cpu().numpy()
                    wb_np = w_back.detach().cpu().numpy()
                front_frames.append(wf_np.copy())
                back_frames.append(wb_np.copy())
            if cool_every_steps > 0 and cool_sleep_sec > 0.0 and (step + 1) % cool_every_steps == 0:
                time.sleep(cool_sleep_sec)
                sleep_accumulated += cool_sleep_sec
    elapsed = time.perf_counter() - t0
    farfield_surface_meta = finalize_farfield_surface(farfield_surface)
    membrane_history_meta = finalize_membrane_history(membrane_history)
    t_axis = np.arange(nt, dtype=np.float64) * dt
    histories = {
        "drive":               np.asarray(drive_np, dtype=np.float64),
        "front_obs_pressure":  hist_front_obs_pressure.detach().cpu().numpy().astype(np.float64),
        "back_obs_pressure":   hist_back_obs_pressure.detach().cpu().numpy().astype(np.float64),
        "front_jump":          hist_front_jump.detach().cpu().numpy().astype(np.float64),
        "back_jump":           hist_back_jump.detach().cpu().numpy().astype(np.float64),
        "front_center_w":      hist_front_center_w.detach().cpu().numpy().astype(np.float64),
        "back_center_w":       hist_back_center_w.detach().cpu().numpy().astype(np.float64),
        "front_center_v":      hist_front_center_v.detach().cpu().numpy().astype(np.float64),
        "back_center_v":       hist_back_center_v.detach().cpu().numpy().astype(np.float64),
        "front_total_energy":  hist_front_total_energy,
        "back_total_energy":   hist_back_total_energy,
        "acoustic_energy":     hist_acoustic_energy,
        "coupling_work_total": hist_coupling_work_total.detach().cpu().numpy().astype(np.float64),
    }

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": f"{device0}",
        "elapsed_sec": elapsed,
        "params": {
            "nx": nx, "ny": ny, "nz": nz,
            "dx": dx, "dy": dy, "dz": dz,
            "dt": dt, "nt": nt, "sim_time": nt * dt,
            "courant": args.courant,
            "absorber": absorber_info,
            "membrane_size_m": [float(args.membrane_size[0]), float(args.membrane_size[1])],   # (x, y), 指定値
            "membrane_size_actual_m": [float(geom["mem_cells_x"] * dx), float(geom["mem_cells_y"] * dy)],
            "body_depth_m": args.body_depth,
            "z_front_face": z_front_face,
            "z_back_face": z_back_face,
            "depth_cells": geom["depth_cells"],
            "front_obs_point": [int(geom["obs_x"]), int(geom["obs_y"]), int(geom["front_obs_z"])],
            "back_obs_point": [int(geom["obs_x"]), int(geom["obs_y"]), int(geom["back_obs_z"])],
            "enable_shin": bool(args.enable_shin),
            "shin": geom["shin"],
            "baffle_type": geom["baffle_type"],
            "side_wall": geom["side_wall"],
            "tension_n_m": args.tension,
            "back_tension_ratio": args.back_tension_ratio,
            "membrane_thickness_m": args.membrane_thickness,
            "membrane_density_vol": args.membrane_density,
            "membrane_damping": args.membrane_damping,
            "back_membrane_damping": args.back_membrane_damping,
            "input_mode": args.input_mode,
            "bridge_excitation_mode": "force",
            "koma_position": args.koma_position,
            "bridge_y_local": bridge_y_local,
            "bridge_y_global": int(my0 + bridge_y_local),
            "bridge_force_scale": args.bridge_force_scale,
            "bridge_force_amplitude_n": float(args.bridge_force_amplitude_n),
            "koma_force_scale": float(args.koma_force_scale) if args.input_mode == "impulse" else None,
            "sound_bridge_force_n": float(args.sound_bridge_force_n) if args.input_mode == "sound" else None,
            "drive_meta": drive_meta,
            "volume_save_interval": int(volume_save_interval),
            "save_grid_step": int(save_grid_step),
            "volume_save_region": {
                "x": [int(sx0), int(sx1)],
                "y": [int(sy0), int(sy1)],
                "z": [int(sz0), int(sz1)],
            },
            "farfield_surface": farfield_surface_meta,
            "membrane_history": membrane_history_meta,
        },
        "analysis": {
            "peak_front_obs_pressure_pa": float(np.max(np.abs(histories["front_obs_pressure"]))),
            "peak_back_obs_pressure_pa":  float(np.max(np.abs(histories["back_obs_pressure"]))),
            "peak_front_center_w_m":   float(np.max(np.abs(histories["front_center_w"]))),
            "peak_back_center_w_m":    float(np.max(np.abs(histories["back_center_w"]))),
            "peak_front_jump_pa":      float(np.max(np.abs(histories["front_jump"]))),
            "peak_back_jump_pa":       float(np.max(np.abs(histories["back_jump"]))),
            "front_center_peak":       spectrum_peak(histories["front_center_w"], dt),
            "back_center_peak":        spectrum_peak(histories["back_center_w"], dt),
            "front_obs_pressure_peak": spectrum_peak(histories["front_obs_pressure"], dt),
            "back_obs_pressure_peak":  spectrum_peak(histories["back_obs_pressure"], dt),
            "front_center_peak_time":  peak_value(histories["front_center_w"], t_axis),
            "back_center_peak_time":   peak_value(histories["back_center_w"], t_axis),
            "post_drive":              post_drive_analysis(histories, t_axis, dt),
        },
    }

    front_frames_np  = np.asarray(front_frames, dtype=np.float32)
    back_frames_np   = np.asarray(back_frames, dtype=np.float32)
    pressure_frames_np = np.asarray(pressure_frames, dtype=np.float32)
    volume_frames_np = np.asarray(volume_frames, dtype=np.float32)

    return summary, histories, front_frames_np, back_frames_np, pressure_frames_np, volume_frames_np, t_axis


def extract_metrics(summary: dict) -> dict:
    analysis = summary["analysis"]
    return {key: float(analysis[key]) for key in METRIC_KEYS}


def build_config():
    if INPUT_MODE == "impulse":
        bridge_force_scale = BRIDGE_FORCE_AMPLITUDE_N / IMPULSE_DISPLACEMENT_M * KOMA_FORCE_SCALE
    else:
        bridge_force_scale = SOUND_BRIDGE_FORCE_N / SOUND_GAIN

    return SimpleNamespace(
        devices=DEVICES,
        out=DEFAULT_OUTPUT_DIR,
        nx=NX, ny=NY, nz=NZ,
        dx=DX, dy=DY, dz=DZ,
        courant=COURANT,
        sanshin_box_reference_courant=SANSHIN_BOX_REFERENCE_COURANT,
        sim_time=SIM_TIME,
        pml_width=PML_WIDTH,
        pml_order=PML_ORDER,
        pml_r0=PML_R0,
        membrane_size=(MEMBRANE_SIZE_X_M, MEMBRANE_SIZE_Y_M),
        body_depth=BODY_DEPTH_M,
        enable_shin=ENABLE_SHIN,
        shin_x=SHIN_X_M,
        shin_z=SHIN_Z_M,
        baffle_type=BAFFLE_TYPE,
        side_wall_thickness=SIDE_WALL_THICKNESS_M,
        tension=MEMBRANE_TENSION,
        back_tension_ratio=BACK_TENSION_RATIO,
        membrane_thickness=MEMBRANE_THICKNESS_M,
        membrane_density=MEMBRANE_DENSITY_VOL,
        membrane_damping=MEMBRANE_DAMPING,
        back_membrane_damping=BACK_MEMBRANE_DAMPING,
        input_mode=INPUT_MODE,
        koma_position=KOMA_POSITION,
        bridge_force_scale=bridge_force_scale,
        bridge_force_amplitude_n=BRIDGE_FORCE_AMPLITUDE_N,
        koma_force_scale=KOMA_FORCE_SCALE,
        sound_bridge_force_n=SOUND_BRIDGE_FORCE_N,
        impulse_profile=IMPULSE_PROFILE,
        impulse_displacement=IMPULSE_DISPLACEMENT_M,
        impulse_center_freq_hz=IMPULSE_CENTER_FREQ_HZ,
        impulse_low_freq_hz=IMPULSE_LOW_FREQ_HZ,
        impulse_high_freq_hz=IMPULSE_HIGH_FREQ_HZ,
        impulse_delay_sec=IMPULSE_DELAY_SEC,
        impulse_duration_sec=IMPULSE_DURATION_SEC,
        impulse_fade_sec=IMPULSE_FADE_SEC,
        impulse_random_seed=IMPULSE_RANDOM_SEED,
        sound_file=SOUND_FILE,
        sound_sample_rate=SOUND_SAMPLE_RATE_HZ,
        sound_gain=SOUND_GAIN,
        sound_onset_detect=SOUND_ONSET_DETECT,
        sound_onset_noise_sec=SOUND_ONSET_NOISE_SEC,
        sound_onset_noise_factor=SOUND_ONSET_NOISE_FACTOR,
        sound_onset_max_sec=SOUND_ONSET_MAX_SEC,
        sound_onset_preroll_sec=SOUND_ONSET_PREROLL_SEC,
        field_frames=NUM_FIELD_FRAMES,
        membrane_frames=NUM_MEMBRANE_FRAMES,
        save_npy=SAVE_NPY,
        save_obs_npy=SAVE_OBS_NPY,
        save_json=SAVE_JSON,
        save_png=SAVE_PNG,
        target_resolution=TARGET_RESOLUTION,
        num_volume_saves=NUM_VOLUME_SAVES,
        save_npz=SAVE_NPZ,
        save_membrane_history=SAVE_MEMBRANE_HISTORY,
        membrane_history_interval=MEMBRANE_HISTORY_SAVE_INTERVAL,
        membrane_history_stride=MEMBRANE_HISTORY_STRIDE,
        membrane_history_boxcar=MEMBRANE_HISTORY_BOXCAR,
        energy_interval=ENERGY_INTERVAL,
        enable_cooling_sleep=ENABLE_COOLING_SLEEP,
        cool_every_steps=COOL_EVERY_STEPS if ENABLE_COOLING_SLEEP else 0,
        cool_sleep_sec=COOL_SLEEP_SEC if ENABLE_COOLING_SLEEP else 0.0,
    )
def fdtd_core_step(
    p, ux, uy, uz, w_front, v_front, w_back, v_back,
    air, ux_mask, uy_mask, uz_mask, px, py, pz, ab,
    drive_val, nx, ny, nz, dx, dy, dz, dt, rho_air, k_air, sigma_s,
    tension, back_tension_ratio, membrane_damping, back_membrane_damping,
    accel_per_drive, mx0, mx1, my0, my1, zf, zb, bridge_x_l, bridge_x_r, bridge_y_local
):
    delta_p_front = p[mx0:mx1, my0:my1, zf - 1] - p[mx0:mx1, my0:my1, zf]
    delta_p_back  = p[mx0:mx1, my0:my1, zb - 1] - p[mx0:mx1, my0:my1, zb]

    lap_front = membrane_laplacian_torch(w_front, dx, dy)
    lap_back  = membrane_laplacian_torch(w_back, dx, dy)

    a_front = (tension * lap_front - membrane_damping * v_front + delta_p_front) / sigma_s
    a_back  = ((tension * back_tension_ratio) * lap_back - back_membrane_damping * v_back + delta_p_back) / sigma_s

    a_bridge = drive_val * accel_per_drive
    a_front[bridge_x_l, bridge_y_local] += a_bridge
    a_front[bridge_x_r, bridge_y_local] += a_bridge

    v_front += dt * a_front
    v_back  += dt * a_back
    w_front += dt * v_front
    w_back  += dt * v_back

    w_front[0, :] = 0.0; w_front[-1, :] = 0.0; w_front[:, 0] = 0.0; w_front[:, -1] = 0.0
    w_back[0, :]  = 0.0; w_back[-1, :]  = 0.0; w_back[:, 0]  = 0.0; w_back[:, -1]  = 0.0
    v_front[0, :] = 0.0; v_front[-1, :] = 0.0; v_front[:, 0] = 0.0; v_front[:, -1] = 0.0
    v_back[0, :]  = 0.0; v_back[-1, :]  = 0.0; v_back[:, 0]  = 0.0; v_back[:, -1]  = 0.0

    update_velocity(p, ux, uy, uz, ab, nx, ny, nz, dx, dy, dz, dt, rho_air)

    uz[mx0:mx1, my0:my1, zf] = v_front
    uz[mx0:mx1, my0:my1, zb] = v_back

    ux *= ux_mask; uy *= uy_mask; uz *= uz_mask

    update_pressure(p, px, py, pz, ux, uy, uz, ab, air, dx, dy, dz, dt, k_air)

    return delta_p_front, delta_p_back

compiled_core_step = torch.compile(fdtd_core_step, mode="max-autotune")




def main():
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args = build_config()
    print(f"Running on Single GPU{RUN_NAME}: sim_time={args.sim_time}s")
    summary, histories, front_frames, back_frames, pressure_frames, volume_frames, t_axis = run_simulation(args)

    if args.save_npy:
        np.save(OUTPUT_NPY, np.asarray(volume_frames, dtype=np.float32))

    if args.save_obs_npy:
        for side in ("front", "back"):
            obs_path = DEFAULT_OUTPUT_DIR / f"{OUTPUT_STEM}_{side}_obs_pressure.npy"
            np.save(obs_path, histories[f"{side}_obs_pressure"].astype(np.float32))
            print(f"Saved un-subsampled {side} observation pressure wave to: {obs_path}")

    if args.save_png:
        save_diagnostic_png(
            OUTPUT_PNG_PATH, t_axis, histories,
            front_frames, back_frames, pressure_frames,
            summary, args.koma_position,
            args.impulse_duration_sec,
        )
    
    # passed, split plane are deleted
    validation_json = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": f"koma force validation  excitation=force  koma={args.koma_position}",
        "summary": summary,
        "metrics": extract_metrics(summary),
    }
    if args.save_json:
        with OUTPUT_JSON_PATH.open("w", encoding="utf-8") as f:
            json.dump(validation_json, f, indent=2)

    # passed, split plane are deleted
    print(json.dumps({
        "koma_position": args.koma_position,
        "front_center_peak_hz": summary["analysis"].get("front_center_peak", {}).get("frequency_hz") if summary["analysis"].get("front_center_peak") else None,
        "back_center_peak_hz": summary["analysis"].get("back_center_peak", {}).get("frequency_hz") if summary["analysis"].get("back_center_peak") else None,
        "summary_json": str(OUTPUT_JSON_PATH) if args.save_json else None,
        "elapsed_sec": summary["elapsed_sec"],
        "metrics": extract_metrics(summary),
    }, indent=2))

if __name__ == "__main__":
    main()
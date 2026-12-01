#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Far-field balloons of the 1.0 s impulse runs (s1, band-limited sinc 150-2000 Hz, FIN 8 mm, shin) at the largest
peak near 1 kHz of the frequency response, r = 0.8 / 1.0 / 1.25 (r = T_b / T_f, geometric mean fixed).
The far field is computed DIRECTLY from the closed-surface data by the Kirchhoff-Helmholtz (KH) integral in the
far-field limit -- no multipole / spherical-harmonic expansion.

  1. peak f0: largest local maximum of the FRONT on-axis transfer |H| (results/obs_spectrum/obs_transfer_imp_300_2000.mat,
     same s1 runs, 1 Hz resolution) in PEAK_BAND.  (The back on-axis transfer has its largest peak at the same bin
     within 1 Hz for all three runs.)
  2. single-frequency DFT of p and u_n at every surface point (155526 points, 4 mm spacing, whole 1.0 s, no window):
         X(f) = sum_n x(n dts) exp(-j 2 pi f n dts)            (numpy rfft convention, time factor exp(+j w t))
     at f0 and f0 +- 1 Hz (sensitivity check).
  3. KH far field (outgoing Green's function exp(-jkR)/(4 pi R), R ~ r - d.x'):
         r p(d) = (j k / 4 pi) sum_i w_i dA exp(j k d.x_i) [ (d.n_i) P_i + rho c U_i ]
     w_i = 1 / (number of faces sharing point i) so box edges / corners are counted once.
  4. I(d) = |r p(d)|^2;  balloon radius = (max(L, -30) + 30) / 30, L = 10 log10(I / I_max)  (30 dB range).
     Also a version with a common reference (max over the three runs; same 1 N drive in all runs).
  5. checks: P_far = (1/2 rho c) int |r p|^2 dOmega  vs  P_surf = (1/2) Re sum P U* w dA   (should be ~ 1);
     DI = 10 log10(I_max / <I>);  F/B = 10 log10(P_front hemisphere (z<0) / P_back hemisphere (z>0)).
Axes: z = front/back (front = -z), y = neck, x = lateral.  Input files are read only.

usage:  python balloon_imp_1s_kh_direct.py              (all three runs)
        python balloon_imp_1s_kh_direct.py --plot-only  (re-plot from results/balloon_imp_1s/balloon_imp_1s.npz)
        python balloon_imp_1s_kh_direct.py --grid       (3 x 3: peaks near 440 / 530 / 1000 Hz x r = 0.8 / 1.0 / 1.25
                                                         -> balloon_imp_1s_grid[_common][_gray].png/.pdf, _grid.txt)
        python balloon_imp_1s_kh_direct.py --grid --plot-only
env:    BAL_MAXFRAMES=N  smoke test on the first N frames
out:    results/balloon_imp_1s/  X_<run>.npz, balloon_imp_1s.npz, balloon_imp_1s.png, balloon_imp_1s_common.png,
        balloon_imp_1s.txt
"""
import os, sys, json, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--base", default=r"C:\Users\sknt0\Box\research\data\sanshin_FDTD")
ap.add_argument("--out", default=os.path.join(ROOT, "results", "balloon_imp_1s"))
ap.add_argument("--obsmat", default=os.path.join(ROOT, "results", "obs_spectrum", "obs_transfer_imp_300_2000.mat"))
ap.add_argument("--freqs", default=None, help="override peak freqs, comma separated, one per run")
ap.add_argument("--plot-only", action="store_true")
ap.add_argument("--selftest", action="store_true", help="analytic two-source check of the KH routine only")
ap.add_argument("--pdf", choices=["raster", "vector", "none"], default="raster",
                help="PDF output (2026-11-10): raster = balloon surface as a PDF_DPI image, text/axes/colour bar vector; "
                     "vector = everything vector (large file); none = PNG only")
ap.add_argument("--pdf-dpi", type=int, default=300, help="resolution of the rasterized balloon surface in the PDF")
ap.add_argument("--grid", action="store_true",
                help="3 x 3 figure: rows = peaks near 440 / 530 / 1000 Hz, columns = r = 0.8 / 1.0 / 1.25")
ap.add_argument("--grid-freqs", default=None,
                help="override the 9 grid peak freqs, comma separated, run-major (r0.8: 440,530,1000-band, r1.0: ..., r1.25: ...)")
args = ap.parse_args()

RUNS = [("r0p8",  "r = 0.8",  "sanshin_force_imp_real_shin50x40mm_fb8mm_s1"),
        ("r1p0",  "r = 1.0",  "sanshin_force_imp_t13p4164k_btr1_real_shin50x40mm_fb8mm_s1"),
        ("r1p25", "r = 1.25", "sanshin_force_imp_t12k_btr1p25_real_shin50x40mm_fb8mm_s1")]
RHO, C0 = 1.2041, 343.0
PEAK_BAND = (900.0, 1200.0)
GRID_BANDS = [(400.0, 480.0), (490.0, 580.0), (900.0, 1200.0)]   # --grid: peak search bands (rows of the figure)
GRID_BAND_NAMES = ["440 Hz", "530 Hz", "1000 Hz"]
DEFAULT_FREQS = (1117.9991, 1052.9992, 1001.9992)   # front on-axis peaks r = 0.8 / 1.0 / 1.25 (used if obsmat is absent)
DF_SENS = 1.0                     # +- this offset [Hz] for the sensitivity check
BLOCK = 256                       # frames per streaming block
NTH, NPH = 91, 180                # direction grid: theta 0..180 deg (2 deg, from +z), phi 0..358 deg (2 deg)
DCHUNK = 256                      # directions per KH chunk
RANGE_DB = 30.0
MAXFR = int(os.environ.get("BAL_MAXFRAMES", "0"))
os.makedirs(args.out, exist_ok=True)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ------------------------------------------------------------------ direction grid and quadrature weights
th = np.linspace(0.0, np.pi, NTH)
ph = np.arange(NPH) * (2*np.pi/NPH)
TH, PH = np.meshgrid(th, ph, indexing="ij")
DIRS = np.stack([np.sin(TH)*np.cos(PH), np.sin(TH)*np.sin(PH), np.cos(TH)], -1).reshape(-1, 3)
wth = np.full(NTH, th[1] - th[0]); wth[[0, -1]] *= 0.5            # trapezoid in theta
DOM = (np.outer(wth*np.sin(th), np.ones(NPH)) * (2*np.pi/NPH)).ravel()   # sum = 4 pi (to O(dth^2))


def face_weights(coords):
    key = np.round(coords / 1e-4).astype(np.int64)
    key = key[:, 0]*10**10 + key[:, 1]*10**5 + key[:, 2]
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return 1.0/cnt[inv]


def kh_far(P, U, coords, normals, wdA, f):
    """r p(d) for all DIRS by the far-field KH integral. P, U: complex (npt,), wdA: weights*area (npt,)."""
    k = 2*np.pi*f/C0
    M = np.stack([RHO*C0*U*wdA, P*normals[:, 0]*wdA, P*normals[:, 1]*wdA, P*normals[:, 2]*wdA], 1).astype(np.complex128)
    cT = coords.T.astype(np.float64)
    out = np.empty(DIRS.shape[0], np.complex128)
    for i0 in range(0, DIRS.shape[0], DCHUNK):
        d = DIRS[i0:i0+DCHUNK]
        ang = k*(d @ cT)                                   # (nd, npt)
        S = np.cos(ang) @ M + 1j*(np.sin(ang) @ M)         # (nd, 4)  = sum exp(jk d.x) M
        out[i0:i0+DCHUNK] = S[:, 0] + d[:, 0]*S[:, 1] + d[:, 1]*S[:, 2] + d[:, 2]*S[:, 3]
    return 1j*k/(4*np.pi)*out


def metrics(a, P, U, wdA):
    I = np.abs(a)**2
    Pfar = (I*DOM).sum()/(2*RHO*C0)
    Psurf = 0.5*float(np.real(P*np.conj(U)) @ wdA)
    DI = 10*np.log10(I.max()/((I*DOM).sum()/DOM.sum()))
    zf = DIRS[:, 2] < -1e-9; zb = DIRS[:, 2] > 1e-9
    FB = 10*np.log10((I*DOM)[zf].sum()/(I*DOM)[zb].sum())
    i_front = np.argmin(DIRS[:, 2]); i_back = np.argmax(DIRS[:, 2])
    FBax = 10*np.log10(I[i_front]/I[i_back])
    dmax = DIRS[np.argmax(I)]
    return dict(Pfar=Pfar, Psurf=Psurf, ratio=Pfar/Psurf, DI=DI, FB=FB, FBax=FBax, dmax=dmax)


# ------------------------------------------------------------------ self test (analytic)
def selftest():
    """two point sources (monopoles) in quadrature, inside a 0.64 m box sampled like the FDTD surface (4 mm)."""
    f = 1100.0; k = 2*np.pi*f/C0; om = 2*np.pi*f
    h, sp = 0.32, 0.004
    g = np.arange(-h, h + sp/2, sp); A, Bm = np.meshgrid(g, g, indexing="ij"); A = A.ravel(); Bm = Bm.ravel()
    cs, ns = [], []
    for ax in range(3):
        for s in (-1, 1):
            c = np.zeros((A.size, 3)); o = [i for i in range(3) if i != ax]
            c[:, ax] = s*h; c[:, o[0]] = A; c[:, o[1]] = Bm
            n = np.zeros_like(c); n[:, ax] = s
            cs.append(c); ns.append(n)
    cs = np.concatenate(cs); ns = np.concatenate(ns)
    src = np.array([[0.0, 0.02, -0.05], [0.03, 0.0, 0.05]]); q = np.array([1.0, -1j*0.7])   # volume velocities
    P = np.zeros(len(cs), complex); U = np.zeros(len(cs), complex)
    for r0, qq in zip(src, q):
        Rv = cs - r0; R = np.linalg.norm(Rv, axis=1); Rh = Rv/R[:, None]
        p = 1j*om*RHO*qq*np.exp(-1j*k*R)/(4*np.pi*R)
        P += p; U += p*(1 + 1/(1j*k*R))/(RHO*C0)*(Rh*ns).sum(1)
    wdA = face_weights(cs)*sp**2
    a = kh_far(P, U, cs, ns, wdA, f)
    ex = sum(1j*om*RHO*qq/(4*np.pi)*np.exp(1j*k*(DIRS @ r0)) for r0, qq in zip(src, q))
    err = np.abs(a - ex).max()/np.abs(ex).max()
    m = metrics(a, P, U, wdA); me = metrics(ex, P, U, wdA)
    log(f"selftest: max|KH - exact|/max|exact| = {err:.2e}; F/B KH {m['FB']:+.3f} dB exact {me['FB']:+.3f} dB; "
        f"P_far/P_surf = {m['ratio']:.4f}")
    return err


if args.selftest:
    selftest(); sys.exit(0)


# ------------------------------------------------------------------ peak frequencies
def peak_freqs():
    if args.freqs:
        return [float(x) for x in args.freqs.split(",")]
    if not os.path.exists(args.obsmat):
        # values found by this script from obs_transfer_imp_300_2000.mat on the user's PC (2026-11-03)
        log(f"  {args.obsmat} not found -> using DEFAULT_FREQS {DEFAULT_FREQS}")
        return list(DEFAULT_FREQS)
    import scipy.io as sio
    from scipy.signal import find_peaks
    d = sio.loadmat(args.obsmat, squeeze_me=True, struct_as_record=False)
    H, fr = d["H"], d["fs_"]
    out = []
    for i in range(3):
        sel = (fr >= PEAK_BAND[0]) & (fr <= PEAK_BAND[1]); y = H[i].front[sel]; ff = fr[sel]
        pk, _ = find_peaks(y); j = pk[np.argmax(y[pk])]
        out.append(float(ff[j])); log(f"  {RUNS[i][1]}: front peak {ff[j]:.4f} Hz ({y[j]:.1f} dB)")
    return out


# ------------------------------------------------------------------ streaming single-bin DFT
def dft_run(tag, F):
    meta = json.load(open(os.path.join(args.base, tag + "_farfield_surface.json")))
    dts = float(meta["dt_surface_sec"])
    p = np.load(os.path.join(args.base, tag + "_farfield_surface_p.npy"), mmap_mode="r")
    u = np.load(os.path.join(args.base, tag + "_farfield_surface_un.npy"), mmap_mode="r")
    nfr, npt = p.shape
    if MAXFR: nfr = min(nfr, MAXFR)
    F = np.asarray(F, float)
    XP = np.zeros((len(F), npt), np.complex128); XU = np.zeros_like(XP)
    t0 = time.time()
    for n0 in range(0, nfr, BLOCK):
        n1 = min(n0 + BLOCK, nfr)
        E = np.exp(-2j*np.pi*np.outer(F, np.arange(n0, n1)*dts))          # (nf, nb)
        XP += E @ np.asarray(p[n0:n1], dtype=np.float64)
        XU += E @ np.asarray(u[n0:n1], dtype=np.float64)
        if (n0//BLOCK) % 10 == 0:
            log(f"    DFT {n0}/{nfr}  {time.time()-t0:.0f}s")
    log(f"    DFT done {nfr} frames x {npt} pts, {time.time()-t0:.0f}s")
    return XP, XU, dts, nfr


# ------------------------------------------------------------------ 3 x 3 grid: (440 / 530 / 1000 Hz peaks) x (r = 0.8 / 1.0 / 1.25)
def grid_peak_freqs():
    """peak f0 [run][band]: largest local max of the front on-axis spectrum in each GRID_BANDS band.
    Source: obsmat (transfer |H|) if present, else |FFT| of <tag>_front_obs_pressure.npy (1 Hz resolution, 1.0 s)."""
    from scipy.signal import find_peaks
    if args.grid_freqs:
        v = [float(x) for x in args.grid_freqs.split(",")]
        assert len(v) == 9, "--grid-freqs needs 9 values (run-major: r0.8 x3 bands, r1.0 x3, r1.25 x3)"
        return [v[3*i:3*i+3] for i in range(3)]
    spec = []
    if os.path.exists(args.obsmat):
        import scipy.io as sio
        d = sio.loadmat(args.obsmat, squeeze_me=True, struct_as_record=False)
        spec = [(d["fs_"], d["H"][i].front) for i in range(3)]
        src = os.path.basename(args.obsmat)
    else:
        for run, lab, tag in RUNS:
            p = np.load(os.path.join(args.base, tag + "_front_obs_pressure.npy")).astype(np.float64)
            dt = json.load(open(os.path.join(args.base, tag + "_summary.json")))["summary"]["params"]["dt"]
            spec.append((np.fft.rfftfreq(len(p), dt), 20*np.log10(np.abs(np.fft.rfft(p)) + 1e-30)))
        src = "front_obs_pressure.npy"
    out = []
    for i, (fr, y) in enumerate(spec):
        row = []
        for (bl, bh), bname in zip(GRID_BANDS, GRID_BAND_NAMES):
            sel = (fr >= bl) & (fr <= bh); yy = y[sel]; ff = fr[sel]
            pk, _ = find_peaks(yy); j = pk[np.argmax(yy[pk])]
            row.append(float(ff[j]))
            log(f"  {RUNS[i][1]} / {bname}: front peak {ff[j]:.4f} Hz  ({src})")
        out.append(row)
    return out


def run_grid():
    NPZG = os.path.join(args.out, "balloon_imp_1s_grid.npz")
    if not args.plot_only:
        err = selftest()
        assert err < 1e-2, "KH self test failed"
        F0 = grid_peak_freqs()
        A_all, F_all, lines = [], [], ["# 1.0 s impulse runs (s1): KH far field at the peaks near 440 / 530 / 1000 Hz",
                                       "# run  band  f [Hz] | DI [dB] | F/B hemisphere [dB] | F/B on axis [dB] | "
                                       "P_far/P_surf | direction of max (x, y, z; front = -z)"]
        for (run, lab, tag), f0s in zip(RUNS, F0):
            log(f"{run}: {tag}  f0 = {np.round(f0s, 3)} Hz")
            coords = np.load(os.path.join(args.base, tag + "_farfield_surface_coords.npy")).astype(np.float64)
            normals = np.load(os.path.join(args.base, tag + "_farfield_surface_normals.npy")).astype(np.float64)
            meta = json.load(open(os.path.join(args.base, tag + "_farfield_surface.json")))
            wdA = face_weights(coords)*float(meta["surface_element_area_m2"])
            F = list(f0s)                                    # one DFT bin per band (centre only)
            xf = os.path.join(args.out, f"X_{run}_grid.npz")
            if os.path.exists(xf) and not MAXFR and np.allclose(np.load(xf)["F"], F):
                zz = np.load(xf); XP, XU = zz["XP"], zz["XU"]
            else:
                XP, XU, dts, nfr = dft_run(tag, F)
                if not MAXFR:
                    np.savez(xf, XP=XP.astype(np.complex64), XU=XU.astype(np.complex64), F=np.array(F), nfr=nfr, dts=dts)
            A = []
            for j, (f, bname) in enumerate(zip(F, GRID_BAND_NAMES)):
                a = kh_far(XP[j], XU[j], coords, normals, wdA, f); A.append(a)
                m = metrics(a, XP[j], XU[j], wdA)
                s = (f"{run:6s} {bname:>7s} {f:9.3f} | {m['DI']:5.2f} | {m['FB']:+6.2f} | {m['FBax']:+6.2f} | "
                     f"{m['ratio']:.4f} | {np.round(m['dmax'], 2)}")
                log("   ", s); lines.append(s)
            A_all.append(np.array(A)); F_all.append(F)
        np.savez(NPZG, A=np.array(A_all), F=np.array(F_all), labs=np.array([r[1] for r in RUNS]),
                 bands=np.array(GRID_BAND_NAMES), maxfr=MAXFR)
        if MAXFR: lines.insert(0, f"# SMOKE TEST: first {MAXFR} frames only")
        open(os.path.join(args.out, "balloon_imp_1s_grid.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    # ---- plot: rows = bands (440 / 530 / 1000 Hz), columns = r (0.8 / 1.0 / 1.25)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm, colors
    zg = np.load(NPZG)
    A, F, labs, bands = zg["A"], zg["F"], zg["labs"], zg["bands"]   # A: (run, band, ndir), F: (run, band)
    I = np.abs(A)**2
    TH2 = np.concatenate([TH, TH[:, :1]], 1); PH2 = np.concatenate([PH, PH[:, :1] + 2*np.pi], 1)
    norm = colors.Normalize(-RANGE_DB, 0)
    g = np.linspace(0.15, 0.90, 256)
    cmaps = {"": cm.viridis, "_gray": colors.ListedColormap(np.stack([g, g, g], 1))}
    plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})
    # own = each balloon normalised by its own max; common = common reference within each frequency row
    for (suf, cmap), mode in [(c, m) for c in cmaps.items() for m in ("own", "common")]:
        fig = plt.figure(figsize=(16, 16))
        for b in range(3):                     # row
            Irow = I[:, b].max()
            for i in range(3):                 # column
                Ii = I[i, b].reshape(NTH, NPH); Ii = np.concatenate([Ii, Ii[:, :1]], 1)
                L = 10*np.log10(Ii/(Ii.max() if mode == "own" else Irow))
                Lc = np.maximum(L, -RANGE_DB); R = (Lc + RANGE_DB)/RANGE_DB
                X = R*np.sin(TH2)*np.cos(PH2); Y = R*np.sin(TH2)*np.sin(PH2); Z = R*np.cos(TH2)
                ax = fig.add_subplot(3, 3, 3*b + i + 1, projection="3d")
                surf = ax.plot_surface(-Z, X, Y, facecolors=cmap(norm(Lc)), rstride=1, cstride=1, linewidth=0,
                                       antialiased=False, shade=False)
                surf.set_rasterized(args.pdf == "raster")
                for v, txt in [((1.25, 0, 0), "Front (-z)"), ((0, 1.25, 0), "Lateral x"), ((0, 0, 1.25), "Neck y")]:
                    ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color="0.35", lw=0.9)
                    ax.text(*[1.08*c for c in v], txt, fontsize=10)
                ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1))
                ax.set_axis_off(); ax.view_init(elev=20, azim=-60)
                ttl = (f"{labs[i]}\n" if b == 0 else "") + f"{F[i, b]:.0f} Hz"
                if mode == "common": ttl += f"  (max {10*np.log10(I[i, b].max()/Irow):+.1f} dB)"
                ax.set_title(ttl, fontsize=14 if b == 0 else 12)
        # row labels on the left
        for b in range(3):
            fig.text(0.06, 0.80 - 0.29*b, str(bands[b]), fontsize=17, fontweight="bold", ha="center", va="center",
                     rotation=90)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=fig.axes, shrink=0.4, pad=0.04)
        cb.set_label("10 log10(I / I_max) [dB]" if mode == "own" else "10 log10(I / I_max,row) [dB]")
        name = ("balloon_imp_1s_grid" if mode == "own" else "balloon_imp_1s_grid_common") + suf + ".png"
        fig.savefig(os.path.join(args.out, name), dpi=150, bbox_inches="tight")
        log("saved", name)
        if args.pdf != "none":
            pname = name.replace(".png", ".pdf")
            fig.savefig(os.path.join(args.out, pname), dpi=args.pdf_dpi, bbox_inches="tight")
            log("saved", pname)
        plt.close(fig)


if args.grid:
    run_grid(); sys.exit(0)


# ------------------------------------------------------------------ main computation
NPZ = os.path.join(args.out, "balloon_imp_1s.npz")
if not args.plot_only:
    err = selftest()
    assert err < 1e-2, "KH self test failed"
    F0 = peak_freqs()
    A_all, F_all, rows = [], [], []
    for (run, lab, tag), f0 in zip(RUNS, F0):
        log(f"{run}: {tag}  f0 = {f0:.4f} Hz")
        coords = np.load(os.path.join(args.base, tag + "_farfield_surface_coords.npy")).astype(np.float64)
        normals = np.load(os.path.join(args.base, tag + "_farfield_surface_normals.npy")).astype(np.float64)
        meta = json.load(open(os.path.join(args.base, tag + "_farfield_surface.json")))
        wdA = face_weights(coords)*float(meta["surface_element_area_m2"])
        F = [f0 - DF_SENS, f0, f0 + DF_SENS]
        xf = os.path.join(args.out, f"X_{run}.npz")
        if os.path.exists(xf) and not MAXFR:
            z = np.load(xf); XP, XU = z["XP"], z["XU"]; assert np.allclose(z["F"], F)
        else:
            XP, XU, dts, nfr = dft_run(tag, F)
            if not MAXFR:
                np.savez(xf, XP=XP.astype(np.complex64), XU=XU.astype(np.complex64), F=np.array(F), nfr=nfr, dts=dts)
        A = []
        for j, f in enumerate(F):
            t0 = time.time()
            a = kh_far(XP[j], XU[j], coords, normals, wdA, f); A.append(a)
            m = metrics(a, XP[j], XU[j], wdA)
            log(f"    KH {f:8.3f} Hz: DI {m['DI']:5.2f} dB  F/B(hemi) {m['FB']:+6.2f} dB  F/B(axis) {m['FBax']:+6.2f} dB  "
                f"P_far/P_surf {m['ratio']:.4f}  max dir {np.round(m['dmax'],2)}  ({time.time()-t0:.0f}s)")
            rows.append((run, f, j - 1, m))
        A_all.append(np.array(A)); F_all.append(F)
    np.savez(NPZ, A=np.array(A_all), F=np.array(F_all), th=th, ph=ph, runs=np.array([r[0] for r in RUNS]),
             labs=np.array([r[1] for r in RUNS]), maxfr=MAXFR)
    # text summary
    Iref = max((np.abs(A[1])**2).max() for A in A_all)
    lines = ["# 1.0 s impulse runs (s1): far field by direct KH integral (no multipole expansion)",
             "# run  offset  f [Hz] | DI [dB] | F/B hemisphere [dB] | F/B on axis [dB] | P_far/P_surf | "
             "max level re common max [dB] | direction of max (x, y, z; front = -z)"]
    for run, f, off, m in rows:
        a = A_all[[r[0] for r in RUNS].index(run)][off + 1]
        Lmax = 10*np.log10((np.abs(a)**2).max()/Iref)
        lines.append(f"{run:6s} {off:+d} {f:9.3f} | {m['DI']:5.2f} | {m['FB']:+6.2f} | {m['FBax']:+6.2f} | "
                     f"{m['ratio']:.4f} | {Lmax:+6.2f} | {np.round(m['dmax'], 2)}")
    if MAXFR: lines.insert(0, f"# SMOKE TEST: first {MAXFR} frames only")
    open(os.path.join(args.out, "balloon_imp_1s.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------ plots
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
z = np.load(NPZ)
A, F, labs = z["A"], z["F"], z["labs"]
I = np.abs(A[:, 1])**2                                  # centre bin, (3, ndir)
Iref = I.max()
TH2 = np.concatenate([TH, TH[:, :1]], 1); PH2 = np.concatenate([PH, PH[:, :1] + 2*np.pi], 1)
norm = colors.Normalize(-RANGE_DB, 0)
# grey version for monochrome printing (2026-11-06): -30 dB -> grey 0.15 (dark), 0 dB -> grey 0.90 (light),
# i.e. same light/dark order as viridis. Set GREY_LOUD_DARK = True for the reverse (0 dB dark).
GREY_LOUD_DARK = False
g = np.linspace(0.15, 0.90, 256)[::-1] if GREY_LOUD_DARK else np.linspace(0.15, 0.90, 256)
CMAPS = {"": cm.viridis, "_gray": colors.ListedColormap(np.stack([g, g, g], 1))}
plt.rcParams.update({"font.size": 13, "pdf.fonttype": 42})   # TrueType fonts in PDF (not Type 3)
for (suf, cmap), mode in [(c, m) for c in CMAPS.items() for m in ("own", "common")]:
    fig = plt.figure(figsize=(17.5, 6))
    for i in range(3):
        Ii = I[i].reshape(NTH, NPH); Ii = np.concatenate([Ii, Ii[:, :1]], 1)
        L = 10*np.log10(Ii/(Ii.max() if mode == "own" else Iref))
        Lc = np.maximum(L, -RANGE_DB); R = (Lc + RANGE_DB)/RANGE_DB
        X = R*np.sin(TH2)*np.cos(PH2); Y = R*np.sin(TH2)*np.sin(PH2); Z = R*np.cos(TH2)
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        surf = ax.plot_surface(-Z, X, Y, facecolors=cmap(norm(Lc)), rstride=1, cstride=1, linewidth=0,
                               antialiased=False, shade=False)
        surf.set_rasterized(args.pdf == "raster")      # only affects vector outputs (PDF); PNG is unchanged
        for v, txt in [((1.25, 0, 0), "Front (-z)"), ((0, 1.25, 0), "Lateral x"), ((0, 0, 1.25), "Neck y")]:
            ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color="0.35", lw=0.9)
            ax.text(*[1.08*c for c in v], txt, fontsize=11)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect((1, 1, 1)); ax.set_axis_off()
        ax.view_init(elev=20, azim=-60)
        ttl = f"{labs[i]},  {F[i, 1]:.0f} Hz"
        if mode == "common": ttl += f"\nmax {10*np.log10(I[i].max()/Iref):+.1f} dB"
        ax.set_title(ttl, fontsize=15)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.6, pad=0.06)
    cb.set_label("10 log10(I / I_max) [dB]" if mode == "own" else "10 log10(I / I_max,all) [dB]")
    name = ("balloon_imp_1s" if mode == "own" else "balloon_imp_1s_common") + suf + ".png"
    fig.savefig(os.path.join(args.out, name), dpi=150, bbox_inches="tight")
    log("saved", name)
    if args.pdf != "none":
        pname = name.replace(".png", ".pdf")
        fig.savefig(os.path.join(args.out, pname), dpi=args.pdf_dpi, bbox_inches="tight")
        log("saved", pname, f"({args.pdf}, {os.path.getsize(os.path.join(args.out, pname))/1e3:.0f} kB)")
    plt.close(fig)

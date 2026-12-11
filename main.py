import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import k0

rng = np.random.default_rng(1)
N = 1_000_000
SIGMA_X = 50.0                 # um, e-beam rms size (Tang Table I)
W_G = 2 * 100.0                # um, Gaussian field radius (rms intensity size 100 um)
W_LG = np.sqrt(2) * 325.0      # um, LG field radius (LG01 ring radius 325 um)
TARGET, INIT, BIN = 30.0, 3.0, 2.9   # keV

gauss = lambda x, y, w: np.exp(-(x**2 + y**2) / w**2) + 0j
lg = lambda x, y, w, l: ((x + 1j*y) / w)**l * np.exp(-(x**2 + y**2) / w**2)

# name: (E_x field, fraction of total laser power in x-polarization)
MODES = {
    "Gaussian, linear":  (lambda x, y: gauss(x, y, W_G), 1.0),
    "LG01, linear":      (lambda x, y: lg(x, y, W_LG, 1), 1.0),
    "LG01, circular":    (lambda x, y: lg(x, y, W_LG, 1), 0.5),
    "LG02, linear":      (lambda x, y: lg(x, y, W_LG, 2), 1.0),
}

_g = np.linspace(-8 * W_LG, 8 * W_LG, 1201); _X, _Y = np.meshgrid(_g, _g); _dA = (_g[1] - _g[0])**2
def normalize(f, frac):          # total laser power = 1 for every mode
    p = np.sum(np.abs(f(_X, _Y))**2) * _dA
    return lambda x, y: f(x, y) * np.sqrt(frac / p)

def sample(Ex, n=N):
    x = rng.normal(0, SIGMA_X, n); y = rng.normal(0, SIGMA_X, n)
    return np.real(Ex(x, y) * np.exp(-1j * rng.uniform(0, 2*np.pi, n)))

def r2_fit(d):
    bins = np.arange(-200, 200 + BIN, BIN)
    h, e = np.histogram(d, bins=bins, density=True); c = 0.5 * (e[1:] + e[:-1])
    f = lambda x, a, m, s: a * np.exp(-(x - m)**2 / (2 * s**2))
    p, _ = curve_fit(f, c, h, p0=[h.max(), 0, d.std()])
    return 1 - np.sum((h - f(c, *p))**2) / np.sum((h - h.mean())**2)

measured = lambda d: d + rng.normal(0, INIT, d.size)
kurt = lambda d: np.mean(d**4) / np.mean(d**2)**2

if __name__ == "__main__":
    modes = {k: normalize(f, fr) for k, (f, fr) in MODES.items()}
    ref_rms = None; samples = {}
    print(f"{'mode':18s} {'P/P_G':>8s} {'R2 ideal':>8s} {'R2 meas':>8s} {'kurt':>6s}")
    for k, Ex in modes.items():
        d = sample(Ex); rms = d.std(); ref_rms = ref_rms or rms
        d = d / rms * TARGET; samples[k] = d
        print(f"{k:18s} {(ref_rms/rms)**2:8.1f} {r2_fit(d):8.3f} {r2_fit(measured(d)):8.3f} {kurt(d):6.2f}")
    BG, BLG = W_G / 2 / SIGMA_X, 325.0 / SIGMA_X
    print("Li et al. Eq. 13 LG01/Gauss power ratio:", (2 + BLG**2)**2 / (4 * (1 + BG**2)))

    # Fig. 1
    plt.rcParams.update({"font.family": "serif", "font.size": 6.5, "axes.linewidth": 0.6,
                         "mathtext.fontset": "dejavuserif"})
    C1, C2, C3, CE = "#1f4e9c", "#c2410c", "#2f7d4f", "#9ca3af"
    fig, ax = plt.subplots(1, 4, figsize=(5.24, 1.6), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    x = np.linspace(-700, 700, 1401)
    ax[0].fill_between(x, 0, np.exp(-x**2 / (2*SIGMA_X**2)), color=CE, alpha=0.45, lw=0)
    ax[0].plot(x, np.exp(-x**2 / W_G**2), C1, lw=1.1)
    for l, col in [(1, C2), (2, C3)]:
        f = np.abs(x / W_LG)**l * np.exp(-x**2 / W_LG**2); ax[0].plot(x, f / f.max(), col, lw=1.1)
    ax[0].text(0, 1.06, "Gaussian", color=C1, ha="center", fontsize=5.8)
    ax[0].text(-330, 1.06, "LG$_{01}$", color=C2, ha="center", fontsize=5.8)
    ax[0].text(520, 1.06, "LG$_{02}$", color=C3, ha="center", fontsize=5.8)
    ax[0].annotate("electrons", xy=(-55, 0.15), xytext=(-530, 0.1), color="#4b5563", fontsize=5.8,
                   ha="center", va="center", arrowprops=dict(arrowstyle="-", color="#4b5563", lw=0.5))
    ax[0].set_xlabel("x (µm)"); ax[0].set_ylabel("field |E$_x$| (norm.)")
    ax[0].set_ylim(0, 1.2); ax[0].set_xlim(-700, 700); ax[0].set_title("(a)", fontsize=7, loc="left")
    z = np.linspace(-3.5, 3.5, 601)
    panels = [(ax[1], "Gaussian, linear", C1, "(b) Gaussian"),
              (ax[2], "LG01, linear", C2, "(c) LG$_{01}$"),
              (ax[3], "LG02, linear", C3, "(d) LG$_{02}$")]
    for a_, k, col, ttl in panels:
        d = samples[k] / samples[k].std()
        a_.hist(d, bins=140, range=(-3.5, 3.5), density=True, color=col, alpha=0.45, lw=0)
        a_.set_xlabel("kick / rms kick"); a_.set_xticks([-2, 0, 2]); a_.set_yticks([]); a_.set_title(ttl, fontsize=7, loc="left")
        a_.set_xlim(-3.5, 3.5)
    zz = np.linspace(-1.414, 1.414, 600)
    ax[1].plot(zz, 1 / (np.pi * np.sqrt(2 - zz**2)), "k", lw=0.8, label="arcsine")
    ax[1].set_ylim(0, 0.9)
    ax[2].plot(z, np.exp(-z**2/2) / np.sqrt(2*np.pi), "k", lw=0.8, label="bell curve")
    ax[2].set_ylim(0, 0.5)
    zk = z[np.abs(z) > 0.01]   # product of two independent unit-rms Gaussians
    ax[3].plot(zk, k0(np.abs(zk)) / np.pi, "k", lw=0.8, label="bell × bell")
    ax[3].set_ylim(0, 1.0)
    for a_, t, yy in [(ax[1], "arcsine", 0.8), (ax[2], "bell\ncurve", 0.42), (ax[3], "bell ×\nbell", 0.85)]:
        a_.text(2.6, yy, t, ha="center", va="top", fontsize=5.8)
    for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(pad=0.3, w_pad=0.5)
    plt.savefig("fig1.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("saved fig1.png")
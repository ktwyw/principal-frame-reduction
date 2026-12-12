"""
Highlight image (table-of-contents image) for the Journal of Rheology, revised version (December 2026).

Title: "Shear read along its stress axes gives planar extension", with the scope stated beneath it: "for a broad
class of single-tensor models, not for all fluids".

Top left: steady simple shear of an upper-convected Maxwell (UCM) fluid at Wi = lambda*gdot = 1, with the
conformation ellipse, whose axes are the eigenvectors of c = I + tau/G and whose semi-axes are proportional to the
square roots of its eigenvalues: c11 = 1 + 2 Wi^2, c12 = Wi, c22 = 1, so the principal axis is tilted by chi with
tan(2 chi) = 1/Wi (22.5 degrees) and the eigenvalues are 2 +/- sqrt(2).
Top right: steady planar extension of the same fluid along those axes, at the effective rate
eps_eff = gdot / (2 sqrt(1 + Wi^2)) of the principal-frame reduction, so lambda*eps = 1/(2 sqrt 2). Its conformation
eigenvalues are 1/(1 - 2 lambda eps) and 1/(1 + 2 lambda eps) = 2 +/- sqrt(2): the ellipse is the same (asserted).
The streamlines of planar extension are drawn exactly, as the hyperbolas x'y' = const of the stretching frame,
equally spaced in the stream function. The ellipse is a tensor glyph, drawn once per panel and translucent, so that
it is not read as a particle; the flows are homogeneous, so the state is the same at every point.
Bottom: Fig. 1(a) redrawn from the archived data (Giesekus model, alpha_G = 0.2): steady planar flows of four types
(simple shear, an extension-dominated mixed flow, a rotation-dominated or elliptic flow, and planar extension),
projected onto the stress eigenframe, fall on the first planar extensional viscosity computed independently from
rest. Nothing in the bottom panel is recomputed.

The journal asks for 8.0139 in x 6.2739 in at >= 300 dpi (EPS, TIF or JPEG), so the canvas has exactly that size and
is saved without a tight bounding box, as an RGB TIF.

Run:  python3 highlight_image.py               (writes figures/highlight_image.tif, 2404 x 1882 px, 300 dpi)
      python3 highlight_image.py OUT.tif       (same, to another path)
"""
import io
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyArrowPatch
from PIL import Image

from common import load_json, FIGS

W_IN, H_IN, DPI = 8.0139, 6.2739, 300
BG, FG, SOFT = '#0b1726', '#f2f4f7', '#9fb3c8'
LINE = (1, 1, 1, 0.55)
FIELD = LinearSegmentedColormap.from_list('field', ['#0e2236', '#14476b', '#1f7a8c', '#3fb3a6'])
ELLIPSE = '#f4a261'                 # outline of the glyph
FILL, FILL_ALPHA = '#ff9330', 0.55  # translucent fill: the flow lines stay visible through it
LINE_Z = 3.2                        # flow lines are drawn above the fill
FLOW_COLOURS = {'0.0': '#6fb1ff', '0.3': '#4fd6a3', '-0.3': '#b9a8ff', '1.0': '#ff9a5c'}
TITLE_1 = 'Shear read along its stress axes gives planar extension'
TITLE_2 = 'for a broad class of single-tensor models, not for all fluids'

WI = 1.0
C_SHEAR = np.array([[1 + 2 * WI**2, WI], [WI, 1.0]])               # UCM conformation tensor, steady shear
LAM_EPS = 1.0 / (2.0 * np.sqrt(1.0 + WI**2))                       # lambda * eps at the mapped rate
EIG_EXT = np.array([1 / (1 - 2 * LAM_EPS), 1 / (1 + 2 * LAM_EPS)])   # UCM planar extension

CENTRE, SCALE = (0.0, 0.0), 0.30    # one glyph per panel
SHEAR_ROWS = [-0.88, -0.56, 0.56, 0.88]


def ucm_ellipses():
    w, v = np.linalg.eigh(C_SHEAR)
    chi = np.arctan2(v[1, 1], v[0, 1]) % np.pi
    return w[::-1], chi, EIG_EXT


def style():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
                         'font.size': 14, 'savefig.bbox': 'standard', 'savefig.pad_inches': 0.0,
                         'savefig.facecolor': BG, 'figure.facecolor': BG, 'legend.frameon': False})


def inside_ellipse(p, eig, angle, grow=1.0):
    a, b = grow * SCALE * np.sqrt(eig[0]), grow * SCALE * np.sqrt(eig[1])
    c, s = np.cos(angle), np.sin(angle)
    dx, dy = p[:, 0] - CENTRE[0], p[:, 1] - CENTRE[1]
    return ((c * dx + s * dy) / a)**2 + ((-s * dx + c * dy) / b)**2 <= 1


def arrow(ax, p, d, size=11):
    d = d / np.hypot(*d)
    ax.add_patch(FancyArrowPatch(p - 0.02 * d, p + 0.02 * d, arrowstyle='-|>', mutation_scale=size, shrinkA=0,
                                 shrinkB=0, color=(1, 1, 1, 0.8), lw=0, zorder=2))


def background(ax, U, V):
    x = np.linspace(-1, 1, 400)
    X, Y = np.meshgrid(x, x)
    ax.imshow(np.hypot(U(X, Y), V(X, Y)), extent=(-1, 1, -1, 1), origin='lower', cmap=FIELD,
              interpolation='bilinear', zorder=0)


def frame(ax, label, fs):
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(SOFT)
        sp.set_linewidth(0.8)
    ax.text(0.5, -0.045, label, transform=ax.transAxes, ha='center', va='top', fontsize=fs, color=FG)


def glyph(ax, eig, angle):
    """Conformation ellipse: translucent fill, orange outline and its principal axes."""
    a, b = SCALE * np.sqrt(eig[0]), SCALE * np.sqrt(eig[1])
    x0, y0 = CENTRE
    ax.add_patch(Ellipse((x0, y0), 2 * a, 2 * b, angle=np.degrees(angle), facecolor=FILL, alpha=FILL_ALPHA,
                         edgecolor='none', zorder=3))
    ax.add_patch(Ellipse((x0, y0), 2 * a, 2 * b, angle=np.degrees(angle), facecolor='none', edgecolor=ELLIPSE,
                         lw=2.0, zorder=3.5))
    for ang, L in ((angle, a * 0.97), (angle + np.pi / 2, b * 0.95)):
        ax.plot([x0 - L * np.cos(ang), x0 + L * np.cos(ang)], [y0 - L * np.sin(ang), y0 + L * np.sin(ang)],
                color=BG, lw=1.6, zorder=4)


def shear_panel(ax, eig, chi, fs):
    background(ax, lambda X, Y: Y, lambda X, Y: 0 * X)
    for yl in np.linspace(-0.95, 0.95, 20):
        ax.plot([-1, 1], [yl, yl], color=(1, 1, 1, 0.35), lw=0.8, zorder=LINE_Z)
    ys, xs = np.array(SHEAR_ROWS), np.array([-0.62, 0.0, 0.62])
    XQ, YQ = np.meshgrid(xs, ys)
    ax.quiver(XQ - 0.2 * YQ, YQ, 0.4 * YQ, 0 * YQ, angles='xy', scale_units='xy', scale=1, color=FG,
              width=0.008, headwidth=3.5, headlength=4, zorder=2)
    glyph(ax, eig, chi)
    frame(ax, 'simple shear', fs)


def extension_panel(ax, eig, chi, fs, dpsi=0.075, margin=0.9):
    """Planar extension stretching along chi: in the stretching frame u' = x', v' = -y', stream function x'y'."""
    c, s = np.cos(chi), np.sin(chi)
    to_lab = lambda xp, yp: np.column_stack([c * xp - s * yp, s * xp + c * yp])
    U = lambda X, Y: c * (c * X + s * Y) + s * (-s * X + c * Y)
    V = lambda X, Y: s * (c * X + s * Y) - c * (-s * X + c * Y)
    background(ax, U, V)
    t = np.linspace(-9, 9, 6001)
    curves = []
    for psi in np.arange(dpsi / 2, 1.0, dpsi):
        r = np.sqrt(psi)
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            curves.append((sx * r * np.exp(t), sy * r * np.exp(-t)))
    for sgn in (1, -1):                                  # the two separatrices through the stagnation point
        curves.append((sgn * 1e-3 * np.exp(t), 0 * t))
        curves.append((0 * t, sgn * 1e-3 * np.exp(-t)))
    for xp, yp in curves:
        p = to_lab(xp, yp)
        vis = (np.abs(p[:, 0]) <= 1.02) & (np.abs(p[:, 1]) <= 1.02)
        if not vis.any():
            continue
        ax.plot(p[vis, 0], p[vis, 1], color=LINE, lw=0.9, zorder=LINE_Z, solid_capstyle='round')
        ok = (np.abs(p[:, 0]) < margin) & (np.abs(p[:, 1]) < margin) & ~inside_ellipse(p, eig, chi, grow=1.3)
        if not ok.any():
            continue
        if np.all(yp == 0) or np.all(xp == 0):
            k = np.where(ok)[0][np.argmin(np.abs(np.hypot(p[ok, 0], p[ok, 1]) - 0.82))]
        else:
            k = np.where(ok)[0][np.argmin(np.abs(t[ok]))]
        d = to_lab(np.array([xp[k]]), np.array([-yp[k]]))[0]
        arrow(ax, p[k], d)
    glyph(ax, eig, chi)
    frame(ax, 'planar extension', fs)


def bottom(fig, rec):
    ax = fig.add_axes([0.11, 0.092, 0.855, 0.165])
    ax.set_facecolor(BG)
    tt = np.array(rec['planar'])
    ax.semilogx(tt[:, 0], tt[:, 1], color=FG, lw=1.8, zorder=1)
    marker = {'0.0': 'o', '0.3': 's', '-0.3': '^', '1.0': 'D'}
    names = {'0.0': 'shear', '0.3': 'mixed', '-0.3': 'elliptic', '1.0': 'extension'}
    for al in ('0.0', '0.3', '-0.3', '1.0'):
        p = np.array(rec['flows'][al])
        ax.semilogx(p[:, 1], p[:, 2], marker[al], ms=7, mfc='none', mec=FLOW_COLOURS[al], mew=1.5,
                    label=names[al], zorder=2)
    ax.set_xlim(8e-3, 300)
    ax.set_ylim(3.3, 10.7)
    ax.set_yticks([4, 7, 10])
    ax.set_xlabel(r'rate along the stress axis, $d_1\tau$', fontsize=14, color=FG, labelpad=2)
    ax.set_ylabel(r'$\eta_{P1}/\eta_0$', fontsize=14, color=FG)
    ax.tick_params(colors=FG, labelsize=12, which='both', direction='out', top=False, right=False)
    for name, sp in ax.spines.items():
        sp.set_visible(name in ('left', 'bottom'))
        sp.set_color(SOFT)
    ax.legend(loc='lower right', ncol=2, fontsize=12, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2,
              labelcolor=FG)
    ax.text(0.015, 0.97, 'four flows, one curve', transform=ax.transAxes, ha='left', va='top', fontsize=14, color=FG)


def make(out):
    style()
    rec = load_json('fig1.json')['Giesekus']
    eig_s, chi, eig_e = ucm_ellipses()
    assert np.allclose(eig_s, eig_e)                     # the two conformation ellipses are identical
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    shear_panel(fig.add_axes([0.035, 0.375, 0.41, 0.52]), eig_s, chi, 20)
    extension_panel(fig.add_axes([0.555, 0.375, 0.41, 0.52]), eig_e, chi, 20)
    fig.text(0.5, 0.635, '=', ha='center', va='center', fontsize=54, color=FG)
    fig.text(0.5, 0.970, TITLE_1, ha='center', va='center', fontsize=19, color=FG)
    fig.text(0.5, 0.922, TITLE_2, ha='center', va='center', fontsize=17, color=SOFT)
    bottom(fig, rec)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=DPI)
    plt.close(fig)
    im = Image.open(buf).convert('RGB')                  # flatten: the journal's TIF/JPEG need no alpha channel
    assert im.size == (round(W_IN * DPI), round(H_IN * DPI)), im.size
    kw = {'compression': 'tiff_lzw'} if out.lower().endswith(('.tif', '.tiff')) else {'quality': 95}
    im.save(out, dpi=(DPI, DPI), **kw)


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else f'{FIGS}/highlight_image.tif'
    make(out)
    print('wrote', out)

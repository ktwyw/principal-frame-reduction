"""
Highlight image (table-of-contents image) for the Journal of Rheology submission.

Top left: steady simple shear of an upper-convected Maxwell (UCM) fluid at Wi = lambda*gdot = 1. Streamlines over the
speed field, and the conformation (stress) ellipse, whose axes are the eigenvectors of c = I + tau/G and whose
semi-axes are proportional to the square roots of its eigenvalues: c11 = 1 + 2 Wi^2, c12 = Wi, c22 = 1, so the
principal axis is tilted by chi with tan(2 chi) = 1/Wi (22.5 degrees) and the eigenvalues are 2 +/- sqrt(2).
Top right: steady planar extension of the same fluid along those axes, at the effective rate
eps_eff = gdot / (2 sqrt(1 + Wi^2)) of the principal-frame reduction, so lambda*eps = 1/(2 sqrt 2). Its conformation
eigenvalues are 1/(1 - 2 lambda eps) and 1/(1 + 2 lambda eps) = 2 +/- sqrt(2): the ellipse is the same.
Bottom: the evidence for a nonlinear fluid, redrawn from the archived data of Fig. 1(a) (Giesekus model,
alpha_G = 0.2): steady planar flows of four types, projected onto the stress eigenframe, fall on the first planar
extensional viscosity computed independently from rest. Nothing in the bottom panel is recomputed.

The journal asks for 8.0139 in x 6.2739 in at >= 300 dpi (EPS, TIF or JPEG), so the canvas has exactly that size and
is saved without a tight bounding box, as an RGB TIF.

Run:  python3 highlight_image.py               (writes figures/highlight_image.tif, 2404 x 1882 px, 300 dpi)
      python3 highlight_image.py OUT.tif       (same, to another path)
"""
import io
import sys
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse
from common import setup_matplotlib, load_json, FIGS

W_IN, H_IN, DPI = 8.0139, 6.2739, 300
BG, FG, SOFT = '#0b1726', '#f2f4f7', '#9fb3c8'
FIELD = LinearSegmentedColormap.from_list('field', ['#0e2236', '#14476b', '#1f7a8c', '#3fb3a6'])
ELLIPSE = '#f4a261'
FLOW_COLOURS = {'0.0': '#6fb1ff', '0.3': '#4fd6a3', '-0.3': '#b9a8ff', '1.0': '#ff9a5c'}

WI = 1.0                                                     # lambda * gdot in the shear panel
C_SHEAR = np.array([[1 + 2 * WI**2, WI], [WI, 1.0]])         # UCM conformation tensor in steady simple shear
LAM_EPS = 1.0 / (2.0 * np.sqrt(1.0 + WI**2))                 # lambda * eps_eff
EIG_EXT = np.array([1 / (1 - 2 * LAM_EPS), 1 / (1 + 2 * LAM_EPS)])   # UCM planar extension, stretch and compression


def ucm_ellipses():
    """Eigenvalues and principal angle in shear, and the eigenvalues in planar extension at eps_eff."""
    w, v = np.linalg.eigh(C_SHEAR)
    chi = np.arctan2(v[1, 1], v[0, 1]) % np.pi               # direction of the larger eigenvalue, in [0, pi)
    return w[::-1], chi, EIG_EXT


def _field_panel(ax, U, V, title, shear=False):
    n = 220
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    u, v = U(X, Y), V(X, Y)
    speed = np.hypot(u, v)
    ax.imshow(speed, extent=(-1, 1, -1, 1), origin='lower', cmap=FIELD, interpolation='bilinear', zorder=0)
    if shear:      # streamlines are straight lines; arrows in the free rows between the ellipses show u = gdot y
        for yl in np.linspace(-0.95, 0.95, 20):
            ax.plot([-1, 1], [yl, yl], color=(1, 1, 1, 0.35), lw=0.8, zorder=1)
        ys, xs = np.array([-0.87, -0.29, 0.29, 0.87]), np.array([-0.62, 0.0, 0.62])
        XQ, YQ = np.meshgrid(xs, ys)
        ax.quiver(XQ - 0.2 * YQ, YQ, 0.4 * YQ, 0 * YQ, angles='xy', scale_units='xy', scale=1, color=FG,
                  width=0.008, headwidth=3.5, headlength=4, zorder=2)
    else:
        ax.streamplot(X, Y, u, v, color=(1, 1, 1, 0.55), linewidth=0.9, density=1.05, arrowsize=1.0, zorder=1)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(SOFT)
        sp.set_linewidth(0.8)
    ax.text(0.5, -0.07, title, transform=ax.transAxes, ha='center', va='top', fontsize=20, color=FG)


def _ellipses(ax, eig, angle, scale=0.155):
    a, b = scale * np.sqrt(eig[0]), scale * np.sqrt(eig[1])
    for x0 in (-0.58, 0.0, 0.58):
        for y0 in (-0.58, 0.0, 0.58):
            ax.add_patch(Ellipse((x0, y0), 2 * a, 2 * b, angle=np.degrees(angle), facecolor=ELLIPSE, alpha=0.92,
                                 edgecolor=FG, lw=1.0, zorder=3))
    # principal axes on the central ellipse
    for ang, L in ((angle, a * 0.97), (angle + np.pi / 2, b * 0.95)):
        ax.plot([-L * np.cos(ang), L * np.cos(ang)], [-L * np.sin(ang), L * np.sin(ang)], color=BG, lw=1.3, zorder=4)


def draw_top(fig):
    eig_s, chi, eig_e = ucm_ellipses()
    assert np.allclose(eig_s, eig_e), (eig_s, eig_e)          # the theorem, for the UCM fluid: same principal values

    ax1 = fig.add_axes([0.035, 0.375, 0.41, 0.525])
    _field_panel(ax1, lambda X, Y: Y, lambda X, Y: 0 * X, 'simple shear', shear=True)
    _ellipses(ax1, eig_s, chi)

    c, s = np.cos(chi), np.sin(chi)                          # planar extension along the shear's principal axes
    def U(X, Y):
        xp, yp = c * X + s * Y, -s * X + c * Y
        return c * xp + s * yp

    def V(X, Y):
        xp, yp = c * X + s * Y, -s * X + c * Y
        return s * xp - c * yp

    ax2 = fig.add_axes([0.555, 0.375, 0.41, 0.525])
    _field_panel(ax2, U, V, 'planar extension')
    _ellipses(ax2, eig_e, chi)

    fig.text(0.5, 0.64, '=', ha='center', va='center', fontsize=54, color=FG)
    fig.text(0.5, 0.955, 'Read along its stress axes, shear is planar extension', ha='center', va='center',
             fontsize=19, color=FG)


def draw_bottom(fig, rec):
    ax = fig.add_axes([0.11, 0.098, 0.855, 0.17])
    ax.set_facecolor(BG)
    t = np.array(rec['planar'])
    ax.semilogx(t[:, 0], t[:, 1], color=FG, lw=1.8, zorder=1)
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
    leg = ax.legend(loc='lower right', ncol=2, fontsize=12, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.2,
                    labelcolor=FG)
    ax.text(0.015, 0.97, 'four flows, one curve', transform=ax.transAxes, ha='left', va='top', fontsize=14,
            color=FG)
    return leg


def make(out):
    plt = setup_matplotlib()
    plt.rcParams.update({'savefig.bbox': 'standard', 'savefig.pad_inches': 0.0, 'font.size': 14,
                         'savefig.facecolor': BG, 'figure.facecolor': BG})
    d = load_json('fig1.json')
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    draw_top(fig)
    draw_bottom(fig, d['Giesekus'])
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=DPI)
    from PIL import Image
    im = Image.open(buf).convert('RGB')                      # flatten: the journal's TIF/JPEG need no alpha channel
    assert im.size == (round(W_IN * DPI), round(H_IN * DPI)), im.size
    kw = {'compression': 'tiff_lzw'} if out.lower().endswith(('.tif', '.tiff')) else {'quality': 95}
    im.save(out, dpi=(DPI, DPI), **kw)
    return fig


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else f'{FIGS}/highlight_image.tif'
    make(out)
    print('wrote', out)

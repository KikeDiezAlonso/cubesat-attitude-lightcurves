"""Figuras esquemáticas del artículo (Figs. 1 y 3).

forward_model_diagram.pdf : esquema del modelo fotometrico directo.
attitude_frames.pdf       : marcos LVLH (nadir), inercial y de apuntado solar.

Solo dibujo (no usa datos del servidor). Uso:
    python3 schematic_figures.py  [carpeta_salida]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyBboxPatch, Arc, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 9})

INK = "#2c3e50"
BLUE = "#2f6db3"
ORANGE = "#d9822b"
GREEN = "#3a8a4f"
RED = "#c0392b"
GREY = "#8a96a3"
BOXB = "#e8f1fa"
BOXO = "#fdefe0"
BOXG = "#e7f3e8"


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def arrow(ax, p, d, L, color, lw=1.6, label=None, loff=(0, 0), ha="center", va="center",
          fs=10, ls="-"):
    p = np.asarray(p, float)
    q = p + L * np.asarray(d, float)
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=lw, color=color,
                        linestyle=ls, shrinkA=0, shrinkB=0, zorder=5)
    ax.add_patch(a)
    if label:
        ax.text(q[0] + loff[0], q[1] + loff[1], label, color=color, fontsize=fs,
                ha=ha, va=va, zorder=6)
    return q


def angle_arc(ax, c, d1, d2, r, label, color=INK, loff=0.25, fs=9):
    a1 = np.degrees(np.arctan2(d1[1], d1[0]))
    a2 = np.degrees(np.arctan2(d2[1], d2[0]))
    span = (a2 - a1) % 360
    start = a1
    if span > 180:  # recorrer siempre el arco menor
        start, span = a2, 360 - span
    ax.add_patch(Arc(c, 2 * r, 2 * r, theta1=start, theta2=start + span,
                     color=color, lw=0.9, zorder=4))
    am = np.radians(start + span / 2)
    ax.text(c[0] + (r + loff) * np.cos(am), c[1] + (r + loff) * np.sin(am), label,
            color=color, fontsize=fs, ha="center", va="center", zorder=6)


def box(ax, xy, w, h, text, fc, fs=8.2):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.025",
                                fc=fc, ec=INK, lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
            linespacing=1.35)


# ---------------------------------------------------------------------------
# R2.2: modelo fotometrico directo
# ---------------------------------------------------------------------------
def figura_modelo_directo():
    fig = plt.figure(figsize=(7.4, 4.6))
    ax = fig.add_axes([0.0, 0.0, 0.58, 1.0])
    ax.set_xlim(-2.4, 7.9)
    ax.set_ylim(0.0, 10.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-2.35, 10.25, "(a)", fontsize=10, fontweight="bold", color=INK, va="top")

    def dirv(deg):
        return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])

    fj = np.array([4.1, 6.9])          # centro de la cara j
    th_s, th_n, th_o1, th_o2 = 165.0, 235.0, 225.0, 275.0
    s, nj, o1, o2 = dirv(th_s), dirv(th_n), dirv(th_o1), dirv(th_o2)
    rj = unit(2 * (nj @ s) * nj - s)

    # Tierra y atmosfera
    yg = 1.25
    Rt = 45.0
    ct = np.array([2.5, yg - Rt])
    xs = np.linspace(-2.4, 7.9, 300)
    ys = ct[1] + np.sqrt(Rt ** 2 - (xs - ct[0]) ** 2)
    ax.fill_between(xs, ys, 0, color="#cfd8c4", zorder=1)
    ax.fill_between(xs, ys + 0.75, ys, color="#e3eef8", zorder=0)
    ax.text(6.8, 1.55, "atmosphere\n$k_{\\mathrm{ext}}\\,\\chi(h_a)$", fontsize=7.5,
            color=GREY, ha="center", va="center")

    def suelo(x):
        return ct[1] + np.sqrt(Rt ** 2 - (x - ct[0]) ** 2)

    st = {}
    for a, o in ((1, o1), (2, o2)):
        # interseccion aproximada de la linea de vision con el suelo
        lam = np.linspace(0, 12, 4000)
        p = fj[None, :] + lam[:, None] * o[None, :]
        k = np.argmin(np.abs(p[:, 1] - suelo(p[:, 0])))
        st[a] = p[k]

    # Satelite: cubo de perfil con la cara j abajo a la izquierda
    t = np.array([-nj[1], nj[0]])
    hs = 0.62
    cc = fj - hs * nj
    corners = [cc + hs * (nj + t), cc + hs * (nj - t), cc + hs * (-nj - t), cc + hs * (-nj + t)]
    ax.add_patch(Polygon(corners, closed=True, fc="#dde3ea", ec=INK, lw=1.0, zorder=6))
    ax.plot([corners[0][0], corners[1][0]], [corners[0][1], corners[1][1]], color=RED,
            lw=3.0, zorder=7, solid_capstyle="butt")
    ax.text(cc[0] + 0.1, cc[1] + 0.05, "face $j$\n$A_j$", fontsize=7.5, color=RED,
            ha="center", va="center", zorder=8)
    # rotacion de actitud
    r_at = 1.05
    ax.add_patch(Arc(cc, 2 * r_at, 2 * r_at, theta1=-10, theta2=95, color=INK, lw=0.9, zorder=6))
    ax.annotate("", xy=cc + r_at * dirv(100), xytext=cc + r_at * dirv(93),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=9))
    ax.text(cc[0] + 1.05, cc[1] + 0.95, "attitude $R_c(t)$", fontsize=8, color=INK,
            ha="left", va="center")

    # Sol
    sun = fj + 4.6 * s
    ax.plot([fj[0], sun[0]], [fj[1], sun[1]], ls=(0, (2, 3)), color=ORANGE, lw=0.8, zorder=2)
    ax.add_patch(Circle(sun, 0.42, fc="#f7c948", ec=ORANGE, lw=1.0, zorder=5))
    for k in range(12):
        a = 2 * np.pi * k / 12
        ax.plot(sun[0] + np.array([0.54, 0.75]) * np.cos(a), sun[1] + np.array([0.54, 0.75]) * np.sin(a),
                color=ORANGE, lw=1.0)
    ax.text(sun[0], sun[1] + 0.95, "Sun, $E_{\\odot}$", fontsize=8.5, color=INK,
            ha="center", va="bottom")

    # Estaciones
    for a in (1, 2):
        p = st[a]
        ax.plot([fj[0], p[0]], [fj[1], p[1]], ls=(0, (2, 3)), color=BLUE, lw=0.8, zorder=2)
        ax.add_patch(Polygon([p + [-0.24, 0], p + [0.24, 0], p + [0, 0.34]], closed=True,
                             fc=INK, ec=INK, zorder=6))
        ax.text(p[0], p[1] - 0.18, f"Obs{a}", fontsize=8.5, color=INK, ha="center", va="top")
    mid = 0.55 * (fj + st[1])
    ax.text(mid[0] - 0.25, mid[1] + 0.1, "$d_1$", fontsize=8.5, color=BLUE, ha="right")

    # elevacion en Obs1
    p = st[1]
    g = unit([1.0, -(p[0] - ct[0]) / (p[1] - ct[1])])
    ax.plot([p[0], p[0] + 1.4 * g[0]], [p[1], p[1] + 1.4 * g[1]], color=GREY, lw=0.8, zorder=3)
    angle_arc(ax, p, g, -o1, 1.0, "$h_1$", color=GREY, loff=0.25, fs=8)

    # Lobulos: difuso (Lambert, circulo tangente) y especular (Phong)
    ang = np.linspace(-np.pi / 2, np.pi / 2, 200)
    rd = 1.1
    ax.fill(fj[0] + rd * np.cos(ang) * np.cos(ang + np.radians(th_n)),
            fj[1] + rd * np.cos(ang) * np.sin(ang + np.radians(th_n)),
            fc="#c9dcef", ec=BLUE, lw=0.6, alpha=0.85, zorder=3)
    br = np.arctan2(rj[1], rj[0])
    ang2 = np.linspace(-0.9, 0.9, 300)
    lob = 2.3 * np.clip(np.cos(ang2), 0, None) ** 20
    ax.fill(fj[0] + lob * np.cos(ang2 + br), fj[1] + lob * np.sin(ang2 + br),
            fc="#f6d3c7", ec=RED, lw=0.6, alpha=0.85, zorder=3)
    q = fj + 2.45 * rj
    ax.text(q[0] + 0.15, q[1] + 0.05, "specular\nlobe, $S_{a,j}$", fontsize=7.5, color=RED,
            ha="left", va="center")
    q = fj + 1.5 * dirv(253)
    ax.text(q[0], q[1], "diffuse\nlobe, $D_{a,j}$", fontsize=7.5, color=BLUE,
            ha="center", va="top", zorder=8)

    # Vectores unitarios
    arrow(ax, fj, s, 2.1, ORANGE, label="$\\mathbf{s}$", loff=(0.0, 0.25))
    arrow(ax, fj, nj, 1.3, RED, label="$\\mathbf{n}_j$", loff=(0.22, -0.12))
    arrow(ax, fj, rj, 1.9, RED, lw=1.1, ls="--", label="$\\mathbf{r}_j$", loff=(0.15, 0.22))
    arrow(ax, fj, o1, 2.6, BLUE, label="$\\mathbf{o}_1$", loff=(-0.28, 0.08))
    arrow(ax, fj, o2, 2.6, BLUE, label="$\\mathbf{o}_2$", loff=(0.3, 0.05))

    angle_arc(ax, fj, s, o1, 1.25, "$\\phi_1$", color=INK, loff=0.25)
    angle_arc(ax, fj, o1, o2, 2.35, "$\\beta$", color=INK, loff=0.22)

    # -----------------------------------------------------------------------
    # Panel (b): cadena de calculo
    bx = fig.add_axes([0.60, 0.0, 0.40, 1.0])
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    bx.text(0.0, 0.985, "(b)", fontsize=10, fontweight="bold", color=INK, va="top")
    pasos = [
        ("Orbit (TLE), Sun, stations\n$\\mathbf{r},\\ \\mathbf{s},\\ \\mathbf{o}_a,\\ d_a,\\ h_a$", BOXB),
        ("Attitude law and pointing error\n$\\mathbf{n}_j(t)=R_c(t)\\,\\mathbf{n}_{b,j}$", BOXB),
        ("Lit and visible faces\n$\\mu_{s,j}>0,\\ \\mu_{o,a,j}>0$", BOXB),
        ("Diffuse + specular reflection\n$D_{a,j}+S_{a,j}$  ($\\rho_d,\\ \\rho_s,\\ \\alpha$)", BOXB),
        ("Flux and magnitude\n$F_a\\ \\rightarrow\\ m_a$ + extinction", BOXO),
        ("Noise $\\sigma_m(m_a)$, filters\nchannels $\\Delta m_a,\\ \\cos\\phi_a$", BOXG),
    ]
    h = 0.105
    gap = 0.036
    y = 0.93 - h
    for i, (txt, fc) in enumerate(pasos):
        box(bx, (0.06, y), 0.90, h, txt, fc)
        if i < len(pasos) - 1:
            bx.annotate("", xy=(0.51, y - gap + 0.004), xytext=(0.51, y - 0.004),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=9))
        y -= h + gap
    bx.text(0.51, 0.06, "computed for each station $a=1,2$\nfrom the same attitude history",
            ha="center", va="center", fontsize=7.5, color=GREY, style="italic")

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/forward_model_diagram.{ext}", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# R2.5: marcos LVLH, inercial y solar
# ---------------------------------------------------------------------------
def rect2d(ax, c, zdir, L, W, **kw):
    z = unit(zdir)
    x = np.array([-z[1], z[0]])
    pts = [c + L / 2 * z + W / 2 * x, c + L / 2 * z - W / 2 * x,
           c - L / 2 * z - W / 2 * x, c - L / 2 * z + W / 2 * x]
    ax.add_patch(Polygon(pts, closed=True, **kw))


def into_page(ax, p, r=0.07, color=GREEN, label=None, loff=(0.12, 0.1)):
    ax.add_patch(Circle(p, r, fc="white", ec=color, lw=1.2, zorder=7))
    d = r * 0.7
    ax.plot([p[0] - d, p[0] + d], [p[1] - d, p[1] + d], color=color, lw=1.1, zorder=8)
    ax.plot([p[0] - d, p[0] + d], [p[1] + d, p[1] - d], color=color, lw=1.1, zorder=8)
    if label:
        ax.text(p[0] + loff[0], p[1] + loff[1], label, color=color, fontsize=9.5, zorder=8)


def figura_marcos():
    fig = plt.figure(figsize=(7.4, 3.9))

    # ---- (a) LVLH e inercial, vista desde el polo de la orbita
    ax = fig.add_axes([0.0, 0.0, 0.52, 1.0])
    ax.set_xlim(-1.0, 2.45)
    ax.set_ylim(-1.1, 2.45)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-0.95, 2.4, "(a)", fontsize=10, fontweight="bold", color=INK, va="top")

    ax.add_patch(Circle((0, 0), 0.9, fc="#cfe0ef", ec=BLUE, lw=0.8))
    ax.text(0, -0.05, "Earth", ha="center", va="center", fontsize=8.5, color=INK)
    Ro = 1.65
    th = np.linspace(np.radians(-30), np.radians(120), 300)
    ax.plot(Ro * np.cos(th), Ro * np.sin(th), color=GREY, lw=0.9, ls=(0, (4, 3)))
    ax.annotate("", xy=(Ro * np.cos(np.radians(121)), Ro * np.sin(np.radians(121))),
                xytext=(Ro * np.cos(np.radians(117)), Ro * np.sin(np.radians(117))),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=0.9, mutation_scale=9))
    ax.text(0.65 * np.cos(np.radians(-58)) + 0.95, -0.95, "orbit", fontsize=8, color=GREY)

    t0, t1 = np.radians(12), np.radians(62)
    for k, tt in enumerate((t0, t1)):
        rhat = np.array([np.cos(tt), np.sin(tt)])
        vhat = np.array([-np.sin(tt), np.cos(tt)])
        p = Ro * rhat
        z = -rhat
        rect2d(ax, p, z, 0.30, 0.12, fc="#dde3ea", ec=INK, lw=0.9, zorder=6)
        arrow(ax, p, vhat, 0.55, BLUE, label="$\\mathbf{x}$", loff=(0.02, 0.10) if k == 0 else (-0.08, 0.08))
        arrow(ax, p, z, 0.62, ORANGE, label="$\\mathbf{z}$", loff=(0.07, -0.08) if k == 0 else (0.11, 0.0))
        into_page(ax, p + 0.16 * rhat + 0.16 * vhat * (1 if k == 0 else -1) * 0 + 0.22 * rhat * 0,
                  label=None)
        q = p + 0.22 * rhat
        ax.text(q[0] + 0.11, q[1] + 0.05 if k == 0 else q[1] + 0.02, "$\\mathbf{y}$", color=GREEN,
                fontsize=9.5)
        lab = "$t_0$" if k == 0 else "$t_0+\\Delta t$"
        q = p + (0.30 if k == 0 else 0.42) * rhat
        ax.text(q[0] + (0.02 if k == 0 else 0.10), q[1] - (0.12 if k == 0 else -0.02), lab,
                fontsize=8.5, color=INK, ha="left")
        if k == 0:
            rhat0, vhat0 = rhat, vhat
            # roll alrededor de z
            c = p + 0.40 * z
            ax.add_patch(Arc(c, 0.30, 0.12, angle=np.degrees(np.arctan2(z[1], z[0])) + 90,
                             theta1=200, theta2=520 - 20, color=ORANGE, lw=0.9, zorder=7))
            ax.text(c[0] - 0.05, c[1] + 0.13, "roll $\\psi_0$", fontsize=8, color=ORANGE)
        else:
            # ejes inerciales: los de t0 trasladados
            arrow(ax, p, vhat0, 0.55, GREY, lw=1.1, ls="--", label="$\\mathbf{x}(t_0)$",
                  loff=(-0.02, 0.10), fs=8, ha="center")
            arrow(ax, p, -rhat0, 0.62, GREY, lw=1.1, ls="--", label="$\\mathbf{z}(t_0)$",
                  loff=(-0.05, 0.11), fs=8, ha="center")
            rect2d(ax, p, -rhat0, 0.30, 0.12, fc="none", ec=GREY, lw=0.8, ls="--", zorder=5)
            angle_arc(ax, p, -rhat0, z, 0.45, "$n\\,\\Delta t$", color=INK, loff=0.17, fs=8)
    ax.text(-0.95, -1.02, "grey dashed: inertial pointing (fixed axes)", fontsize=7.5,
            color=GREY, ha="left")

    # ---- (b) apuntado solar, proyeccion ortografica (pantalla x, y; profundidad hacia el lector)
    bx = fig.add_axes([0.52, 0.0, 0.48, 1.0])
    bx.set_xlim(-1.55, 1.65)
    bx.set_ylim(-1.2, 2.3)
    bx.set_aspect("equal")
    bx.axis("off")
    bx.text(-1.5, 2.25, "(b)", fontsize=10, fontweight="bold", color=INK, va="top")

    def pr(v):
        return np.asarray(v, float)[:2]

    zb = unit([0.0, 0.8, 0.6])                 # z = s
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.cross(zb, e1)
    def inplane(u):
        u = np.radians(u)
        return np.cos(u) * e1 + np.sin(u) * e2
    psi = 45.0
    xb, yb = inplane(-67.5), inplane(22.5)
    xp, yp = inplane(-67.5 + psi), inplane(22.5 + psi)
    vdir = np.array([0.0, 0.0, 1.0])

    ang = np.linspace(0, 360, 200)
    ring = np.array([pr(1.25 * inplane(u)) for u in ang])
    bx.fill(ring[:, 0], ring[:, 1], fc="#eef3f8", ec=GREY, lw=0.7, zorder=1)
    bx.text(-1.5, -0.75, "plane $\\perp\\,\\mathbf{s}$", fontsize=8, color=GREY)

    o = np.zeros(2)

    def arr3(v, L3, color, lab, loff, lw=1.6, ls="-", fs=9.5, z=5):
        d = pr(v) * L3
        a = FancyArrowPatch(o, o + d, arrowstyle="-|>", mutation_scale=11, lw=lw, color=color,
                            linestyle=ls, shrinkA=0, shrinkB=0, zorder=z)
        bx.add_patch(a)
        bx.text(d[0] + loff[0], d[1] + loff[1], lab, color=color, fontsize=fs, ha="center",
                va="center", zorder=9)

    # ejes de referencia (sin roll), por detras del cuerpo
    arr3(xb, 1.15, GREY, "$\\mathbf{x}$", (0.08, -0.13), lw=1.0, ls="--", fs=9, z=2)
    arr3(yb, 1.15, GREY, "$\\mathbf{y}$", (0.15, 0.02), lw=1.0, ls="--", fs=9, z=2)

    # cuboide 3U con ejes (x_psi, y_psi, z)
    L = np.array([0.22, 0.22, 0.62])
    R = np.column_stack([xp, yp, zb])
    for ax_i in range(3):
        for sg in (1, -1):
            n = sg * R[:, ax_i]
            if n @ vdir <= 0:
                continue
            oo = [i for i in range(3) if i != ax_i]
            c0 = sg * L[ax_i] / 2 * R[:, ax_i]
            pts = [pr(c0 + s1 * L[oo[0]] / 2 * R[:, oo[0]] + s2 * L[oo[1]] / 2 * R[:, oo[1]])
                   for s1, s2 in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            shade = {0: "#cfd7e0", 1: "#e4e9ef", 2: "#f3e2cf"}[ax_i]
            bx.add_patch(Polygon(pts, closed=True, fc=shade, ec=INK, lw=0.9, zorder=4))

    arr3(xp, 1.15, BLUE, "$\\mathbf{x}_{\\psi}$", (0.12, -0.12), z=6)
    arr3(yp, 1.15, GREEN, "$\\mathbf{y}_{\\psi}$", (0.13, 0.12), z=6)
    arr3(zb, 1.55, ORANGE, "$\\mathbf{z}=\\mathbf{s}$", (0.38, 0.0), z=6)

    sun = pr(2.2 * zb)
    bx.add_patch(Circle(sun, 0.16, fc="#f7c948", ec=ORANGE, lw=1.0, zorder=5))
    for k in range(10):
        u = 2 * np.pi * k / 10
        bx.plot(sun[0] + np.array([0.21, 0.30]) * np.cos(u), sun[1] + np.array([0.21, 0.30]) * np.sin(u),
                color=ORANGE, lw=0.9)
    bx.text(sun[0] - 0.4, sun[1], "Sun", fontsize=8.5, color=INK, ha="right", va="center")

    arcp = np.array([pr(0.95 * inplane(u)) for u in np.linspace(-67.5, -67.5 + psi, 40)])
    bx.plot(arcp[:, 0], arcp[:, 1], color=INK, lw=0.9, zorder=6)
    m = pr(1.07 * inplane(-67.5 + psi / 2))
    bx.text(m[0] + 0.03, m[1] - 0.02, "$\\psi_0$", fontsize=8.5, color=INK, ha="left",
            va="center", zorder=6)

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/attitude_frames.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    figura_modelo_directo()
    figura_marcos()

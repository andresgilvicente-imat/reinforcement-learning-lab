"""Genera docs/presentacion.pptx y docs/guion_presentacion.md con figuras y datos reales del repo.

Uso (desde la raíz del repositorio):  python final_practice/docs/slides/build_slides.py
No necesita gymnasium: solo se usa la geometría y la función de potencial del código.
"""
import sys
import types
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]  # final_practice/
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
_g = types.ModuleType("gymnasium")
_g.Env, _g.spaces = object, types.SimpleNamespace(Box=None, Discrete=None)
sys.modules.setdefault("gymnasium", _g)
sys.modules.setdefault("gymnasium.spaces", _g.spaces)
from final_practice.src.sesion_1 import env as env1  # noqa: E402
from final_practice.src.sesion_1.recompensa import recompensa as recompensa1  # noqa: E402
from final_practice.src.sesion_2 import env as env2  # noqa: E402
from final_practice.src.sesion_2.recompensa import potencial as potencial2  # noqa: E402

S1 = ROOT / "src/sesion_1/experiments/resultados"
S2 = ROOT / "src/sesion_2/experiments/resultados"
GIFS = S2 / "cierre-v2"
FIG = Path(__file__).parent / "fig"
FIG.mkdir(exist_ok=True)
OUT = ROOT / "docs/presentacion.pptx"
GUION = ROOT / "docs/guion_presentacion.md"

NAVY = RGBColor(0x1B, 0x2A, 0x41)
ACCENT = RGBColor(0x2A, 0x6F, 0xDB)
GREY = RGBColor(0x5F, 0x6B, 0x7A)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
RED = RGBColor(0xB5, 0x48, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xC9, 0xD6, 0xEA)
H_ACC, H_GREY, H_NAVY, H_RED, H_MUTE = "#2A6FDB", "#AEB6C1", "#1B2A41", "#B5483B", "#5F6B7A"
FONT = "Calibri"


def pct(v, d=1):
    q = Decimal(str(v)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return f"{q} %".replace(".", ",")


# ================================================================ figuras


def _clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#B8C0CA")


def _s1_scene(ax):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    for x, y, w, h in env1.OBSTACLES:
        ax.add_patch(Rectangle((x, y), w, h, fc="indianred", ec="darkred"))
    tx, ty, tw, th = env1.TARGET_AREA
    ax.add_patch(Rectangle((tx, ty), tw, th, fc="lightgreen", ec="green", alpha=0.7))
    _clean(ax)


def _s2_scene(ax, objetos=True):
    env2.draw_environment(ax)
    if objetos:
        for ox, oy in env2.FIXED_OBJECTS:
            ax.add_patch(Circle((ox, oy), 0.18, color="royalblue", zorder=4))
    _clean(ax)


def _save(fig, name, transparent=True):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight", pad_inches=0.05, transparent=transparent)
    plt.close(fig)


def formula(name, latex, size=26):
    fig = plt.figure(figsize=(10, 1), dpi=220)
    fig.text(0.0, 0.5, f"${latex}$", fontsize=size, va="center", color=H_NAVY)
    _save(fig, name)


def make_assets():
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    formula("f_sarsa.png", r"Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma\, Q(s',a') - Q(s,a)\,]", 30)
    formula("f_qlearn.png", r"Q(s,a) \leftarrow Q(s,a) + \alpha\,[\,r + \gamma\, \max_{a'} Q(s',a') - Q(s,a)\,]", 30)
    formula("f_shaping.png", r"r' = r + \gamma\,\Phi(s') - \Phi(s)", 34)
    formula("f_dqn.png", r"y = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \gamma^3 \max_a Q_{\mathrm{obj}}(s_{t+3},a)", 24)

    # --- Sesión 1: escena, tile coding y mapa de potencial
    fig, ax = plt.subplots(figsize=(4, 4))
    _s1_scene(ax)
    ax.add_patch(Circle((7.0, 2.6), 0.22, color="red", zorder=4))
    ax.annotate("", xy=(3.0, 7.9), xytext=(6.9, 2.9),
                arrowprops=dict(arrowstyle="->", color=H_MUTE, lw=1.5, ls="--", connectionstyle="arc3,rad=0.35"))
    _save(fig, "s1_escena.png")

    fig, ax = plt.subplots(figsize=(4, 4))
    _s1_scene(ax)
    for k in range(1, 12):
        ax.axvline(k * 10 / 12, color=H_ACC, lw=0.6, alpha=0.5)
    for k in range(1, 20):
        ax.axhline(k * 10 / 20, color=H_ACC, lw=0.6, alpha=0.5)
    off = 0.3
    for k in range(0, 13):
        ax.axvline(k * 10 / 12 + off, color=H_RED, lw=0.6, alpha=0.45, ls="--")
    ax.add_patch(Circle((6.2, 3.3), 0.2, color="red", zorder=5))
    ax.add_patch(Rectangle((7 * 10 / 12, 6 * 0.5), 10 / 12, 0.5, fc=H_ACC, alpha=0.45, zorder=3))
    _save(fig, "s1_tiles.png")

    recompensa1((5.0, 5.0), (5.0, 5.25), False, False)
    dist = recompensa1._dist.copy()
    libre = np.array([[not env1.is_collision((i + 0.5) * 0.05, (j + 0.5) * 0.05) for j in range(200)] for i in range(200)])
    phi = np.where(libre & np.isfinite(dist), -dist, np.nan)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(phi.T, origin="lower", extent=(0, 10, 0, 10), cmap="Blues")
    _s1_scene(ax)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Φ = − pasos que faltan", color=H_NAVY)
    _save(fig, "s1_phi.png")

    # --- Sesión 2: mapas de potencial (shaping de valor) sin y con carga
    xs = np.arange(0.025, 10, 0.05)
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 4))
    vmin, vmax = None, None
    mapas = []
    for carga in (0, 1):
        m = np.full((len(xs), len(xs)), np.nan)
        for i, x in enumerate(xs):
            for j, y in enumerate(xs):
                if not env2.is_collision(x, y):
                    obs = np.array([x, y, 2, 3, 5, 2, 8, 4, carga, 0, 0], float)
                    m[i, j] = potencial2(obs, 2, shaping="shaping-valor")
        mapas.append(m)
    vmin = min(np.nanmin(m) for m in mapas)
    vmax = max(np.nanmax(m) for m in mapas)
    for ax, m, t in zip(axs, mapas, ("Sin carga: Φ lleva a un objeto", "Con carga: Φ lleva a la zona verde")):
        im = ax.imshow(m.T, origin="lower", extent=(0, 10, 0, 10), cmap="Blues", vmin=vmin, vmax=vmax)
        _s2_scene(ax)
        ax.set_title(t, fontsize=13, color=H_NAVY)
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.05, pad=0.04, aspect=40)
    cb.set_label("Φ ≈ retorno esperado", color=H_NAVY)
    _save(fig, "s2_phi.png")

    # --- Sesión 2: qué ve el agente
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    _s2_scene(ax)
    ag = (6.4, 4.7)
    ax.add_patch(Circle(ag, 0.2, color="red", zorder=6))
    ax.add_patch(Circle((8.0, 4.0), 0.8, fill=False, ls="--", ec=H_ACC, lw=1.5, zorder=5))
    kw = dict(arrowstyle="->", lw=2, color=H_ACC)
    ax.annotate("", xy=(7.95, ag[1]), xytext=ag, arrowprops=kw)
    ax.annotate("", xy=(8.0, 4.05), xytext=(8.0, ag[1]), arrowprops=kw)
    ax.text(7.0, 5.0, "Δx", color=H_ACC, fontsize=14, fontweight="bold")
    ax.text(8.25, 4.25, "Δy", color=H_ACC, fontsize=14, fontweight="bold")
    ax.text(8.35, 2.75, "alcance", color=H_ACC, fontsize=11)
    for dx, dy in ((0, 0.7), (0, -0.7), (-0.7, 0), (0.7, 0)):
        ax.annotate("", xy=(ag[0] + dx, ag[1] + dy), xytext=ag,
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#E08A1E"))
    ax.text(5.35, 3.35, "holguras", color="#C06E0A", fontsize=12, fontweight="bold")
    ax.annotate("", xy=(6.4, 8.95), xytext=(6.4, 5.5), arrowprops=dict(arrowstyle="->", lw=1.6, color="green", ls="--"))
    ax.text(6.55, 7.3, "margen a\nla zona", color="green", fontsize=11)
    ax.text(0.35, 0.3, "¿llevo carga? 0 / 1", fontsize=12, color=H_NAVY,
            bbox=dict(boxstyle="round", fc="white", ec=H_NAVY))
    _save(fig, "s2_estado.png")

    # --- Barras de entrenamiento (mejor_validacion.json y seleccion/por_configuracion.csv)
    def barras(name, filas, h):
        fig, ax = plt.subplots(figsize=(7.4, h))
        for i, (lab, v, rng, c) in enumerate(filas[::-1]):
            col = {"g": H_GREY, "a": H_ACC, "r": H_RED}[c]
            ax.barh(i, v, color=col, height=0.6)
            if rng:
                ax.plot(rng, [i, i], color=H_NAVY, lw=1.8)
                ax.plot(rng, [i, i], "|", color=H_NAVY, ms=14, mew=1.8)
            txt = "0 %  ✗" if v == 0 else pct(v)
            ax.text(max(v, rng[1] if rng else 0) + 2, i, txt, va="center", fontsize=17,
                    color=H_RED if c == "r" else H_NAVY, fontweight="bold" if c == "a" else "normal")
        ax.set_yticks(range(len(filas)), [f[0] for f in filas[::-1]], fontsize=16, color=H_NAVY)
        ax.set_xlim(0, 118)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axvline(0, color="#B8C0CA", lw=1)
        ax.tick_params(axis="y", length=0)
        _save(fig, name)

    barras("n1_barras.png", [("Recompensa base", 31.25, None, "g"), ("+ shaping", 84.375, None, "g"),
                             ("+ ajuste DQN", 100.0, None, "a")], 2.6)
    barras("n2_barras.png", [("Recompensa base", 0.0, None, "r"), ("Shaping de distancia", 68.4375, (37.5, 99.375), "g"),
                             ("Retorno de 5 pasos", 0.0, None, "r"), ("Shaping de valor", 96.25, (95.0, 97.5), "a")], 3.3)

    # Nivel 3: puntos por semilla + media
    var = [("Desde cero", [93.75, 94.375]), ("Pesos de N2\nmismo α", [95.625, 90.625]),
           ("Pesos de N2\nα / 2", [98.75, 98.75])]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (lab, seeds) in enumerate(var):
        m = sum(seeds) / 2
        col = H_ACC if i == 2 else "#7D8896"
        ax.plot([i - 0.2, i + 0.2], [m, m], color=col, lw=4)
        ax.scatter([i - 0.07, i + 0.07], seeds, s=80, color=col, zorder=3, edgecolor="white", linewidth=1.5)
        ax.text(i + 0.26, m, pct(m, 1), va="center", fontsize=17, color=H_NAVY, fontweight="bold" if i == 2 else "normal")
    ax.set_xticks(range(3), [v[0] for v in var], fontsize=15, color=H_NAVY)
    ax.set_xlim(-0.5, 2.95)
    ax.set_ylim(88, 100.5)
    ax.set_yticks([90, 95, 100], ["90", "95", "100 %"], fontsize=13, color=H_MUTE)
    ax.grid(axis="y", color="#E3E7EC", lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    _save(fig, "n3_transfer.png")

    # Curvas de entrenamiento de los modelos finales (entrenamiento.csv y validacion.csv)
    import pandas as pd
    finales = [("Nivel 1", S2 / "cierre-v2/entorno_1/binaria-v2_seed_17", 180000),
               ("Nivel 2", S2 / "entorno_2/valor-n3-lineal_seed_42", 320000),
               ("Nivel 3 (desde N2)", S2 / "cierre-v2/entorno_3/binaria-v2_seed_42", 360000)]
    datos = []
    for nom, d, ck in finales:
        e = pd.read_csv(d / "entrenamiento.csv")
        v = pd.read_csv(d / "validacion.csv")
        w = max(50, len(e) // 40)
        e["k"] = e.interacciones / 1000
        e["exito_m"] = e.exito.astype(float).rolling(w, min_periods=w // 2).mean() * 100
        e["choque_m"] = (e.evento_final == "choque").astype(float).rolling(w, min_periods=w // 2).mean() * 100
        e["ret_m"] = e.retorno.rolling(w, min_periods=w // 2).mean()
        e["pasos_m"] = e.pasos.rolling(w, min_periods=w // 2).mean()
        datos.append((nom, e, v, ck, w))
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    for ax, (nom, e, v, ck, w) in zip(axs, datos):
        ax.plot(e.k, e.exito_m, color=H_ACC, lw=2, label="éxito (entrenamiento)")
        ax.plot(e.k, e.choque_m, color=H_RED, lw=1.6, label="choque (entrenamiento)")
        ax.plot(v.interacciones / 1000, v.tasa_exito * 100, "o", color=H_NAVY, ms=6, label="éxito en validación")
        ax.axvline(ck / 1000, color=H_MUTE, ls="--", lw=1)
        ax.text(ck / 1000, 3, " modelo\n elegido", color=H_MUTE, fontsize=10, va="bottom")
        ax.set_title(nom, fontsize=14, color=H_NAVY, loc="left")
        ax.set_xlabel("miles de pasos de entrenamiento", fontsize=11, color=H_MUTE)
        ax.set_ylim(0, 102)
        ax.grid(color="#E3E7EC", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("%", fontsize=12, color=H_MUTE)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=12, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, "curvas_exito.png")

    fig, axs = plt.subplots(2, 3, figsize=(13, 5.6), sharex="col")
    for j, (nom, e, v, ck, w) in enumerate(datos):
        a, b = axs[0, j], axs[1, j]
        a.plot(e.k, e.ret_m, color=H_ACC, lw=2)
        b.plot(e.k, e.pasos_m, color=H_NAVY, lw=2)
        b.set_ylim(0, 200)
        a.set_title(nom, fontsize=14, color=H_NAVY, loc="left")
        b.set_xlabel("miles de pasos de entrenamiento", fontsize=11, color=H_MUTE)
        for ax in (a, b):
            ax.axvline(ck / 1000, color=H_MUTE, ls="--", lw=1)
            ax.grid(color="#E3E7EC", lw=0.8)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axs[0, 0].set_ylabel("recompensa media\npor episodio", fontsize=11, color=H_MUTE)
    axs[1, 0].set_ylabel("duración media\n(pasos, máx. 200)", fontsize=11, color=H_MUTE)
    fig.tight_layout()
    _save(fig, "curvas_ret_pasos.png")

    # Curvas: sesión 1 (panel izquierdo) y validación del nivel 2
    im = Image.open(S1 / "curvas.png")
    im.crop((0, 0, im.width // 2, im.height)).save(FIG / "s1_curvas.png")
    im = Image.open(S2 / "entorno_2/comparacion_final.png")
    w, h = im.width // 3, im.height // 3
    im.crop((2 * w + 25, h, 3 * w, 2 * h)).save(FIG / "e2_validacion.png")


# ================================================================ pptx

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
FASES = ["Intro", "Sesión 1", "Diseño", "Entrenamiento", "Resultados"]
GUION_FILAS = []


def text(slide, x, y, w, h, runs, size=20, color=NAVY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.05):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, p in enumerate(runs if isinstance(runs, list) else [runs]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        for t, st in ([(p, {})] if isinstance(p, str) else p):
            r = para.add_run()
            r.text = t
            f = r.font
            f.name, f.size = FONT, Pt(st.get("size", size))
            f.bold = st.get("bold", bold)
            f.color.rgb = st.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=LIGHT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.1
    return s


def arrow(slide, x, y, w, h, color=GREY, shape=MSO_SHAPE.RIGHT_ARROW):
    a = box(slide, x, y, w, h, fill=color, shape=shape)
    return a


def image(slide, path, x, y, w, h):
    im = Image.open(path)
    sc = min(w / im.width, h / im.height)
    ww, hh = im.width * sc, im.height * sc
    return slide.shapes.add_picture(str(path), Inches(x + (w - ww) / 2), Inches(y + (h - hh) / 2),
                                    Inches(ww), Inches(hh))


def slide(fase, titulo, tiempo, guion, subtitulo=None):
    s = prs.slides.add_slide(BLANK)
    n = len(prs.slides)
    if fase is not None:
        text(s, 0.6, 0.28, 6, 0.35, FASES[fase].upper(), size=12, bold=True, color=ACCENT)
        text(s, 0.6, 0.55, 12.1, 0.75, titulo, size=30, bold=True)
        if subtitulo:
            text(s, 0.6, 1.22, 12.1, 0.45, subtitulo, size=17, color=GREY)
        seg = 12.13 / len(FASES)
        for i, f in enumerate(FASES):
            on = i == fase
            b = box(s, 0.6 + i * seg, 7.12, seg - 0.06, 0.07, fill=ACCENT if on else RGBColor(0xDD, 0xE3, 0xEA),
                    shape=MSO_SHAPE.RECTANGLE)
            text(s, 0.6 + i * seg, 6.8, seg - 0.06, 0.3, f, size=10, bold=on, color=ACCENT if on else GREY,
                 align=PP_ALIGN.CENTER)
        text(s, 12.4, 0.28, 0.6, 0.35, str(n), size=11, color=GREY, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = f"[{tiempo}]  {guion}"
    GUION_FILAS.append((n, titulo, tiempo, guion))
    return s


def table(s, x, y, rows, col_w, size=15, h_row=0.48, hi_row=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(col_w)),
                           Inches(h_row * len(rows))).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(h_row)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            c.margin_left = c.margin_right = Inches(0.08)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (LIGHT if i % 2 == 0 else WHITE)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            f = (p.runs[0] if p.runs else p.add_run()).font
            f.name, f.size = FONT, Pt(size)
            f.bold = i == 0 or i == hi_row
            f.color.rgb = WHITE if i == 0 else (ACCENT if i == hi_row else NAVY)


def build():
    # 1 · Portada
    s = slide(None, "Portada", "0:10", "Somos el grupo G1. Os contamos cómo hemos enseñado a un robot a coger y "
              "entregar objetos en un almacén usando aprendizaje por refuerzo.")
    box(s, 0, 0, 13.333, 7.5, fill=NAVY, shape=MSO_SHAPE.RECTANGLE)
    text(s, 0.8, 2.0, 7.2, 2.2, "Un robot que aprende a trabajar en un almacén", size=46, bold=True, color=WHITE)
    text(s, 0.8, 4.3, 7.0, 0.6, "Aprendizaje por refuerzo · Proyecto final", size=22, color=SOFT)
    text(s, 0.8, 5.6, 7.5, 0.5, "[Nombres de los miembros del grupo]", size=18, color=WHITE)
    text(s, 0.8, 6.4, 7.5, 0.5, "Grupo G1 · ICAI · 2026/27", size=15, color=SOFT)
    box(s, 8.55, 1.25, 4.2, 4.7, fill=WHITE)
    image(s, GIFS / "entorno_2/test/grabaciones/episodio_01_entrega.gif", 8.65, 1.35, 4.0, 4.5)

    # 2 · Las dos sesiones
    s = slide(0, "Dos sesiones, un mismo robot", "0:20",
              "El proyecto tuvo dos partes. En la sesión 1 el robot solo tenía que llegar a una zona sin chocar: "
              "era el calentamiento, con métodos lineales. En la sesión 2 tiene que coger un objeto y entregarlo, "
              "en tres niveles de dificultad, y ahí usamos una red neuronal. Lo que aprendimos en la primera "
              "es lo que nos hizo funcionar la segunda.")
    for i, (img, t, d) in enumerate([(FIG / "s1_escena.png", "Sesión 1 · Llegar", "Ir a la zona verde sin chocar\nSarsa y Q-learning lineales"),
                                     (GIFS / "entorno_3/test/grabaciones/episodio_01_entrega.gif", "Sesión 2 · Coger y entregar",
                                      "3 niveles de dificultad\nDQN (red neuronal)")]):
        x = 0.9 + i * 6.35
        image(s, img, x, 1.75, 3.4, 3.4)
        text(s, x + 3.5, 2.4, 2.4, 1.0, t, size=22, bold=True, color=ACCENT if i else NAVY)
        text(s, x + 3.5, 3.5, 2.5, 1.2, d, size=15, color=GREY)
    arrow(s, 6.15, 3.2, 0.7, 0.45)
    text(s, 0.9, 5.65, 11.6, 0.6, "La sesión 1 fue el entrenamiento previo: de ahí sacamos la idea clave para la 2",
         size=18, color=NAVY, align=PP_ALIGN.CENTER)

    # 3 · S1 cómo aprende
    s = slide(1, "Aprender de cada paso: Sarsa y Q-learning", "0:25",
              "Los dos algoritmos corrigen su estimación Q en cada paso. Alfa es cuánto corregimos, gamma cuánto "
              "pesa el futuro y r la recompensa. La única diferencia es este término: Sarsa mira la acción que de verdad "
              "va a tomar; Q-learning, la mejor posible. Y épsilon es la probabilidad de explorar al azar.")
    text(s, 0.8, 1.9, 3.0, 0.5, "Sarsa", size=22, bold=True)
    image(s, FIG / "f_sarsa.png", 0.8, 2.4, 11.0, 0.8)
    text(s, 0.8, 3.55, 3.0, 0.5, "Q-learning", size=22, bold=True, color=ACCENT)
    image(s, FIG / "f_qlearn.png", 0.8, 4.05, 11.6, 0.9)
    terms = [("α", "cuánto corregimos"), ("γ", "cuánto pesa el futuro"), ("r", "recompensa"), ("ε", "prob. de explorar")]
    for i, (k, d) in enumerate(terms):
        x = 0.8 + i * 3.0
        box(s, x, 5.45, 2.8, 0.9)
        text(s, x + 0.15, 5.5, 2.6, 0.8, [[(k + "  ", {"bold": True, "size": 26, "color": ACCENT}), (d, {"size": 15})]],
             anchor=MSO_ANCHOR.MIDDLE)

    # 4 · S1 tile coding
    s = slide(1, "Qué ve el agente: rejillas superpuestas (tile coding)", "0:15",
              "Como la posición es continua, partimos el plano en casillas y superponemos varias rejillas desplazadas. "
              "Cada posición activa una casilla por rejilla, y posiciones cercanas comparten lo aprendido. Es una "
              "aproximación lineal.")
    image(s, FIG / "s1_tiles.png", 0.8, 1.6, 5.0, 5.0)
    text(s, 6.4, 2.4, 6.2, 3.0, [[("Posición (x, y) → casillas activas", {"bold": True})],
                                 [("Una casilla por rejilla; Q = suma de sus pesos", {"color": GREY})],
                                 [("Lo mejor: 12 × 20 casillas · 4 rejillas (Sarsa)", {"color": GREY})]],
         size=20, spacing=1.5)

    # 5 · S1 shaping
    s = slide(1, "La clave: una pista en cada paso (reward shaping)", "0:25",
              "Con solo premio al final y −1 por paso, Q-learning divergía en 30 de 180 configuraciones. Le añadimos "
              "una pista: Φ es menos la distancia que falta hasta la meta. Si un paso me acerca, gano; si me aleja, "
              "pierdo. Como es una diferencia de potenciales, a lo largo del episodio se cancela y no cambia cuál es "
              "la mejor política: solo ayuda a encontrarla antes.")
    image(s, FIG / "s1_phi.png", 0.6, 1.6, 5.6, 5.0)
    image(s, FIG / "f_shaping.png", 6.7, 2.0, 5.2, 0.9)
    text(s, 6.7, 3.2, 6.0, 0.6, "Más oscuro = más cerca de la meta", size=17, color=GREY)
    box(s, 6.7, 4.1, 5.9, 1.6, fill=LIGHT)
    text(s, 6.9, 4.15, 5.6, 1.5, [[("Q-learning divergente", {"size": 16, "color": GREY})],
                                  [("30 / 180  →  0", {"size": 36, "bold": True, "color": ACCENT})]],
         anchor=MSO_ANCHOR.MIDDLE)

    # 6 · S1 resultado
    s = slide(1, "Resultado: 1000 de 1000 llegadas, 8 veces más rápido", "0:20",
              "Con la pista, el agente aprende en unos 150 episodios en lugar de 1.200, y en el test final los dos "
              "algoritmos llegan en las 1000 posiciones, a menos de 0,03 pasos del camino más corto. Esa idea, "
              "la recompensa con pista, es la que nos llevamos a la sesión 2.")
    image(s, FIG / "s1_curvas.png", 0.5, 1.5, 7.4, 5.2)
    for i, (t, v) in enumerate([("Sarsa", "1000 / 1000"), ("Q-learning", "1000 / 1000")]):
        y = 1.9 + i * 1.75
        box(s, 8.4, y, 4.3, 1.5, fill=LIGHT)
        text(s, 8.6, y + 0.05, 4.0, 1.4, [[(t, {"size": 16, "color": GREY})], [(v, {"size": 34, "bold": True, "color": ACCENT})]],
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, 8.4, 5.5, 4.3, 0.8, "Continuo = con shaping · discontinuo = recompensa base", size=13, color=GREY)

    # 6b · S1 en cifras
    s = slide(1, "Sesión 1 en cifras: MDP, hiperparámetros y test", "0:15 (recortable)",
              "En resumen, la sesión 1: estado continuo x, y codificado con rejillas; cuatro movimientos; más cien al "
              "llegar, menos cien al chocar y menos uno por paso, más la pista. Dos mil episodios con gamma 0,99 y "
              "exploración de 0,2 a 0,001. Los dos agentes llegaron en las mil posiciones de test sin chocar.")
    table(s, 0.8, 1.75, [["", "Sarsa", "Q-learning"],
                         ["Estado → representación", "(x, y) → 12×20 casillas · 4 rejillas", "(x, y) → 12×16 casillas · 8 rejillas"],
                         ["Acciones", "↑ ↓ ← →", "↑ ↓ ← →"],
                         ["Recompensa", "+100 meta · −100 choque · −1 paso + shaping", "igual"],
                         ["α · γ · episodios", "0,04 · 0,99 · 2.000", "0,01 · 0,99 · 2.000"],
                         ["ε (exploración)", "0,2 → 0,001", "0,2 → 0,001"],
                         ["Test (1000 posiciones)", "1000 llegadas · 0 choques · 0,009 extra", "1000 · 0 · 0,028 extra"]],
          [3.2, 4.8, 3.8], size=15, h_row=0.6, hi_row=6)

    # 7 · S2 tres niveles
    s = slide(2, "Sesión 2: tres niveles, cada uno más difícil", "0:20",
              "En la sesión 2 hay tres niveles. En el 1 basta con coger un objeto. En el 2 hay que llevarlo a la zona "
              "verde y soltarlo. En el 3, lo mismo, pero los objetos cambian de sitio en cada episodio. Si choca, pierde. "
              "Los resolvimos en orden, como piden las pautas.")
    for i, (g, t) in enumerate([("entorno_1/test/grabaciones/episodio_01_recogida.gif", "1 · Coger"),
                                ("entorno_2/test/grabaciones/episodio_01_entrega.gif", "2 · Coger y entregar"),
                                ("entorno_3/test/grabaciones/episodio_01_entrega.gif", "3 · Objetos que se mueven")]):
        x = 0.7 + i * 4.1
        image(s, GIFS / g, x, 1.7, 3.8, 3.8)
        text(s, x, 5.6, 3.8, 0.5, t, size=20, bold=True, align=PP_ALIGN.CENTER, color=ACCENT if i == 2 else NAVY)

    # 8 · Metodología
    s = slide(2, "Método: un cambio cada vez, medido con datos nuevos", "0:15",
              "Para cada nivel seguimos el mismo ciclo: entrenar, mirar por qué falla, cambiar una sola cosa y volver "
              "a medir. Elegimos con un conjunto de escenarios y damos el resultado con otro distinto que no tocamos "
              "hasta el final, para no engañarnos. 28 entrenamientos en total.")
    for i, p in enumerate(["Entrenar", "Mirar fallos", "Hipótesis", "Un cambio", "Medir"]):
        x = 0.6 + i * 2.45
        c = s.shapes.add_shape(MSO_SHAPE.CHEVRON if i else MSO_SHAPE.PENTAGON, Inches(x), Inches(2.0), Inches(2.5), Inches(1.1))
        c.fill.solid(); c.fill.fore_color.rgb = ACCENT if i == 1 else LIGHT; c.line.fill.background(); c.shadow.inherit = False
        text(s, x + 0.3, 2.0, 1.95, 1.1, p, size=19, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
             color=WHITE if i == 1 else NAVY)
    for i, (t, d, col) in enumerate([("Validación", "mejor momento", NAVY), ("Selección", "mejor configuración", NAVY),
                                     ("Test", "solo al final", ACCENT)]):
        x = 1.4 + i * 3.7
        box(s, x, 4.1, 3.2, 1.3, fill=WHITE, line=col)
        text(s, x, 4.15, 3.2, 1.2, [[(t, {"bold": True, "size": 22, "color": col})], [(d, {"size": 16, "color": GREY})]],
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 5.75, 12.1, 0.5, "28 entrenamientos · 2 semillas por configuración", size=17, color=GREY, align=PP_ALIGN.CENTER)

    # 9 · Estado
    s = slide(2, "Qué ve el agente: 16–20 números diseñados a mano", "0:30",
              "No le damos la imagen: diseñamos las variables. La red ve dónde está, a qué distancia queda cada objeto "
              "y cuánto le falta para alcanzarlo, cuánto hueco tiene en cada dirección para no chocar, cuánto le falta "
              "para la zona verde y si lleva carga. Ese último indicador es lo que permite que una sola red haga las "
              "dos fases, recoger y entregar, sin ensamblar dos agentes.")
    image(s, FIG / "s2_estado.png", 0.6, 1.5, 5.3, 5.2)
    items = [("Δx, Δy", "a cada objeto, y cuánto falta para alcanzarlo", ACCENT),
             ("Holguras", "espacio libre en las 4 direcciones", RGBColor(0xC0, 0x6E, 0x0A)),
             ("Margen", "hasta la zona de entrega", RGBColor(0x2E, 0x7D, 0x32)),
             ("Carga", "0 / 1 → una sola red, dos fases", NAVY)]
    for i, (k, d, col) in enumerate(items):
        y = 1.6 + i * 0.98
        text(s, 6.4, y, 6.3, 1.0, [[(k, {"bold": True, "size": 24, "color": col})], [(d, {"size": 16, "color": GREY})]])
    text(s, 6.4, 5.55, 6.3, 0.9, [[("Acciones: ", {"bold": True}), ("↑ ↓ ← → (0,25 m), coger y soltar", {})],
                                  [("Transición: ", {"bold": True}), ("determinista · choque o soltar fuera = fin · máx. 20.000 pasos · γ = 0,99", {})]],
         size=14, spacing=1.1)

    # 10 · Recompensa base
    s = slide(2, "Qué premiamos: entregar rápido y sin chocar", "0:15",
              "La recompensa base es sencilla: más diez por completar la tarea, castigo por chocar o por soltar fuera "
              "de la zona, y un pequeño coste por cada paso para que vaya rápido.")
    for i, (v, d, col) in enumerate([("+10", "tarea completada", ACCENT), ("−12", "choque", RED), ("−14", "soltar fuera", RED),
                                     ("−0,08", "cada paso", GREY), ("−0,35", "acción inútil", GREY)]):
        x = 0.6 + i * 2.47
        box(s, x, 2.3, 2.3, 2.6, fill=LIGHT)
        text(s, x, 2.5, 2.3, 1.3, v, size=44, bold=True, color=col, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x, 3.85, 2.3, 0.8, d, size=17, align=PP_ALIGN.CENTER)
    text(s, 0.6, 5.4, 12.1, 0.6, "Problema: el +10 llega solo al final, y por azar casi nunca se encuentra",
         size=19, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

    # 11 · Shaping en S2
    s = slide(2, "La misma pista que en la sesión 1, ahora en dos fases", "0:25",
              "Por eso reutilizamos la idea de la sesión 1. Φ estima lo que espero ganar desde cada punto. Sin carga, "
              "me guía hacia el objeto que mejor me deja para entregar; con carga, hacia la zona verde. Lo expresamos "
              "en la misma escala que la recompensa, como un retorno esperado, y al sumarse en todo el episodio no "
              "cambia cuál es la mejor política.")
    image(s, FIG / "s2_phi.png", 0.4, 1.55, 9.0, 4.6)
    image(s, FIG / "f_shaping.png", 9.6, 2.3, 3.2, 0.6)
    text(s, 9.6, 3.2, 3.3, 2.5, [[("Más oscuro = más cerca de cobrar el +10", {"color": GREY})], "",
                                 [("No cambia la mejor política: solo la hace más fácil de encontrar", {"bold": True})]],
         size=16)

    # 12 · DQN
    s = slide(2, "El algoritmo: DQN, Q-learning con una red neuronal", "0:35",
              "Como el estado es continuo, la tabla se convierte en una red neuronal que recibe las variables y da un "
              "valor Q por acción. Es Q-learning: el mismo error de antes, pero ajustando pesos. Le añadimos tres ideas "
              "de clase: una memoria de experiencias de la que aprende por lotes, una copia de la red que cambia "
              "despacio para que el objetivo no se mueva, y en lugar de mirar un paso adelante mira tres.")
    box(s, 0.6, 2.0, 2.2, 2.6, fill=LIGHT)
    text(s, 0.6, 2.05, 2.2, 2.5, [[("Estado", {"bold": True, "size": 20})], [("16–20 variables", {"size": 15, "color": GREY})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, 2.9, 3.1, 0.55, 0.4)
    for i in range(2):
        x = 3.55 + i * 1.55
        box(s, x, 1.8, 1.3, 3.0, fill=NAVY)
        text(s, x, 1.85, 1.3, 2.9, [[("128", {"bold": True, "size": 22})], [("neuronas", {"size": 12})]], color=WHITE,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    arrow(s, 6.55, 3.1, 0.55, 0.4)
    for i, a in enumerate(["↑", "↓", "←", "→", "coger", "soltar"]):
        y = 1.8 + i * 0.5
        box(s, 7.2, y, 1.9, 0.42, fill=ACCENT if i == 4 else LIGHT)
        text(s, 7.2, y, 1.9, 0.42, f"Q(s, {a})", size=14, bold=i == 4, color=WHITE if i == 4 else NAVY,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 7.2, 4.85, 1.9, 0.4, "elige la mayor", size=13, color=GREY, align=PP_ALIGN.CENTER)
    for i, (t, d) in enumerate([("Memoria de experiencias", "100.000 pasos · aprende con lotes de 64"),
                                ("Red objetivo", "copia que se actualiza cada 500 pasos"),
                                ("Retorno de 3 pasos", "el premio viaja antes hacia atrás")]):
        y = 1.8 + i * 1.05
        box(s, 9.5, y, 3.25, 0.9, fill=WHITE, line=ACCENT)
        text(s, 9.6, y + 0.02, 3.1, 0.88, [[(t, {"bold": True, "size": 15, "color": ACCENT})], [(d, {"size": 12, "color": GREY})]],
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, 0.6, 5.35, 3.0, 0.5, "Objetivo que persigue la red:", size=15, color=GREY)
    image(s, FIG / "f_dqn.png", 0.6, 5.75, 8.5, 0.7)

    # 13 · Hiperparámetros
    s = slide(2, "Hiperparámetros: misma red, distinto ritmo por nivel", "0:15",
              "Mismo algoritmo y misma red en los tres niveles. Cambian la duración, que crece con la dificultad, la "
              "exploración inicial y el learning rate, que en el nivel 3 bajamos a la mitad. Ahora veréis por qué.")
    table(s, 1.6, 1.9, [["", "Nivel 1", "Nivel 2", "Nivel 3"],
                        ["Pasos de entrenamiento", "240.000", "320.000", "400.000"],
                        ["α · learning rate", "4·10⁻⁴", "4·10⁻⁴", "2·10⁻⁴"],
                        ["ε · exploración", "0,50 → 0,03", "0,22 → 0,03", "0,22 → 0,03"],
                        ["γ · descuento", "0,99", "0,99", "0,99"],
                        ["Red", "128 × 128", "128 × 128", "128 × 128"]],
          [3.6, 2.2, 2.2, 2.2], size=19, h_row=0.68, hi_row=2)

    # 14 · Entrenamiento N1
    s = slide(3, "Nivel 1: solo cambiar la recompensa, del 31 % al 84 %", "0:20",
              "Empezamos con DQN de manual y la recompensa base: 31 % de éxito. Cambiando solo la recompensa, sin tocar "
              "nada más, 84 %. Y ajustando DQN, con retornos de tres pasos y menos exploración, 100 %.")
    image(s, FIG / "n1_barras.png", 0.8, 2.0, 11.2, 3.9)
    text(s, 0.8, 6.05, 11.5, 0.5, "Éxito en evaluación sin exploración", size=14, color=GREY)

    # 15 · Entrenamiento N2
    s = slide(3, "Nivel 2: el premio está demasiado lejos", "0:30",
              "El nivel 2 fue el difícil. Con la recompensa base, 0 %: para cobrar hay que coger, llevar y soltar, y eso "
              "por azar no pasa nunca. En la gráfica se ven las curvas planas en cero. Con la pista de distancia, una "
              "semilla llegó al 37 % y otra al 99 %: misma configuración, distinto resultado. Lo que funcionó fue la "
              "pista en escala de valor y explorar menos: 96 % en las dos semillas.")
    image(s, FIG / "n2_barras.png", 0.4, 1.7, 7.6, 3.8)
    text(s, 0.6, 5.6, 7.3, 0.7, "Línea negra = diferencia entre 2 semillas (37,5 % frente a 99,4 %)", size=14, color=GREY)
    image(s, FIG / "e2_validacion.png", 8.2, 1.65, 4.7, 3.6)
    text(s, 8.2, 5.3, 4.7, 1.0, [[("Morado", {"bold": True}), (": shaping de valor. ", {}),
                                 ("Verde", {"bold": True}), (": planos en 0.", {})]], size=14, color=GREY)

    # 16 · N3 fine-tuning
    s = slide(3, "Nivel 3: reutilizar el nivel 2, como un fine-tuning", "0:25",
              "El nivel 3 es la misma tarea con objetos que se mueven. En lugar de empezar de cero, partimos de la red "
              "del nivel 2: es un fine-tuning. Y pasa lo mismo que en deep learning: con el mismo learning rate el "
              "agente olvida lo aprendido y no gana nada; con la mitad sube al 98,8 %.")
    image(s, FIG / "n3_transfer.png", 0.6, 1.6, 7.6, 5.0)
    box(s, 8.6, 2.0, 4.1, 3.6, fill=LIGHT)
    text(s, 8.8, 2.1, 3.8, 3.4, [[("Fine-tuning", {"bold": True, "size": 24, "color": ACCENT})], "",
                                 [("Pesos del nivel 2", {})], [("+ memoria y optimizador nuevos", {})],
                                 [("+ learning rate a la mitad", {"bold": True})]], size=17, anchor=MSO_ANCHOR.MIDDLE)

    # 17 · Diagnóstico
    s = slide(3, "Mirar los fallos uno a uno: le cuestan las fronteras", "0:25",
              "Después analizamos los fallos uno a uno. Por ejemplo este: suelta el objeto a menos de un centímetro de "
              "la zona. O se queda dando vueltas junto a un objeto que ya podía coger. La hipótesis fue que a la red le "
              "cuestan esas fronteras, así que le dimos dos señales directas: puedo coger y estoy en la zona. Mejoró los "
              "niveles 1 y 3. En el 2 no superó al original, y por la regla que fijamos antes, nos quedamos con el original.")
    image(s, GIFS / "entorno_2/test/grabaciones/episodio_02_entrega_fallida.gif", 0.6, 1.6, 4.4, 4.4)
    text(s, 0.6, 6.05, 4.4, 0.4, "Suelta a < 1 cm de la zona", size=15, bold=True, color=RED, align=PP_ALIGN.CENTER)
    pasos = [("Fallo", "sueltas en el borde, bucles junto al objeto"), ("Hipótesis", "le cuestan las fronteras"),
             ("Cambio", "+1 bit «puedo coger» · +1 bit «estoy en la zona»")]
    for i, (t, d) in enumerate(pasos):
        y = 1.7 + i * 1.15
        box(s, 5.5, y, 7.2, 0.95, fill=ACCENT if i == 2 else LIGHT)
        text(s, 5.7, y, 6.9, 0.95, [[(t + ":  ", {"bold": True}), (d, {})]], size=17,
             color=WHITE if i == 2 else NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 5.5, 5.25, 7.2, 1.0, [[("Nivel 1: 506 → 509   ·   Nivel 3: 500 → 508", {"bold": True, "color": ACCENT})],
                                  [("de 512 en selección · nivel 2: se queda el original", {"color": GREY, "size": 15})]], size=19)

    # 17b · Curvas de entrenamiento: éxito y choque
    s = slide(3, "Así aprendieron los modelos finales: éxito y choques", "0:25 (recortable)",
              "Estas son las curvas de entrenamiento de los tres modelos finales. En azul, el éxito durante el "
              "entrenamiento, que incluye la exploración; en rojo, los choques, que caen casi a cero; los puntos son la "
              "validación sin exploración. Fijaos en el nivel 3: como parte del modelo del nivel 2, arranca ya con un 22 % "
              "de éxito frente al 5 % del nivel 2 desde cero. La línea discontinua marca el checkpoint que elegimos.")
    image(s, FIG / "curvas_exito.png", 0.5, 1.65, 12.3, 4.0)
    text(s, 0.6, 5.75, 12.1, 0.8, [[("Primer 10 % del entrenamiento → último 20 %:  ", {"bold": True}),
                                   ("N1 éxito 66 → 99 %, choque 34 → 1 %  ·  N2 5 → 82 %, 48 → 4 %  ·  N3 22 → 86 %, 39 → 4 %", {})]],
         size=14, color=GREY)

    # 17c · Curvas de entrenamiento: recompensa y duración
    s = slide(3, "Recompensa y duración durante el entrenamiento", "0:20 (recortable)",
              "La recompensa media por episodio sube y la duración baja hasta estabilizarse cerca de la del camino "
              "más corto: unos 13 pasos en el nivel 1 y 39 en los niveles 2 y 3. La recompensa incluye el shaping, "
              "por eso no se compara entre niveles.")
    image(s, FIG / "curvas_ret_pasos.png", 0.5, 1.45, 12.3, 4.7)
    text(s, 0.6, 6.2, 12.1, 0.5, [[("Último 20 % del entrenamiento:  ", {"bold": True}),
                                  ("recompensa 11,2 / −4,6 / −4,0 · duración 13,3 / 38,9 / 39,0 pasos (N1 / N2 / N3; con ε = 0,03 y shaping)", {})]],
         size=14, color=GREY)

    # 18 · KPIs
    s = slide(4, "Resultado final: 1.000 escenarios nuevos por nivel", "0:25",
              "Para el resultado final congelamos los modelos y los probamos en 1.000 escenarios nuevos por nivel. "
              "99, 97 y 99 % de éxito, y cero choques en los tres mil episodios. Aquí lo veis en el nivel 3: va a por "
              "el objeto, lo coge y cambia de comportamiento al llevar carga.")
    for i, (n, v) in enumerate([("Nivel 1", "99,2 %"), ("Nivel 2", "97,1 %"), ("Nivel 3", "98,8 %")]):
        x = 0.6 + i * 2.9
        box(s, x, 1.8, 2.7, 2.4, fill=LIGHT)
        text(s, x, 1.85, 2.7, 2.3, [[(n, {"size": 17, "color": GREY})], [(v, {"size": 40, "bold": True, "color": ACCENT})],
                                    [("de éxito", {"size": 15, "color": GREY})]], align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    box(s, 0.6, 4.5, 8.5, 1.4, fill=NAVY)
    text(s, 0.6, 4.5, 8.5, 1.4, [[("0 choques", {"bold": True, "size": 36})], [("en 3.000 episodios", {"size": 16})]],
         color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    image(s, GIFS / "entorno_3/test/grabaciones/episodio_01_entrega.gif", 9.4, 1.8, 3.4, 4.1)

    # 18b · Vídeos
    s = slide(4, "Vídeos: un éxito y un fallo por nivel", "0:20",
              "Arriba, un éxito por nivel: en el 2 y el 3 se ve cómo cambia el comportamiento al llevar carga. Abajo, "
              "los fallos que quedan: bucles que se repiten hasta el límite de pasos y una suelta justo en el borde de "
              "la zona.")
    vids = [("entorno_1/test/grabaciones/episodio_01_recogida.gif", "N1 · recoge"),
            ("entorno_2/test/grabaciones/episodio_01_entrega.gif", "N2 · entrega"),
            ("entorno_3/test/grabaciones/episodio_01_entrega.gif", "N3 · entrega"),
            ("entorno_1/test/grabaciones/episodio_02_truncamiento.gif", "N1 · bucle"),
            ("entorno_2/test/grabaciones/episodio_02_entrega_fallida.gif", "N2 · suelta en el borde"),
            ("entorno_3/test/grabaciones/episodio_02_truncamiento.gif", "N3 · bucle")]
    for i, (g, t) in enumerate(vids):
        x, y = 1.0 + (i % 3) * 3.9, 1.6 + (i // 3) * 2.6
        image(s, GIFS / g, x, y, 2.3, 2.3)
        text(s, x + 2.35, y + 0.8, 1.5, 0.8, t, size=14, bold=True, color=ACCENT if i < 3 else RED)

    # 19 · Métricas
    s = slide(4, "Rápido y cerca del camino más corto", "0:20",
              "En detalle: los episodios de éxito duran casi lo mismo que el camino más corto posible, que calculamos "
              "con una búsqueda en anchura. Los fallos que quedan son pocos bloqueos y, en el nivel 2, sueltas en el "
              "borde. La recompensa media sale negativa precisamente por esos bloqueos, que acumulan 20.000 pasos.")
    table(s, 0.9, 1.75, [["", "Nivel 1", "Nivel 2", "Nivel 3"],
                         ["% éxito", "99,2 %", "97,1 %", "98,8 %"],
                         ["% choques", "0 %", "0 %", "0 %"],
                         ["Duración media (todos)", "172,8", "258,4", "278,4"],
                         ["Duración media (éxitos)", "12,9", "38,9", "38,9"],
                         ["Camino más corto", "12,5", "37,4", "35,4"],
                         ["Bloqueos (truncados)", "0,8 %", "1,1 %", "1,2 %"],
                         ["Entregas fuera de zona", "—", "1,8 %", "0 %"],
                         ["Recompensa media*", "−7,5", "−65,2", "−49,2"]],
          [4.0, 2.4, 2.4, 2.4], size=16, h_row=0.5, hi_row=1)
    text(s, 0.9, 6.3, 11.2, 0.5, "* Duración global y recompensa media dominadas por los pocos bloqueos, de 20.000 pasos cada uno",
         size=14, color=GREY)

    # 19b · Dificultades
    s = slide(4, "Dificultades que nos encontramos", "0:25",
              "Las principales dificultades: en el nivel 2 el premio está tan lejos que con la recompensa base no se "
              "aprende nada. La variación entre semillas: la misma configuración daba 37 o 99 %. En la sesión 1, "
              "Q-learning divergía. Tuvimos un error de reproducibilidad al transferir del nivel 1 al 2, que nos obligó "
              "a descartar esas corridas. Y quedan bucles y fronteras finas que la red no termina de resolver.")
    difs = [("Premio escaso", "Nivel 2 con recompensa base: 0 %"), ("Semillas", "37,5 % frente a 99,4 % con lo mismo"),
            ("Divergencia", "Q-learning en la sesión 1: 30 de 180"),
            ("Reproducibilidad", "transferencia N1 → N2 descartada por la semilla"),
            ("Bucles y fronteras", "8 / 11 / 12 bloqueos de 1.000")]
    for i, (t, d) in enumerate(difs):
        x, y = 0.6 + (i % 3) * 4.15, 1.8 + (i // 3) * 2.2
        box(s, x, y, 3.9, 1.9, fill=LIGHT)
        text(s, x + 0.2, y + 0.1, 3.5, 1.7, [[(t, {"bold": True, "size": 22, "color": RED})], [(d, {"size": 16, "color": GREY})]],
             anchor=MSO_ANCHOR.MIDDLE)

    # 20 · Conclusiones
    s = slide(4, "Conclusiones: lo que nos llevamos", "0:30",
              "Tres lecciones. La primera, que la recompensa es la palanca principal: en las dos sesiones fue lo que más "
              "cambió el resultado. La segunda, que una semilla no es un resultado. La tercera, que reutilizar un modelo "
              "funciona si lo ajustas con cuidado, como en fine-tuning. Como mejoras: evitar los bucles, más semillas "
              "y probar variantes de DQN. Gracias.")
    for i, (n, t, d) in enumerate([("1", "La recompensa manda", "0 % → 96 % en el nivel 2"),
                                   ("2", "Una semilla no basta", "37 % o 99 % con lo mismo"),
                                   ("3", "Transferir = fine-tuning", "funciona con α pequeño")]):
        x = 0.6 + i * 4.15
        box(s, x, 1.8, 3.9, 3.0, fill=LIGHT)
        text(s, x, 1.95, 3.9, 0.9, n, size=40, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        text(s, x + 0.2, 2.9, 3.5, 1.8, [[(t, {"bold": True, "size": 22})], [(d, {"size": 16, "color": GREY})]],
             align=PP_ALIGN.CENTER)
    text(s, 0.6, 5.2, 12.1, 0.5, [[("Mejoras:  ", {"bold": True, "color": ACCENT}),
                                   ("evitar bucles · más semillas y ablaciones · Double / Dueling DQN", {})]],
         size=18, align=PP_ALIGN.CENTER)

    # Anexos
    s = slide(None, "Anexo A · Nivel 3, original frente a elegido", "anexo",
              "Solo para preguntas. Éxito 974 → 988, truncamientos 25 → 12, trayectorias óptimas 342 → 517.")
    text(s, 0.6, 0.4, 12, 0.7, "Anexo A · Nivel 3, test final: original frente a elegido", size=26, bold=True)
    image(s, GIFS / "entorno_3/test/comparacion.png", 0.6, 1.3, 12.1, 5.9)
    s = slide(None, "Anexo B · Sesión 1, frontera de Pareto", "anexo",
              "Solo para preguntas. Configuraciones que ninguna otra supera a la vez en llegadas y pasos extra; "
              "empate = a menos de 2 errores estándar; entre empatadas, la de menos pasos extra.")
    text(s, 0.6, 0.4, 12, 0.7, "Anexo B · Sesión 1: frontera de Pareto (llegadas frente a pasos extra)", size=26, bold=True)
    image(s, S1 / "pareto.png", 0.6, 1.4, 12.1, 5.6)

    prs.save(OUT)
    # Guion
    total = 0
    lineas = ["# Guion de la presentación", "", "Generado por `docs/slides/build_slides.py` (las mismas frases están en las "
              "notas del orador del PPTX).", "", "| # | Diapositiva | Tiempo |", "|---|---|---|"]
    for n, t, tm, _ in GUION_FILAS:
        if tm != "anexo":
            m, sec = tm.split(" ")[0].split(":")
            total += int(m) * 60 + int(sec)
        lineas.append(f"| {n} | {t} | {tm} |")
    lineas += ["", f"**Total: {total // 60}:{total % 60:02d}** (límite 8:00)", ""]
    for n, t, tm, g in GUION_FILAS:
        lineas += [f"## {n} · {t} ({tm})", "", f"> {g}", ""]
    GUION.write_text("\n".join(lineas), encoding="utf-8")
    print("OK", OUT, f"total {total // 60}:{total % 60:02d}")


if __name__ == "__main__":
    make_assets()
    build()

"""生成 PTC-LIF 的两张示意图（神经元图、实验网络结构图）。

图中标注的数值都由本仓库实现直接算出，不手填：
- 轨迹：ptc_lif.neuron.PTCLIF，参数取实验设计 §2.1 的 (β₊,β₋,β₀)=(7/8,3/8,5/8)；
  同时用 Fraction 做一遍符号递推，两者必须一致才落图。
- 参数量：PTCLIF(128, variant) 的 parameter 计数；投影与分类头按 shd_train.py 的形状计算。
- 结构、超参数、流程：ptc_lif/shd.py 与 ptc_lif/shd_train.py。

每块坐标轴的数据单位等于英寸，可以直接用数值排版；渲染后自动检查
"文字越出卡片""文字互相重叠""卡片互相重叠""卡片越出画布"。

运行：uv run --locked --offline python Docs/figures/make_figures.py
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from ptc_lif.neuron import PTCLIF

OUT = Path(__file__).resolve().parent

plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "Noto Sans SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "savefig.dpi": 200,
    }
)

INK = "#1f2933"
MUTED = "#5d6b7a"

PALETTE = {
    "input": ("#e8f0fb", "#3f6fb0"),
    "neuron": ("#e9f6ee", "#2f7d55"),
    "spike": ("#fdf0e3", "#c2701a"),
    "reset": ("#eef2f7", "#8593a3"),
    "param": ("#f5eefc", "#7c4dbe"),
    "head": ("#fdebf1", "#b3264a"),
    "data": ("#f3f6f9", "#7b8794"),
}

VARIANTS = ("shared", "event", "polarity")


# --------------------------------------------------------------------------- 排版工具
def est_width(text: str, fs: float) -> float:
    """粗略估计文本宽度（英寸）：中日韩字符按 1 em，拉丁按 0.5 em。"""
    total = 0.0
    for ch in text:
        if ord(ch) > 0x2E80:
            total += 1.0
        elif ch == " ":
            total += 0.30
        elif ch in ".,:;|'":
            total += 0.25
        elif ch.isupper() or ch.isdigit():
            total += 0.58
        else:
            total += 0.50
    width = total * fs / 72.0
    return width * 1.12 if "$" in text else width


class Rect:
    def __init__(self, x, y, w, h, name="", container=False):
        self.x, self.y, self.w, self.h, self.name = x, y, w, h, name
        self.container = container

    @property
    def cx(self):
        return self.x + self.w / 2

    @property
    def cy(self):
        return self.y + self.h / 2

    @property
    def x1(self):
        return self.x + self.w

    @property
    def y1(self):
        return self.y + self.h

    def overlaps(self, other, tol=0.012):
        return (self.x < other.x1 - tol and other.x < self.x1 - tol
                and self.y < other.y1 - tol and other.y < self.y1 - tol)


def _contains(outer: Rect, inner: Rect, tol=0.02) -> bool:
    return (outer.x - tol <= inner.x and outer.y - tol <= inner.y
            and outer.x1 + tol >= inner.x1 and outer.y1 + tol >= inner.y1)


class Panel:
    """一块坐标轴，数据单位 = 英寸；负责画卡片/文字并登记自检信息。"""

    def __init__(self, fig, rect_in, fig_w, fig_h):
        x, y, w, h = rect_in
        self.ax = fig.add_axes([x / fig_w, y / fig_h, w / fig_w, h / fig_h])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.set_axis_off()
        self.W, self.H = w, h
        self.checks = []
        self.cards = []
        self.loose = []

    # -- 图元
    def card(self, x, y, w, h, *, key="reset", fc=None, ec=None, lw=1.1, ls="-",
             z=2, radius=0.07, name="", container=False):
        fill, edge = PALETTE[key]
        self.ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fc or fill, edgecolor=ec or edge, linewidth=lw,
                linestyle=ls, zorder=z,
            )
        )
        rect = Rect(x, y, w, h, name or key, container)
        self.cards.append(rect)
        return rect

    def text(self, x, y, s, *, fs=None, loose=False, **kwargs):
        if fs is not None:
            kwargs["fontsize"] = fs
        artist = self.ax.text(x, y, s, **kwargs)
        if loose:
            self.loose.append(artist)
        return artist

    def fit(self, rect, s, *, fs=9.0, pad=0.07, min_fs=5.8, color=INK, weight="normal",
            ha="center", va="center", **kwargs):
        """把文本放进 rect，必要时自动缩小字号，并登记到自检列表。"""
        avail = rect.w - 2 * pad
        widest = max(est_width(line, fs) for line in s.split("\n"))
        if widest > avail:
            fs = max(min_fs, fs * avail / widest)
        artist = self.ax.text(rect.cx, rect.cy, s, fontsize=fs, color=color,
                              fontweight=weight, ha=ha, va=va, zorder=6, **kwargs)
        self.checks.append((artist, rect))
        return artist

    def inside(self, rect, x, y, s, *, fs=9.0, **kwargs):
        """在 rect 内按给定坐标画字，并登记为必须落在 rect 内。"""
        artist = self.ax.text(x, y, s, fontsize=fs, zorder=6, **kwargs)
        self.checks.append((artist, rect))
        return artist

    def heading(self, x, y_top, letter, title, sub=None):
        """字母徽标 + 标题 + 副标题，三者左对齐。"""
        self.ax.add_patch(
            FancyBboxPatch((x, y_top - 0.30), 0.34, 0.30,
                           boxstyle="round,pad=0,rounding_size=0.06",
                           facecolor="#a8324f", edgecolor="none", zorder=3)
        )
        self.text(x + 0.17, y_top - 0.155, letter, fs=10.0, color="white", weight="bold",
                  ha="center", va="center", zorder=4)
        self.text(x + 0.46, y_top - 0.155, title, fs=12.2, ha="left", va="center",
                  weight="bold")
        if sub:
            self.text(x + 0.46, y_top - 0.415, sub, fs=8.6, ha="left", va="center",
                      color=MUTED)

    def arrow(self, start, end, *, color=INK, lw=1.2, ls="-", z=4, head=8):
        self.ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=head, color=color,
                            lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=z)
        )

    def wire(self, points, *, color=INK, lw=1.2, ls="-", z=4, head=8):
        xs, ys = zip(*points)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
        self.arrow(points[-2], points[-1], color=color, lw=lw, ls=ls, z=z, head=head)

    # -- 自检
    def verify(self, fig, label):
        renderer = fig.canvas.get_renderer()
        to_data = self.ax.transData.inverted()

        def box(artist):
            return to_data.transform(artist.get_window_extent(renderer).get_points())

        def inside_center(b, rect):
            cx, cy = (b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2
            return rect.x <= cx <= rect.x1 and rect.y <= cy <= rect.y1

        problems = []
        texts = list(self.ax.texts)  # loose 也在这里面
        # 文字必须完整落在它所属的卡片内（容器卡片不参与）
        for artist in texts:
            b = box(artist)
            for rect in self.cards:
                if rect.container or not inside_center(b, rect):
                    continue
                tol = -0.025  # 要求留出一点边距，贴着边框也算不合格
                if (b[0][0] < rect.x + tol or b[1][0] > rect.x1 - tol
                        or b[0][1] < rect.y + tol or b[1][1] > rect.y1 - tol):
                    problems.append(f"  text leaves card {rect.name}: {artist.get_text()!r}")
        for artist in self.loose:
            b = box(artist)
            if (b[0][0] < -0.02 or b[1][0] > self.W + 0.02
                    or b[0][1] < -0.02 or b[1][1] > self.H + 0.02):
                problems.append(f"  text outside panel: {artist.get_text()!r}")
        for i, a in enumerate(self.cards):
            if a.x < -0.02 or a.y < -0.02 or a.x1 > self.W + 0.02 or a.y1 > self.H + 0.02:
                problems.append(f"  card outside panel: {a.name} ({a.x:.2f},{a.y:.2f})")
            for b in self.cards[i + 1:]:
                if a.overlaps(b):
                    if a.container and _contains(a, b):
                        continue
                    if b.container and _contains(b, a):
                        continue
                    problems.append(f"  cards overlap: {a.name} / {b.name}")

        boxes = [(t, box(t)) for t in texts]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                (ta, pa), (tb, pb) = boxes[i], boxes[j]
                ox = min(pa[1][0], pb[1][0]) - max(pa[0][0], pb[0][0])
                oy = min(pa[1][1], pb[1][1]) - max(pa[0][1], pb[0][1])
                if ox > 0.02 and oy > 0.02:
                    small = min((pa[1][0] - pa[0][0]) * (pa[1][1] - pa[0][1]),
                                (pb[1][0] - pb[0][0]) * (pb[1][1] - pb[0][1]))
                    if ox * oy > 0.15 * small:
                        problems.append(f"  text overlap: {ta.get_text()!r} / {tb.get_text()!r}")

        print(f"[{label}] {'ok' if not problems else f'{len(problems)} issue(s)'}")
        for line in dict.fromkeys(problems):
            print(line)
        return not problems


# --------------------------------------------------------------------------- 数值
RATES = (Fraction(7, 8), Fraction(3, 8), Fraction(5, 8))


def symbolic_trajectories(steps=5):
    """用 Fraction 递推正、负两条轨迹：[(t, I_t, 用的 β 名, s_t, V_t), ...]。"""
    def run(first):
        V, s, rows = Fraction(0), 0, []
        for t in range(1, steps + 1):
            name = {1: "β₊", -1: "β₋", 0: "β₀"}[s]
            beta = {1: RATES[0], -1: RATES[1], 0: RATES[2]}[s]
            current = first if t == 1 else Fraction(0)
            U = beta * V + current
            s = 1 if U >= 1 else (-1 if U <= -1 else 0)
            V = U - s
            rows.append((t, current, name, s, V))
        return rows

    return run(Fraction(3, 2)), run(Fraction(-3, 2))


def implemented_trajectories(steps=5):
    """用真实实现算同一批轨迹，用于核对符号递推。"""
    plus, minus, silent = (math.log(float(r / (1 - r))) for r in RATES)
    model = PTCLIF(1, "polarity").double()
    with torch.no_grad():
        model.a.fill_(silent)
        model.f.fill_((plus + minus) / 2 - silent)
        model.d.fill_((plus - minus) / 2)
        currents = torch.zeros(steps, 2, 1, dtype=torch.float64)
        currents[0, 0], currents[0, 1] = 1.5, -1.5
        out = model(currents)
    return out.post_reset[:, 0, 0].tolist(), out.post_reset[:, 1, 0].tolist()


def param_counts():
    return {v: sum(p.numel() for p in PTCLIF(128, v).parameters()) for v in VARIANTS}


def frac_tex(value: Fraction) -> str:
    sign = "-" if value < 0 else ""
    return f"${sign}\\frac{{{abs(value.numerator)}}}{{{value.denominator}}}$"


# --------------------------------------------------------------------------- 图 1
def figure_neuron(path: Path) -> bool:
    pos_rows, neg_rows = symbolic_trajectories()
    pos_t, neg_t = implemented_trajectories()
    for row in pos_rows:
        assert abs(float(row[4]) - pos_t[row[0] - 1]) < 1e-12, "符号递推≠实现（正支）"
    for row in neg_rows:
        assert abs(float(row[4]) - neg_t[row[0] - 1]) < 1e-12, "符号递推≠实现（负支）"

    fig = plt.figure(figsize=(16.0, 11.2))
    a = Panel(fig, (0.06, 5.88, 15.70, 5.06), 16.0, 11.2)
    b = Panel(fig, (0.06, 0.14, 8.30, 5.56), 16.0, 11.2)
    c = Panel(fig, (8.60, 0.14, 7.20, 5.56), 16.0, 11.2)

    _panel_neuron(a)
    _panel_trajectory(b, pos_rows, neg_rows)
    _panel_variants(c, param_counts())

    fig.savefig(path, bbox_inches="tight", facecolor="white")
    ok = all([a.verify(fig, "图1a"), b.verify(fig, "图1b"), c.verify(fig, "图1c")])
    plt.close(fig)
    print(f"wrote {path}")
    return ok


def _panel_neuron(p: Panel) -> None:
    p.heading(0.06, p.H - 0.02, "a", "PTC-LIF 神经元：一拍内的计算与跨拍门控",
              "一个连续膜电位 $V$，三个输出；衰减率 $\\beta_t$ 由上一拍的离散输出 $s_{t-1}$ 选择")

    band = p.card(0.16, 0.92, 15.38, 3.30, key="reset", fc="#fcfdfe", lw=0.9, radius=0.12,
                  name="band", container=True)
    p.text(band.x + 0.04, band.y1 + 0.12, "PTCLIF 单元（衰减参数逐隐藏通道）", fs=7.8,
           ha="left", va="center", color=MUTED, loose=True)
    p.text(band.x1 - 0.04, band.y1 + 0.12, "前向逐时间步执行；反向整条序列 BPTT", fs=7.8,
           ha="right", va="center", color=MUTED, loose=True)

    y = 2.80
    cur = p.card(0.62, 3.36, 1.92, 0.50, key="input", name="I_t")
    p.fit(cur, "$I_t$ 输入电流", fs=8.6)
    p.ax.add_patch(Circle((1.58, y), 0.145, facecolor="#e6ebf2", edgecolor="#6b7785",
                          lw=1.0, zorder=3))
    p.text(1.58, y, "$+$", fontsize=12.5, ha="center", va="center", zorder=5)
    p.arrow((1.58, 3.36), (1.58, y + 0.15), color="#6b7785")

    ut = p.card(2.20, 2.30, 1.82, 1.00, key="neuron", name="U_t")
    p.arrow((1.73, y), (2.20, y))
    p.text(ut.cx, y + 0.17, "$U_t$", fontsize=14, ha="center", va="center", zorder=6)
    p.text(ut.cx, y - 0.26, "复位前电位", fontsize=7.6, color=MUTED, ha="center", va="center")

    thr = p.card(4.32, 2.28, 2.46, 1.04, key="reset", fc="#f7f9fb", name="threshold")
    p.arrow((4.02, y), (4.32, y))
    p.text(thr.cx, y + 0.23, "阈值比较（固定 $\\pm1$）", fontsize=7.8, color=MUTED,
           ha="center", va="center")
    p.text(thr.cx, y - 0.21, "$s_t=\\mathbf{1}[U_t\\geq1]-\\mathbf{1}[U_t\\leq-1]$", fontsize=8.6,
           ha="center", va="center")

    spk = p.card(7.10, 2.49, 1.94, 0.62, key="spike", name="spike")
    p.arrow((6.78, y), (7.10, y))
    p.fit(spk, "$s_t\\in\\{-1,0,+1\\}$", fs=11.0)

    read = p.card(9.80, 2.46, 5.42, 0.68, key="head", fc="#fdf1f4", ls=(0, (3.5, 2.5)),
                  name="readout")
    p.arrow((9.04, y), (9.80, y))
    p.fit(read, "B1 读出：$\\bar s=\\frac{1}{T}\\sum_{t}s_t$ → $128\\to20$ 分类头", fs=8.4)

    y2 = 1.36
    reset = p.card(6.06, 1.06, 2.10, 0.60, key="reset", name="reset")
    p.arrow((9.60, 2.46), (9.60, y2), color=PALETTE["spike"][1], ls=(0, (4, 2)))
    p.wire([(9.60, y2), (8.16, y2)], color=PALETTE["spike"][1], ls=(0, (4, 2)))
    p.fit(reset, "$V_t=U_t-s_t$（软复位）", fs=8.2)

    state = p.card(3.52, 1.06, 2.10, 0.60, key="neuron", fc="#eff8f2", name="V_t")
    p.arrow((6.06, y2), (5.62, y2), color=PALETTE["spike"][1], ls=(0, (4, 2)))
    p.fit(state, "$V_t$ 膜电位（唯一连续状态）", fs=7.6)

    beta = p.card(0.82, 1.06, 1.62, 0.60, key="param", name="beta")
    p.arrow((3.52, y2), (2.44, y2), color=PALETTE["spike"][1], ls=(0, (4, 2)))
    p.fit(beta, "$\\times\\,\\beta_t$", fs=12.0)

    p.wire([(0.82, y2), (0.40, y2), (0.40, y), (1.43, y)], color=PALETTE["param"][1], lw=1.3)
    p.text(0.53, 2.10, "$\\beta_tV_{t-1}$", fontsize=7.8, color=PALETTE["param"][1],
           rotation=90, ha="center", va="center")

    p.text(0.34, 0.70,
           "① $\\beta_t=\\sigma(a+f\\,|s_{t-1}|+d\\,s_{t-1})$；$a$ 初始化为 $\\mathrm{logit}(0.8)$，"
           "$f=d$ 初始化为 $0$ —— 三组从同一前向行为出发。",
           fs=8.0, ha="left", va="center", color=INK, loose=True)
    p.text(0.34, 0.38,
           "② 门控选择、软复位减项与阈值不参与反传，$\\beta$ 只经 $\\beta_tV_{t-1}$ 得梯度；"
           "每个样本从 $V_0=s_0=0$ 开始。",
           fs=8.0, ha="left", va="center", color=MUTED, loose=True)


def _panel_trajectory(p: Panel, pos_rows, neg_rows) -> None:
    p.heading(0.02, p.H - 0.02, "b", "同一规则的正、负两条轨迹",
              "首拍 $I_1=\\pm1.5$ 后接零输入；$(\\beta_+,\\beta_-,\\beta_0)=(7/8,\\,3/8,\\,5/8)$")

    ax = p.ax.inset_axes([0.11, 0.52, 0.85, 0.355])
    ax.set_facecolor("#fcfdfe")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9aa7b4")
    ax.axhline(0, color="#c3ccd6", lw=0.9, zorder=1)

    ts = [0] + [row[0] for row in pos_rows]
    vp = [0.0] + [float(row[4]) for row in pos_rows]
    vn = [0.0] + [float(row[4]) for row in neg_rows]
    green, orange = PALETTE["neuron"][1], PALETTE["spike"][1]
    ax.fill_between(ts, vp, step="post", color=green, alpha=0.10, zorder=2)
    ax.fill_between(ts, vn, step="post", color=orange, alpha=0.10, zorder=2)
    ax.plot(ts, vp, drawstyle="steps-post", color=green, lw=1.9, zorder=3)
    ax.plot(ts, vn, drawstyle="steps-post", color=orange, lw=1.9, zorder=3)
    ax.scatter(ts[1:], vp[1:], s=24, color="white", edgecolor=green, lw=1.4, zorder=4)
    ax.scatter(ts[1:], vn[1:], s=24, color="white", edgecolor=orange, lw=1.4, zorder=4)

    ax.annotate(frac_tex(pos_rows[0][4]), (1, float(pos_rows[0][4])),
                textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.0,
                color=green)
    ax.annotate(frac_tex(neg_rows[0][4]), (1, float(neg_rows[0][4])),
                textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.0,
                color=orange)

    ax.text(1.5, 0.11, "$\\beta_+$", fontsize=8.0, color=green, ha="center", va="bottom")
    ax.text(1.5, -0.11, "$\\beta_-$", fontsize=8.0, color=orange, ha="center", va="top")
    for t in (2.5, 3.5, 4.5):
        ax.text(t, 0.05, "$\\beta_0$", fontsize=7.6, color=MUTED, ha="center", va="bottom")
    ax.text(0.30, 0.32, "$s_1=+1$", fontsize=7.2, color=green, ha="right", va="center")
    ax.text(0.30, -0.32, "$s_1=-1$", fontsize=7.2, color=orange, ha="right", va="center")
    for t in range(2, 6):
        ax.text(t, -0.02, "$0$", fontsize=7.0, color=MUTED, ha="center", va="top")

    ax.set_xlim(-0.05, 5.55)
    ax.set_ylim(-0.62, 0.62)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["$t{=}1$", "2", "3", "4", "5"], fontsize=7.4, color=MUTED)
    ax.set_yticks([-0.5, 0.0, 0.5])
    ax.set_yticklabels(["$-0.5$", "$0$", "$0.5$"], fontsize=7.4, color=MUTED)
    ax.tick_params(length=2.5, colors="#9aa7b4", pad=1.5)
    ax.set_ylabel("$V_t$", fontsize=9.5, color=MUTED, labelpad=1.5)
    ax.set_xlabel("$t$（时间步）", fontsize=7.4, color=MUTED, labelpad=1.0)

    top = 2.12
    xs = [0.12, 0.70, 1.58, 3.02, 5.06, 6.86]
    rows_y = [top - i * 0.30 for i in range(4)]
    heads = ["$t$", "$I_t$", "本拍 $\\beta$", "$V_t$（$s_1=+1$）", "$V_t$（$s_1=-1$）"]
    p.text(xs[0], rows_y[0], heads[0], fontsize=7.4, ha="left", va="center", color=MUTED,
           loose=True)
    for i, head in enumerate(heads[1:]):
        p.text((xs[i + 1] + xs[i + 2]) / 2, rows_y[0], head, fontsize=7.4, ha="center",
               va="center", color=MUTED, loose=True)
    p.ax.plot([0.10, 7.70], [rows_y[0] - 0.16] * 2, color="#c3ccd6", lw=0.8, zorder=2)

    for j, (pr, nr) in enumerate(zip(pos_rows[:3], neg_rows[:3])):
        yy = rows_y[j + 1]
        p.text(xs[0] + 0.06, yy, f"{pr[0]}", fontsize=7.8, ha="left", va="center", loose=True)
        p.text((xs[1] + xs[2]) / 2, yy, "$+1.5$" if pr[0] == 1 else "$0$", fontsize=7.8,
               ha="center", va="center", loose=True)
        p.text((xs[2] + xs[3]) / 2, yy, f"${pr[2]}$", fontsize=7.8, ha="center", va="center",
               color=green if j == 0 else MUTED, loose=True)
        p.text((xs[3] + xs[4]) / 2, yy, frac_tex(pr[4]), fontsize=7.8, ha="center",
               va="center", color=green, loose=True)
        p.text((xs[4] + xs[5]) / 2, yy, frac_tex(nr[4]), fontsize=7.8, ha="center",
               va="center", color=orange, loose=True)

    p.text(0.10, 0.92,
           "首拍越阈后减 $1$，残差 $\\pm\\frac{1}{2}$ 带着符号进入下一拍，此后每拍只乘 $\\beta_0$。",
           fontsize=8.0, ha="left", va="center", color=INK, loose=True)
    p.text(0.10, 0.58,
           "只改 $\\beta_0$：$V_2$ 不变，$V_3$ 由 $35/128$ 变为 $7/32$ —— 两条分支的差异被静默期保存下来。",
           fontsize=8.0, ha="left", va="center", color=MUTED, loose=True)


def _panel_variants(p: Panel, counts: dict[str, int]) -> None:
    p.heading(0.04, p.H - 0.02, "c", "四个可比配置：第三个参数看什么",
              "主对照 polarity vs event；magnitude 参数量相同但不看符号")

    cards = [
        ("shared", "共享", counts["shared"],
         ["$\\beta_+=\\beta_-=\\beta_0=\\sigma(a)$"], "可学习但不随历史切换的基线"),
        ("event", "仅发放", counts["event"],
         ["$\\beta_+=\\beta_-=\\sigma(a+f)$", "$\\beta_0=\\sigma(a)$"], "只区分上一拍是否发放"),
        ("polarity", "极性", counts["polarity"],
         ["$\\beta_+=\\sigma(a+f+d)$", "$\\beta_-=\\sigma(a+f-d)$", "$\\beta_0=\\sigma(a)$"],
         "与 event 只差正负两支"),
        ("magnitude", "幅度对照", counts["polarity"],
         ["$\\beta_\\pm=\\sigma(a+f+d\\,g(|V_{t-1}|))$", "$\\beta_0=\\sigma(a)$"],
         "同参数量，第三项看幅度"),
    ]

    hy = 4.74
    for x, s in ((0.08, "模型"), (1.34, "参数"), (2.28, "门控（$a,f,d$ 逐通道学习）"),
                 (5.42, "对照回答")):
        p.text(x, hy, s, fontsize=7.4, ha="left", va="center", color=MUTED, loose=True)

    card_h, gap = 0.86, 0.08
    y = hy - 0.12 - card_h
    for name, cn, count, formulas, note in cards:
        dashed = name == "magnitude"
        p.card(0.04, y, 7.12, card_h, key="param" if dashed else "neuron",
               fc="#faf6fe" if dashed else "#fbfdff",
               ls=(0, (4, 3)) if dashed else "-", name=name)
        p.text(0.20, y + card_h - 0.25, name, fontsize=9.2, ha="left", va="center",
               weight="bold", color=PALETTE["param"][1] if dashed else INK)
        p.text(0.20, y + card_h - 0.57, cn, fontsize=7.4, ha="left", va="center", color=MUTED)
        p.text(1.34, y + card_h / 2, f"{count}", fontsize=9.6, ha="left", va="center",
               color=PALETTE["param"][1] if dashed else INK)
        n = len(formulas)
        for i, formula in enumerate(formulas):
            yy = y + card_h / 2 + (n - 1) * 0.145 - i * 0.29
            p.text(2.28, yy, formula, fontsize=8.2, ha="left", va="center")
        p.text(5.42, y + card_h / 2, note, fontsize=7.4, ha="left", va="center", color=MUTED)
        y -= card_h + gap

    base = y + card_h + gap  # 最后一张卡片的底边
    p.text(0.04, base - 0.28, "极性相对 event 每通道只多一个 $d$（128 个标量），不多一个连续膜状态。",
           fontsize=7.8, ha="left", va="center", color=INK, loose=True)
    p.text(0.04, base - 0.54,
           "幅度对照取 $g(r)=2\\min(r,1)-1$；$\\Delta\\beta_+-\\Delta\\beta_-$ 由 $2d$ 控制。",
           fontsize=7.8, ha="left", va="center", color=MUTED, loose=True)


# --------------------------------------------------------------------------- 图 2
def figure_network(path: Path) -> bool:
    fig = plt.figure(figsize=(16.0, 9.4))
    a = Panel(fig, (0.06, 0.10, 11.62, 9.18), 16.0, 9.4)
    b = Panel(fig, (11.86, 0.10, 4.08, 9.18), 16.0, 9.4)

    _panel_architecture(a, param_counts())
    _panel_protocol(b)

    fig.savefig(path, bbox_inches="tight", facecolor="white")
    ok = all([a.verify(fig, "图2a"), b.verify(fig, "图2b")])
    plt.close(fig)
    print(f"wrote {path}")
    return ok


def _panel_architecture(p: Panel, counts: dict[str, int]) -> None:
    p.heading(0.02, p.H - 0.02, "a", "B1 实验网络：单层三值神经元 + 时间平均读出",
              "700 → 128 → 20；无隐藏循环连接，样本之间清空状态；"
              "三组共用同一骨干，唯一变量是衰减的门控结构")

    y = 7.10
    data = p.card(0.16, 6.32, 1.80, 1.56, key="data", name="data")
    p.text(data.cx, y + 0.60, "SHD 事件输入", fontsize=8.8, weight="bold", ha="center",
           va="center")
    p.text(data.cx, y + 0.28, "$140\\times700$ 二值", fontsize=7.6, ha="center", va="center")
    p.text(data.cx, y + 0.02, "10 ms 一格", fontsize=7.2, ha="center", va="center", color=MUTED)
    p.text(data.cx, y - 0.24, "$[0,1.4)$ s", fontsize=7.2, ha="center", va="center", color=MUTED)
    p.text(data.cx, y - 0.50, "同格同通道记 1", fontsize=7.0, ha="center", va="center",
           color=MUTED)

    proj = p.card(2.42, 6.67, 1.52, 0.86, key="input", name="W_in")
    p.arrow((1.96, y), (2.42, y))
    p.text(proj.cx, y + 0.22, "$W_{\\mathrm{in}}$：$700\\to128$", fontsize=7.6, ha="center",
           va="center")
    p.text(proj.cx, y - 0.02, "无偏置", fontsize=7.2, ha="center", va="center")
    p.text(proj.cx, y - 0.26, "Xavier $g{=}4$，89,600", fontsize=6.8, ha="center", va="center",
           color=MUTED)

    body = p.card(4.40, 5.72, 3.20, 2.60, key="neuron", fc="#f2faf5", name="neuron",
                  container=True)
    p.arrow((3.94, y), (4.40, y))
    p.text(body.cx, y + 0.96, "PTCLIF(128)", fontsize=10.4, weight="bold", ha="center",
           va="center")
    p.text(body.cx, y + 0.70, "单层，整序列 BPTT", fontsize=7.2, ha="center", va="center",
           color=MUTED)
    p.text(body.cx, y + 0.38, "$U_t=\\beta_tV_{t-1}+I_t$", fontsize=8.4, ha="center",
           va="center")
    p.text(body.cx, y + 0.08, "$s_t=\\mathbf{1}[U_t\\geq1]-\\mathbf{1}[U_t\\leq-1]$", fontsize=7.6,
           ha="center", va="center")
    p.text(body.cx, y - 0.22, "$V_t=U_t-s_t$（软复位）", fontsize=8.4, ha="center", va="center")
    gate = p.card(4.55, 6.28, 2.90, 0.46, key="param", fc="#f6efff", name="gate")
    p.text(gate.cx, gate.cy, "$\\beta_t=\\sigma(a+f|s_{t-1}|+d\\,s_{t-1})$", fontsize=7.6,
           ha="center", va="center")
    p.text(body.cx, y - 1.04, "变体：shared / event / polarity", fontsize=7.2, ha="center",
           va="center", color=MUTED)

    spk = p.card(8.06, 6.67, 1.50, 0.86, key="spike", name="spike")
    p.arrow((7.60, y), (8.06, y))
    p.text(spk.cx, y + 0.22, "带符号发放", fontsize=7.8, ha="center", va="center")
    p.text(spk.cx, y - 0.08, "$\\{-1,0,+1\\}$", fontsize=8.2, ha="center", va="center")

    pool = p.card(10.02, 6.67, 1.00, 0.86, key="reset", fc="#f4f7fa", name="mean")
    p.arrow((9.56, y), (10.02, y))
    p.text(pool.cx, y + 0.22, "时间均值", fontsize=7.4, ha="center", va="center")
    p.text(pool.cx, y - 0.10, "$\\frac{1}{140}\\sum_t s_t$", fontsize=7.4, ha="center",
           va="center")

    head = p.card(9.60, 5.66, 1.84, 0.78, key="head", name="W_out")
    p.wire([(pool.cx, 6.67), (pool.cx, 6.44), (10.52, 6.44)])
    p.text(head.cx, 6.24, "$W_{\\mathrm{out}}$：$128\\to20$", fontsize=7.6, ha="center",
           va="center")
    p.text(head.cx, 5.98, "有偏置，2,580 参数", fontsize=6.9, ha="center", va="center",
           color=MUTED)
    p.text(head.cx, 5.80, "（$128\\times20+20$）", fontsize=6.9, ha="center", va="center",
           color=MUTED)

    loss = p.card(9.60, 4.66, 1.84, 0.76, key="head", fc="#fdf1f4", ls=(0, (3, 2)),
                  name="loss")
    p.arrow((head.cx, 5.66), (loss.cx, 5.42), color=PALETTE["head"][1])
    p.text(loss.cx, 5.18, "交叉熵 → 类别", fontsize=7.4, ha="center", va="center",
           color=PALETTE["head"][1])
    p.text(loss.cx, 4.92, "argmax 得预测", fontsize=6.9, ha="center", va="center", color=MUTED)

    prep = p.card(0.16, 3.96, 4.20, 1.52, key="data", fc="#f7f9fb", name="prep")
    p.text(prep.x + 0.16, prep.y1 - 0.24, "数据准备（离线，不联网）", fs=8.2, ha="left",
           va="center", weight="bold")
    for i, line in enumerate(("官方 train h5 → 缓存：8,156 / 20 类",
                              "分层 15%：6,931 train / 1,225 val",
                              "切分种子 2026，保存样本 ID",
                              "官方 test 单独缓存，冻结前不读")):
        p.text(prep.x + 0.16, prep.y1 - 0.56 - i * 0.25, line, fs=7.1, ha="left", va="center",
               color=MUTED)

    train = p.card(4.50, 3.96, 4.10, 1.52, key="param", fc="#faf6fe", ls=(0, (4, 3)),
                   name="train")
    p.text(train.x + 0.16, train.y1 - 0.24, "训练设置（三组共用）", fs=8.2, ha="left",
           va="center", weight="bold", color=PALETTE["param"][1])
    for i, line in enumerate(("AdamW，lr $10^{-3}$，wd $10^{-4}$",
                              "batch 128，FP32，60 epoch",
                              "裁剪 1.0，交叉熵损失",
                              "确定性算法 + 配对种子")):
        p.text(train.x + 0.16, train.y1 - 0.56 - i * 0.25, line, fs=7.1, ha="left",
               va="center", color=MUTED)

    table = p.card(0.16, 2.12, 8.44, 1.54, key="reset", fc="#f8fafb", name="params")
    p.text(table.x + 0.16, table.y1 - 0.22, "参数量：极性只多 128 个标量，不多一个连续膜状态",
           fs=8.0, ha="left", va="center", weight="bold")
    cols = [0.32, 1.90, 3.30, 4.70]
    for x, s in zip(cols, ("变体", "神经元衰减参数", "相对 shared", "说明")):
        p.text(x, table.y1 - 0.52, s, fs=7.1, ha="left", va="center", color=MUTED)
    p.ax.plot([0.26, 8.48], [table.y1 - 0.66] * 2, color="#c3ccd6", lw=0.8, zorder=2)
    rows = [
        ("shared", f"{counts['shared']}", "—", "可学习但共用一条保持率"),
        ("event", f"{counts['event']}", f"+{counts['event'] - counts['shared']}",
         "发放后单独一条"),
        ("polarity", f"{counts['polarity']}", f"+{counts['polarity'] - counts['shared']}",
         "正、负两支各一条"),
    ]
    for i, (name, count, delta, note) in enumerate(rows):
        yy = table.y1 - 0.90 - i * 0.24
        p.text(cols[0] + 0.02, yy, name, fs=7.2, ha="left", va="center",
               weight="bold" if name == "polarity" else "normal",
               color=INK if name != "shared" else PALETTE["neuron"][1])
        p.text(cols[1], yy, count, fs=7.2, ha="left", va="center")
        p.text(cols[2], yy, delta, fs=7.2, ha="left", va="center", color=MUTED)
        p.text(cols[3], yy, note, fs=7.2, ha="left", va="center", color=MUTED)

    note = p.card(0.16, 0.80, 8.44, 1.24, key="neuron", fc="#f8fbf9", ls=(0, (2, 3)), lw=0.9,
                  name="absent")
    p.text(note.x + 0.16, note.y1 - 0.22, "这张图里没有的东西", fs=8.0, ha="left", va="center",
           weight="bold", color=PALETTE["neuron"][1])
    absent = (
        "没有隐藏层循环连接，样本之间清空状态",
        "没有可学阈值、多房室或自适应电流",
        "没有发放稀疏惩罚，读出只用时间均值",
        "没有跨变体调参：阈值、复位、预算一致",
        "没有 magnitude 与受控重放（属 B2）",
        "没有能耗或 SOP 结论，只报参数与状态量",
    )
    for i, line in enumerate(absent):
        col, row = divmod(i, 3)
        p.text(note.x + 0.16 + col * 4.20, note.y1 - 0.55 - row * 0.27, "· " + line, fs=7.1,
               ha="left", va="center", color=MUTED)

    legend = p.card(9.60, 2.12, 1.84, 1.86, key="reset", fc="#fcfdfe", name="legend")
    p.text(legend.cx, legend.y1 - 0.22, "图例", fs=7.8, ha="center", va="center",
           weight="bold")
    items = [("data", "数据与缓存"), ("input", "输入投影"), ("neuron", "神经元与状态"),
             ("param", "可学门控"), ("spike", "带符号发放"), ("head", "分类与读出")]
    for i, (key, label) in enumerate(items):
        yy = legend.y1 - 0.52 - i * 0.24
        p.ax.add_patch(plt.Rectangle((legend.x + 0.14, yy - 0.06), 0.26, 0.12,
                                     facecolor=PALETTE[key][0], edgecolor=PALETTE[key][1],
                                     lw=0.9, zorder=3))
        p.text(legend.x + 0.50, yy, label, fs=6.9, ha="left", va="center", color=MUTED)

    p.text(0.16, 0.50, "数据、checkpoint 与运行目录都不入库；本图只描述结构与协议，不代表任何精度结论。",
           fs=7.2, ha="left", va="center", color=MUTED, loose=True)


def _panel_protocol(p: Panel) -> None:
    p.heading(0.04, p.H - 0.02, "b", "运行编排与控制变量",
              "冻结前只用 train/val；测试集在冻结后才打开")

    steps = [
        ("① pilot 选输入增益", ["shared × 种子 100–102",
                               "gain ∈ {1,2,4}，取验证均值",
                               "并列取较小 → 本次选 4"], "data", 1.30),
        ("② 分支暴露审计", ["正/负占用 ≥ 0.1% 且残差 > 0",
                            "不过则先查实现，不冻结"], "reset", 0.92),
        ("③ 冻结 → 正式训练", ["3 变体 × 种子 0–9 = 30 次",
                               "同种子共享初始化与数据顺序"], "neuron", 0.92),
        ("④ 官方测试（单独命令）", ["逐种子准确率 → 配对差值",
                                   "Δ = polarity − event 与 95% CI"], "head", 0.92),
    ]
    y = 8.46
    for title, lines, key, h in steps:
        rect = p.card(0.04, y - h, 4.00, h, key=key, fc="#f8fafb", name=title[:4])
        p.text(rect.x + 0.16, rect.y1 - 0.26, title, fs=8.4, ha="left", va="center",
               weight="bold")
        for i, line in enumerate(lines):
            p.text(rect.x + 0.16, rect.y1 - 0.58 - i * 0.26, line, fs=7.2, ha="left",
                   va="center", color=MUTED)
        y -= h + 0.13

    judge = p.card(0.04, 2.82, 4.00, 1.12, key="param", fc="#faf6fe", ls=(0, (4, 3)),
                   name="judge")
    p.text(judge.x + 0.16, judge.y1 - 0.24, "判定规则（先冻结）", fs=8.2, ha="left",
           va="center", weight="bold", color=PALETTE["param"][1])
    p.text(judge.x + 0.16, judge.y1 - 0.54, "Δ 均值 ≥ +0.5 pp 且区间下限 > 0：", fs=7.2,
           ha="left", va="center", color=MUTED)
    p.text(judge.x + 0.16, judge.y1 - 0.78, "记为本骨干上有正向增益；区间落在", fs=7.2,
           ha="left", va="center", color=MUTED)
    p.text(judge.x + 0.16, judge.y1 - 1.00, "(−0.5,+0.5) 记为差异太小", fs=7.2, ha="left",
           va="center", color=MUTED)

    audit = p.card(0.04, 1.30, 4.00, 1.36, key="reset", fc="#f8fafb", name="b2")
    p.text(audit.x + 0.16, audit.y1 - 0.24, "主线之外（B2，另起一批）", fs=8.2, ha="left",
           va="center", weight="bold")
    for i, line in enumerate(("magnitude 同参数量对照", "同状态一步重放与开关测试",
                              "分支占用、残差与状态漂移", "参数、状态量与耗时分开报")):
        p.text(audit.x + 0.16, audit.y1 - 0.54 - i * 0.24, "· " + line, fs=7.2, ha="left",
               va="center", color=MUTED)

    p.text(0.04, 0.86, "同一输出目录只允许一个进程，暂停点落在安全批次边界。", fs=7.2,
           ha="left", va="center", color=MUTED, loose=True)


if __name__ == "__main__":
    ok = figure_neuron(OUT / "neuron.png")
    ok = figure_network(OUT / "network.png") and ok
    print("layout check passed" if ok else "layout check FAILED")

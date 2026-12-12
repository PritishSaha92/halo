"""Build the four research figures from immutable measurements. Usage: python competition/results/figures.py GRPO_JSONL OUTPUT."""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

P = Path(__file__).resolve().parent
INK = "#15313b"
TEAL = "#00776e"
RED = "#bd4b32"
GREY = "#536972"
PALE = "#dae3e2"
PAPER = "#faf9f5"
mpl.rcParams.update(
    {
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "font.size": 12,
        "svg.fonttype": "none",
        "svg.hashsalt": "halo-v1",
    }
)


def read(name):
    return json.loads((P / name).read_bytes())


def canvas(n, group, title, sub):
    f = plt.figure(figsize=(12, 6.5))
    f.text(0.05, 0.922, f"0{n}    /    {group.upper()}", fontsize=11, color=TEAL, weight="bold")
    f.text(0.05, 0.834, title, weight="bold", fontsize=22)
    f.text(0.05, 0.77, sub, color=GREY, fontsize=12)
    return f


def axes(f, pos, title):
    a = f.add_axes(pos)
    a.set_title(title, loc="left", pad=15, weight="bold", fontsize=13)
    a.tick_params(length=0, pad=7)
    a.grid(axis="x", color=PALE, lw=1)
    a.set_axisbelow(True)
    return a


def save(f, out, num, foot):
    f.text(0.05, 0.048, foot, fontsize=10, color=GREY)
    for ext in ("png", "svg"):
        path = out / f"figure-{num}.{ext}"
        f.savefig(path, dpi=185, metadata={"Date": None} if ext == "svg" else None)
        if ext == "svg":
            path.write_bytes(b"\n".join(line.rstrip() for line in path.read_bytes().splitlines()) + b"\n")
    plt.close(f)


def whisker(a, y, v, scale=1, color=TEAL):
    if v["estimate"] is None:
        a.text(0, y, "undefined")
        return
    lo, hi = np.array(v["ci95"]) * scale
    a.plot([lo, hi], [y, y], lw=2, color=color)
    a.plot(v["estimate"] * scale, y, "o", ms=9, color=color, mec=PAPER, mew=1)


def live(out):
    x = read("live-test.json")["global_metrics"]["all"]
    b, r = x["base"], x["mean_center-final"]

    def change(k):
        return 100 * (r[k] / r["n"] - b[k] / b["n"])

    f = canvas(
        1,
        "Live deployment",
        f"{change('correct'):.1f} more correct and {-change('wrong'):.1f} fewer wrong per 100",
        "1,500 questions  /  3 generation seeds  /  4,500 decisions per policy including forced abstentions",
    )
    a = axes(f, [0.17, 0.39, 0.75, 0.26], "Outcomes per 100 decisions")
    for y, d in enumerate((r, b)):
        left = 0
        for n, color, fg in [
            (d["correct"], TEAL, "white"),
            (d["wrong"], RED, "white"),
            (d["n"] - d["release"], PALE, INK),
        ]:
            w = 100 * n / d["n"]
            a.barh(y, w, left=left, height=0.62, color=color)
            a.text(left + w / 2, y, f"{w:.1f}", ha="center", va="center", color=fg, fontsize=10, weight="bold")
            left += w
    a.set(yticks=[0, 1], yticklabels=["R-m", "Prompted base"], xticks=[], xlim=(0, 100))
    for j, (txt, col) in enumerate([("Correct", TEAL), ("Wrong", RED), ("Withheld", GREY)]):
        f.text(0.17 + j * 0.13, 0.326, txt, color=col, weight="bold")

    def total(d):
        return d["first_tokens"] + d["extra_tokens"]

    for j, (num, title) in enumerate(
        [
            (f"{x['delta']:+.3f}", "Utility per decision"),
            (f"{100 * (total(r) / total(b) - 1):.1f}%", "All generated tokens"),
            (f"{100 * (r['extra_tokens'] / b['extra_tokens'] - 1):.1f}%", "Extra generated tokens"),
        ]
    ):
        f.text(0.17 + 0.27 * j, 0.204, num, fontsize=20, weight="bold", color=TEAL)
        f.text(0.17 + 0.27 * j, 0.15, title, fontsize=11)
    save(
        f,
        out,
        1,
        "Paired 95% interval for the utility gain  [{:.3f}, {:.3f}].  Withheld includes choices blocked by the release rule.".format(
            *x["ci95"]
        ),
    )


def allocation(out, d):
    f = canvas(
        2,
        "Paired outcomes",
        "Where did the policy try to rescue an error?",
        "Selection rate on rescuable errors minus the rate on other errors, within initial confidence bins.",
    )
    for j, action in enumerate(["SEARCH", "CHECK"]):
        rows = d["rescue_by_first_confidence"]["pooled"][action]
        a = axes(f, [0.145 + 0.450 * j, 0.235, 0.285, 0.415], action + "   /   percentage points")
        a.axvline(0, color=INK, lw=1)
        for i, row in enumerate(rows):
            stat = row["policies"][d["selected"]]["rescue_minus_nonrescue_selection_rate"]
            whisker(a, 4 - i, stat, 100, TEAL if j == 0 else RED)
            a.text(
                1.02,
                4 - i,
                f"{row['rescue_slots']} / {row['nonrescue_slots']}",
                transform=a.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=10,
            )
        a.set(
            yticks=range(5),
            yticklabels=[f"{r['bin'][0]:.1f} – {r['bin'][1]:.1f}" for r in rows[::-1]],
            xlim=(-12, 38),
            xticks=[-10, 0, 10, 20, 30],
            ylim=(-0.5, 4.5),
        )
    f.text(
        0.05,
        0.125,
        "Counts show rescuable / other incorrect first answers. Only the highest SEARCH bin excludes zero.",
        size=11,
    )
    save(
        f,
        out,
        2,
        "Selected R-m, both slots. Intervals are pointwise 95% question bootstraps. Only 12 CHECK choices overall.",
    )


def costs(out, d):
    p = read("fixed-decisions.json")["penalty"]
    f = canvas(
        3,
        "Three paired training seeds",
        "The cost of an error changes which policy wins",
        "R-m minus SFT utility per decision. All choices, costs of verification and the 0.75 release threshold stay fixed.",
    )
    a = axes(f, [0.13, 0.24, 0.34, 0.405], "At the registered penalty of 3")
    a.axvspan(-0.005, 0.005, color=PALE)
    c = d["primary"]["pooled"]["contrasts"]
    for i, (m, s) in enumerate(zip(d["checkpoints"]["mean_center"], d["checkpoints"]["sft"], strict=True)):
        whisker(a, 3 - i, c[m + "_minus_" + s])
    whisker(a, 0, c["mean_center_minus_sft"], color=INK)
    a.set(yticks=range(4), yticklabels=["Mean", "Seed 2", "Seed 1", "Seed 0"], ylim=(-0.5, 3.5), xlim=(-0.01, 0.084))
    a = axes(f, [0.57, 0.24, 0.37, 0.405], "Revaluing the same decisions")
    x = np.array([v["penalty"] for v in p["curve"]])
    y = np.array([v["estimate"] for v in p["curve"]])
    low, high = np.array([v["ci95"] for v in p["curve"]]).T
    a.fill_between(x, low, high, color="#cce7df")
    a.plot(x, y, color=TEAL, lw=2)
    a.axhline(0, color=INK, lw=1)
    a.axvline(3, color=GREY, ls="--", lw=1)
    z = p["equal_utility"]
    a.scatter(z["estimate"], 0, color=RED, zorder=5)
    a.annotate(
        f"Break-even {z['estimate']:.2f}",
        (z["estimate"], 0),
        xytext=(-35, 46),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": RED},
        size=11,
    )
    a.set(xlim=(0, 6), xlabel="Penalty for a wrong delivery")
    f.text(0.13, 0.135, "Shaded tie band   ±0.005", size=11)
    save(
        f,
        out,
        3,
        "95% question intervals conditional on these training seeds. Break-even interval  [{:.2f}, {:.2f}]. Revaluation is post hoc.".format(
            *z["ci95"]
        ),
    )


def normalization(out, d, grpo):
    r = read("../verification/training/advantage-report-6000.json")
    if hashlib.sha256(grpo.read_bytes()).hexdigest() != r["grpo_sha256"]:
        raise ValueError("Unexpected rewards")
    rewards = np.array([json.loads(row)["rewards"] for row in grpo.read_bytes().splitlines()])
    spreads = np.ptp(np.rint(20000 * rewards), axis=1) / 20000
    near = spreads < 0.05
    if near.sum() != r["groups_below_cutoff"] or len(spreads) != 11111:
        raise ValueError("Spread mismatch")
    f = canvas(
        4,
        "Reward normalization",
        "Near ties receive very different training weights",
        f"{near.sum():,} of {len(spreads):,} groups ({near.mean():.2%}) have a maximum minus minimum reward below 0.05.",
    )
    a = axes(f, [0.11, 0.26, 0.34, 0.37], "Training groups by reward spread")
    bins = [0, 0.05, 0.5, 1, 2, 3, 4.5]
    counts = np.histogram(spreads, bins)[0]
    a.barh(range(6), counts, color=[RED] + [TEAL] * 5, height=0.66)
    a.set(
        yticks=range(6), yticklabels=["<0.05", "0.05–0.5", "0.5–1", "1–2", "2–3", "≥3"], xlim=(0, max(counts) * 1.24)
    )
    a.invert_yaxis()
    for i, n in enumerate(counts):
        a.text(n + max(counts) * 0.025, i, f"{n:,}", va="center", fontsize=10)
    a = axes(f, [0.586, 0.26, 0.35, 0.37], "Near ties’ share of squared advantage")
    a.set_xscale("log")
    a.set(
        xlim=(0.0001, 100),
        ylim=(-0.6, 1.6),
        yticks=[0, 1],
        yticklabels=["R-z", "R-m"],
        xlabel="Percent, logarithmic scale",
        xticks=[0.0001, 0.01, 1, 100],
        xticklabels=["0.0001", "0.01", "1", "100"],
    )
    for i, n in enumerate(["z_norm", "mean_center"]):
        v = r["methods"][n]["fraction_below_cutoff"] * 100
        a.plot([0.0001, v], [i, i], color=TEAL, lw=3)
        a.plot(v, i, "o", color=TEAL, ms=9)
        a.text(v, i + 0.23, f"{v:.4g}%", ha="center", fontsize=12, weight="bold")
    s = d["primary"]["pooled"]["contrasts"][d["selected"] + "_minus_z_norm-final"]
    f.text(
        0.05,
        0.122,
        "R-m minus R-z utility at seed 0    {:+.4f}    [95% interval {:+.4f}, {:+.4f}]".format(
            s["estimate"], *s["ci95"]
        ),
        size=12,
        weight="bold",
    )
    save(
        f,
        out,
        4,
        "One pass over the training rewards. Squared advantage measures reward weighting before gradient computation.",
    )


if __name__ == "__main__":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    d = read("paired.json")
    live(out)
    allocation(out, d)
    costs(out, d)
    normalization(out, d, Path(sys.argv[1]))

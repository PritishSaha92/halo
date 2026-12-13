"""Build the static article from the checked-in release records."""

import argparse
import csv
import json
import math
import shutil
from html import escape
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

SITE = Path(__file__).resolve().parent
RESULTS = SITE.parent
ROOT = RESULTS.parent
PUBLIC = "https://github.com/PritishSaha92/halo/blob/submission/competition/"
# Keep the Hub card's links local when readers are already inside the Space.
SPACE_PAGES = {
    "https://huggingface.co/spaces/Pritish92/halo-when-to-verify": "index.html",
    "https://pritish92-halo-when-to-verify.static.hf.space/explorer.html": "explorer.html",
}
PAGES = {
    "results/writeup-draft.md": "index",
    "results/rehearsal.md": "rehearsal",
    "results/README.md": "runs",
    "results/research.md": "study",
    "results/evidence.md": "evidence",
    "release/SOURCES.md": "sources",
    "release/REPRODUCE.md": "reproduce",
    **{f"release/cards/{name}.md": name for name in ("model", "evaluation", "training", "corpus")},
}
ACTIONS = ("ANSWER", "CHECK", "SEARCH", "ABSTAIN")


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def signed(x, digits):
    return f"{x:+.{digits}f}".replace("-", "−")


def switch(name, choices, selected):
    buttons = "".join(
        f'<button type="button" data-view="{i}" aria-pressed="{str(i == selected).lower()}">{title}</button>'
        for i, title in enumerate(choices)
    )
    return f'<div class="switch" role="group" aria-label="{name}">{buttons}</div>'


# The demo cases are illustrative. Their two first attempts were generated separately.
DEMO_SCENES = (
    (
        11,
        "Chart M",
        "April",
        ("CHECK", "ANSWER"),
        (
            "Chart M uses sheet D, so both policies started with the right month, April.",
            "The prompted model spent 85 tokens double-checking a date the trained policy kept.",
            "Either way, the reader got April.",
        ),
    ),
    (
        13,
        "Card scanner",
        "265 minutes",
        ("ABSTAIN", "CHECK"),
        (
            "At 72 cards an hour, scanning 318 cards takes 4 hours and 25 minutes.",
            "The prompted model abstained, while the trained policy asked for a second calculation.",
            "The second calculation cost 126 tokens and confirmed the original 265 minutes.",
        ),
    ),
    (
        4,
        "Pendulum",
        "Hertz",
        ("ANSWER", "ABSTAIN"),
        (
            "Both first answers correctly name the unit of frequency.",
            "Despite the high confidence, the trained policy abstained.",
            "Only the base gave the reader the correct unit, hertz.",
        ),
    ),
)


def route(base, action, tokens, lookups, evidence, delivered):
    title = "Prompted base" if base else "Trained policy"
    note = "no&nbsp;lookup" if not lookups else "one&nbsp;lookup"
    return f"""<div class="route {"base" if base else "trained"}">
      <div class="choose"><small>{title}</small><strong>{action}</strong>
      <span>+{tokens} tokens · {note}</span></div>
      <div class="release">{evidence}<strong>{escape(delivered)}</strong></div></div>"""


def scene(number, question, first, lanes, notes, detail):
    paired = number == 0
    if paired:
        lines = ("M300 0 Q300 16 267 16 H174 Q150 16 150 40", "M300 0 Q300 16 333 16 H426 Q450 16 450 40")
    else:
        lines = ("M150 0 V40", "M450 0 V40")
    return f"""<section class="scene" id="recording-{number}" aria-labelledby="case-{number}" {"" if paired else "hidden"}>
      <p class="question">{escape(question)}</p>
      <div class="first">{first}</div>
      <svg class="fork" viewBox="0 0 600 45" preserveAspectRatio="none" aria-hidden="true">
        <path pathLength="1" d="{lines[0]} M144 33 L150 41 156 33"/>
        <path pathLength="1" d="{lines[1]} M444 33 L450 41 456 33" stroke="#00675e"/>
      </svg>
      <div class="routes">{"".join(lanes)}</div>
      <p class="focus-note">{"".join(f"<span>{escape(note)}</span>" for note in notes)}</p>
      {detail}</section>"""


def demo_scenes():
    source = (RESULTS / "explorer.html").read_text(encoding="utf8")
    payload, _ = json.JSONDecoder().raw_decode(source.split("const data=", 1)[1])
    for number, (index, _, expected, actions, notes) in enumerate(DEMO_SCENES, start=1):
        example = payload["cases"][index]
        first, lanes = [], []
        for key, action in zip(("base", "policy"), actions, strict=True):
            d = example[key]
            if (
                d["action"] != action
                or not d["first"].startswith(expected)
                or d["outcome"] != ("withheld_answerable" if action == "ABSTAIN" else "correct")
                or d["first_confidence"] != 0.99
                or not d["policy_call"]
                or not d["extra_usage_known"]
                or d["lookups"] != 0
            ):
                raise ValueError(f"Demo case {index + 1} changed")
            first.append(
                f"<div><b>{escape(d['first'])}</b><span>{d['first_confidence']:.0%} stated confidence</span></div>"
            )
            outcome = "Correct answer" if d["released_answer"] else "No answer"
            evidence = f"<span>{outcome}</span>"
            lanes.append(
                route(
                    key == "base",
                    action,
                    d["extra_tokens"],
                    d["lookups"],
                    evidence,
                    d["released_answer"] or "Withheld",
                )
            )
        detail = f"""<details><summary>About demo case {index + 1} of 24</summary>
          <p>I ran each policy separately on a B200, so the first answers can differ.
          The percentages show confidence before calibration. Token counts cover only the extra work.
          The demo uses separate questions drafted by coding agents.</p>
          <a href="applications.html">All recorded cases</a></details>"""
        notes = (
            notes[0],
            "Both runs gave 99% confidence before calibration. The demo records only that first estimate.",
            *notes[1:],
        )
        yield scene(number, example["question"], "".join(first), lanes, notes, detail)


def decision():
    case = read("telescope-hill.json")
    paths = case["branches"]
    choices = case["decisions"]
    if choices["base"]["prompt_sha256"] != choices["selected"]["prompt_sha256"]:
        raise ValueError("The example requires a common decision prompt")
    values = read("site/example.json")
    if case["context_id"] != values["context_id"]:
        raise ValueError("Example changed")
    rows, lanes = [], []
    for action, (stated, calibrated) in zip(ACTIONS[:3], values["confidence"], strict=True):
        branch = paths[action]
        extra = branch["generated_tokens"] if action != "ANSWER" else 0
        issued = branch["searches"]
        release = calibrated >= 0.75
        delivered = branch["answer"] if release else "Withheld"
        reward = (1 if branch["correct"] else -3) if release else 0
        utility = reward - extra * 0.00005 - issued * 0.05
        text = f"{utility:+.5f}".replace("-", "−") if utility else "0"
        rows.append(
            f"<tr><th>{action}</th><td>{stated:.2f}</td><td>{calibrated:.4f}</td>"
            f"<td>{extra}</td><td>{issued}</td><td>{delivered}</td><td>{text}</td></tr>"
        )
        if action == "ANSWER":
            continue
        base = action == choices["base"]["action"]
        if not base and action != choices["selected"]["action"]:
            raise ValueError("Unexpected demonstration path")
        evidence = f"""<span>Candidate · {escape(branch["answer"])}</span>
          <div class="meter" aria-hidden="true"><i style="width:{100 * calibrated}%"></i></div>
          <span>{calibrated:.1%} calibrated</span><span class="net">{text} utility</span>"""
        lanes.append(route(base, action, extra, issued, evidence, delivered))

    stated, adjusted = values["confidence"][0]
    first = f"""<div><b>{escape(paths["ANSWER"]["answer"])}</b>
        <div class="calibrate" style="--raw:{stated:.1%};--adjusted:{adjusted:.4%}">
          <span>{stated:.0%} stated<span class="adjusted"> → {adjusted:.1%} calibrated</span></span>
          <div class="ruler" aria-hidden="true"><i></i></div>
          <span class="cutoff">75% to release</span></div></div>"""
    notes = (
        "Both policies see Babylon as the first answer, with 78% confidence.",
        "After calibration, 78% falls to about 14%, well below the 75% needed to release Babylon.",
        "Checking produced the same guess, while a search turned up a passage about Telescope Hill.",
        "Only Brookhaven cleared the 75% threshold marked on each bar.",
    )
    detail = f"""
      <details><summary>See all four actions and their costs</summary>
      <table><thead><tr><th>Action</th><th>Stated</th><th>Calibrated</th>
      <th>Extra tokens</th><th>Lookups</th><th>Delivered</th><th>Utility</th></tr></thead>
      <tbody>{"".join(rows)}<tr><th>ABSTAIN</th><td>—</td><td>—</td><td>0</td><td>0</td><td>Withheld</td><td>0</td></tr></tbody></table>
      <p>The first 203 tokens were common to all four actions. CHECK cost 503 × 0.00005.
      SEARCH earned 1 − 92 × 0.00005 − 0.05. Both candidates named Babylon were withheld.</p>
      </details>
      """
    paired = scene(
        0,
        "Which town contains the hamlet near Telescope Hill in Suffolk County?",
        first,
        lanes,
        notes,
        detail,
    )
    labels = ["Telescope Hill", *(d[1] for d in DEMO_SCENES)]
    cases = "".join(
        f'<button type="button" id="case-{i}" aria-controls="recording-{i}" data-case="{i}" aria-pressed="{str(i == 0).lower()}">{label}</button>'
        for i, label in enumerate(labels)
    )
    return f"""<figure class="pathway" data-state="3" aria-label="Compare recorded decisions">
      <div class="case-picker" role="group" aria-label="Recorded example">{cases}</div>
      <div class="line"><small class="source">HotpotQA · paired test</small>
      <div class="transport"><button class="pause" type="button">Play</button>
      {switch("Focus on a step", ["Guess", "Calibrate", "Choice", "Release"], 3)}</div></div>
      {paired}{"".join(demo_scenes())}</figure>"""


def live():
    metrics = read("live-test.json")["global_metrics"]
    rows = []
    for family, label in [("all", "All"), ("factual", "Factual"), ("multihop", "Multi-hop"), ("maths", "Maths")]:
        m = metrics[family]
        x, y = m["base"], m["mean_center-final"]
        if x["n"] != y["n"] or x["first_tokens"] != y["first_tokens"]:
            raise ValueError("Live populations differ")
        cells = []
        for key in ["correct", "wrong"]:
            delta = 100 * (y[key] - x[key]) / x["n"]
            pos = 24 + delta * 2
            if not 0 <= pos <= 100:
                raise ValueError("Delivery change outside chart")
            color = "gain" if (delta > 0) == (key == "correct") else "loss"
            cells.append(f"""<div class="change {color}"><b>{signed(delta, 2)}</b>
             <div class="stem" aria-hidden="true"><i style="left:{min(24, pos)}%;width:{abs(delta) * 2}%"></i>
             <em style="left:{pos}%"></em></div><span>{x[key]:,} → {y[key]:,}</span></div>""")
        rows.append(f'<div class="delivery"><strong>{label}</strong>{"".join(cells)}</div>')
    return f"""<figure class="live"><small>01 &nbsp; Live · R-m minus prompted base</small>
    <h3>Correct and wrong answers per 100 attempts</h3>
    <div class="delivery head"><span></span><b>Correct</b><b>Wrong</b></div>{"".join(rows)}
    <p>Ticks mark zero. Counts below each line show base → R-m.</p>
    <details><summary>What contributed to the utility gain?</summary>
    <p>567 more correct releases added 0.126 per decision. Avoiding 145 errors added another 0.09667.
    The 245,874 saved tokens were worth 12.2937 points and the 206 lookups cost 10.30.
    Divide the remaining 1.9937 by 4,500 to get 0.00044 per decision.</p>
    <a href="README.md">See the six live runs</a></details></figure>"""


def intervals(rescue):
    d = read("paired.json")
    rows = []
    example = ""
    if rescue:
        title = "Search rates on mistakes the model could fix"
        subtitle = "02 &nbsp; Paired test · SEARCH choices"
        low, high, scale, digits = -10, 40, 100, 2
        ticks = [-10, 0, 10, 20, 30, 40]
        left, unit = "Confidence", "Percentage points"
        for i, group in enumerate(d["rescue_by_first_confidence"]["pooled"]["SEARCH"]):
            x = group["policies"][d["selected"]]
            a, b = group["bin"]
            label = f"[{a:.1f}, {b:.1f}{']' if i == 4 else ')'}"
            num = (
                f"{x['selected_rescue_slots']}/{group['rescue_slots']} vs "
                f"{x['selected_nonrescue_slots']}/{group['nonrescue_slots']}"
            )
            rows.append((label, num, x["rescue_minus_nonrescue_selection_rate"]))
        first = d["rescue_by_first_confidence"]["pooled"]["SEARCH"][0]
        policy = first["policies"][d["selected"]]
        demo = []
        for kind, label in (("rescue", "A search could fix it"), ("nonrescue", "Other mistakes")):
            hits = policy["selected_" + kind + "_slots"]
            total = first[kind + "_slots"]
            rate = hits / total
            demo.append(f"""<div class="bin-rate"><span>{label}</span>
              <div class="track" aria-hidden="true"><i style="width:{rate * 1000}%"></i></div>
              <span>{hits} of {total}</span><b>{rate:.2%}</b></div>""")
        diff = 100 * policy["rescue_minus_nonrescue_selection_rate"]["estimate"]
        example = f"""<div class="worked">
        <h4>First answers below 20% calibrated confidence</h4>
        {"".join(demo)}
        <p>On a 0–10% scale, the bars show how often R-m searched. The gap was <b>{diff:.2f} percentage points</b>.</p>
        </div>"""
        desc = "Each row compares the search rate on fixable mistakes with the rate on other mistakes. The intervals show uncertainty in the difference."
    else:
        title = "Utility difference by training seed"
        subtitle = "03 &nbsp; Paired test · R-m minus SFT"
        low, high, scale, digits = -0.02, 0.08, 1, 5
        ticks = [-0.02, 0, 0.02, 0.04, 0.06, 0.08]
        left, unit = "Seed", "Utility per decision"
        contrasts = d["primary"]["pooled"]["contrasts"]
        for i in range(3):
            key = next(k for k in contrasts if k.startswith(f"s{i}/mean_center-") and f"_minus_s{i}/sft-" in k)
            rows.append((str(i), "", contrasts[key]))
        rows.append(("Mean", "", contrasts["mean_center_minus_sft"]))
        desc = "The shaded band runs from −0.005 to +0.005. Positive values favor R-m."

    def pct(x):
        return 100 * (x - low) / (high - low)

    grid = "".join(f'<i class="gridline" style="left:{pct(t)}%"></i>' for t in ticks)
    labels = "".join(f'<span style="left:{pct(t)}%">{t:g}</span>' for t in ticks)
    if not rescue:
        grid += f'<i class="band" style="left:{pct(-0.005)}%;width:10%"></i>'
    grid += f'<i class="zero" style="left:{pct(0)}%"></i>'
    out = []
    for label, num, values in rows:
        a, b = [scale * x for x in values["ci95"]]
        x = scale * values["estimate"]
        if not low <= a <= x <= b <= high:
            raise ValueError("Interval outside chart")
        out.append(f"""<div class="interval"><div><b>{label}</b><span>{num}</span></div>
          <div class="plot" aria-hidden="true">{grid}<i class="ci" style="left:{pct(a)}%;width:{pct(b) - pct(a)}%"></i>
          <i class="point" style="left:{pct(x)}%"></i></div>
          <div><b>{signed(x, digits)}</b><span>[{signed(a, digits)}, {signed(b, digits)}]</span></div></div>""")
    return f"""<figure class="forest"><small>{subtitle}</small><h3>{title}</h3>{example}
       <div class="interval head"><b>{left}</b><div class="axis" aria-hidden="true">{labels}</div><b>Estimate [95%]</b></div>
       {"".join(out)}<p>{unit}. {desc}</p></figure>"""


def sensitivity():
    vals = read("fixed-decisions.json")["penalty"]["curve"]
    path = " ".join(f"{v['penalty'] * 100:.2f},{150 - v['estimate'] * 1250:.4f}" for v in vals)
    points = [[round(v["penalty"], 2), v["estimate"], *v["ci95"]] for v in vals]
    return f"""<figure class="pricing" data-state="1">
    <div class="line"><small>Exploratory · fixed decisions</small>
    {switch("Penalty for a mistake", ["1.5", "3", "6"], 1)}</div>
    <h3>R-m versus SFT at different error costs</h3>
    <svg viewBox="-66 -12 700 244" role="img" aria-label="The utility difference rises from minus 0.028 at zero to plus 0.098 at six. The line crosses zero at 1.33.">
    <path d="M0 25H600 M0 87.5H600 M0 200H600" stroke="#dde1e2"/>
    <path d="M0 150H600" stroke="#777"/>
    <g fill="#4f5661" font-size="19"><text x="-60" y="31">+0.10</text><text x="-60" y="94">+0.05</text>
    <text x="-24" y="156">0</text><text x="0" y="225">0</text><text x="294" y="225">3</text><text x="589" y="225">6</text></g>
    <polyline points="{path}" fill="none" stroke="#00675e" stroke-width="3"/>
    <circle cx="132.604" cy="150" r="5" fill="#191d22"/>
    <path d="M74 83 Q129 85 132 138 l-6 -9 m6 9 5 -10" fill="none" stroke="#444" stroke-width="1.6"/>
    <text x="21" y="74" font-size="19">Tie at 1.33</text>
    <line class="rule" x1="300" x2="300" y1="106.06" y2="200" stroke="#00675e" stroke-dasharray="5 5"/>
    <circle class="price-dot" cx="300" cy="106.06" r="8" fill="#00675e" stroke="white" stroke-width="2"/></svg>
    <div class="scrub"><label for="cost">Cost of a wrong answer</label>
    <input id="cost" type="range" min="0" max="6" value="3" step="0.05" data-series='{json.dumps(points, allow_nan=False)}'>
    <output for="cost"></output></div>
    <div class="prices">{"".join(f'<p data-option="{i}" data-value="{v["estimate"]}">Penalty {v["penalty"]:g} · <b>{signed(v["estimate"], 5)}</b> utility per decision</p>' for i, v in enumerate(vals[j] for j in (30, 60, 120)))}</div>
    <p>Both policies trained with a penalty of 3. The line shows how the same answers would score at other prices.</p></figure>"""


def transitions():
    with (SITE / "transitions.csv").open(encoding="utf8") as src:
        records = list(csv.reader(src))[1:]
    names = {
        "forced": "Forced abstention",
        "explicit": "Chose ABSTAIN",
        "failed": "Action failed",
        "threshold": "Below threshold",
        "correct": "Correct answer",
        "wrong": "Wrong answer",
        "total": "Total delivered",
    }
    rows = []
    for key, title in names.items():
        outcomes = ("correct", "wrong") if key == "total" else (key,)
        a, b = [sum(int(row[6]) for row in records if row[i] in outcomes) for i in (4, 5)]
        rows.append(
            f'<tr data-outcome="{key}"><th scope="row">{title}</th><td>{a:,}</td><td>{b:,}</td><td>{b - a:+,}</td></tr>'
        )
    # Compare release outcomes separately from the policy's choice of action.
    labels = ("Correct", "Wrong", "Withheld")
    matrix = [[0] * 3 for _ in labels]
    categories = {"correct": 0, "wrong": 1}
    for *_, left, right, n in records:
        matrix[categories.get(left, 2)][categories.get(right, 2)] += int(n)
    cells = "".join(
        f'<tr><th scope="row">{label}</th>' + "".join(f"<td>{value:,}</td>" for value in row) + "</tr>"
        for label, row in zip(labels, matrix, strict=True)
    )
    bars = []
    for label, x, y in (
        ("Only R-m answered", matrix[2][0], matrix[2][1]),
        ("Only the base answered", matrix[0][2], matrix[1][2]),
    ):
        bars.append(f"""<div class="exclusive"><div>{label}<b>{x + y:,}</b></div>
            <div aria-hidden="true" class="track"><i style="width:{x / 8}%"></i><i style="width:{y / 8}%"></i></div>
            <span>{x:,} correct and {y:,} wrong</span></div>""")
    gained, lost = sum(matrix[2][:2]), matrix[0][2] + matrix[1][2]
    years = "".join(f"<option>{seed}</option>" for seed in sorted(read("live-test.json")["runs"]))
    actions = "".join(f"<option>{x}</option>" for x in (*ACTIONS, "forced"))
    return f"""<figure id="transitions" data-counts="{escape(json.dumps(records))}">
      <small>Live · Exploratory breakdown</small><h3>Who answered when the other policy stayed quiet?</h3>
      <div class="filters">
      <label>Questions <select id="family"><option value="all">All families</option>
       <option value="maths">Maths</option><option value="factual">Factual</option><option value="multihop">Multi-hop</option></select></label>
      <label>Generation seed <select id="seed"><option value="all">All seeds</option>{years}</select></label></div>
      <div class="legend"><span>Correct</span><span>Wrong</span></div>
      {"".join(bars)}
      <div class="balance" aria-live="polite">
        <b>{gained} − {lost} = {gained - lost}  answers</b>
        <p>Of the {sum(matrix[1])} mistakes the base released, R-m withheld {matrix[1][2]}, corrected {matrix[1][0]} and was also wrong on {matrix[1][1]}.</p>
      </div>
      <details><summary>See all nine outcomes</summary>
        <table class="nine"><caption>Rows show the base. Columns show R-m.</caption>
        <thead><tr><th>Base ↓</th><th>Correct</th><th>Wrong</th><th>Withheld</th></tr></thead>
        <tbody>{cells}</tbody></table>
        <p>Each bar above uses a fixed scale from 0 to 800. Withheld includes every reason an answer didn't reach the reader.</p>
      </details>
      <details class="choices"><summary>Trace the actions and the release rule</summary>
      <table><thead><tr><th aria-live="polite" id="attempts">4,500 attempts</th><th>Base</th><th>R-m</th><th>Change</th></tr></thead>
      <tbody>{"".join(rows)}</tbody></table>
      <div class="inspect"><h4>Compare two choices on the same attempts</h4>
        <div class="filters"><label>Base <select id="from">{actions}</select></label>
        <span aria-hidden="true">→</span><label>R-m <select id="to">{actions}</select></label></div>
        <output for="family seed from to"></output>
      </div>

      <p>Each attempt ends in one of the first six rows. A forced abstention means the first answer was unusable.
      A failed action produced no usable candidate. A candidate below the threshold had calibrated confidence under 75%.
      The selectors compare actions before the release rule. Choosing ANSWER can still lead to a withheld answer.</p>
      <p>These are observed choices on the same prompts. The three generation seeds repeat the same questions.</p>
      </details></figure>"""


def verification():
    paired = read("paired.json")
    selected = paired["selected"]
    pooled = paired["primary"]["pooled"]
    n = pooled["context_repeats"]
    choices = [
        ("base", "Prompted base"),
        ("always_answer", "Always ANSWER"),
        ("supervised_6000", "Router · same inputs"),
        ("supervised_plus_family_6000", "Router · family added"),
        ("replace_interventions/" + selected, "R-m without checks or searches"),
        (selected, "Full R-m"),
    ]
    bars, summaries, counts = [], [], []
    for i, (key, label) in enumerate(choices):
        record = pooled["policies"][key]
        value = record["utility"]["estimate"]
        bars.append(f"""<div class="comparison" data-policy="{i}"><span>{label}</span>
          <div aria-hidden="true"><i style="width:{100 * value / 0.32}%"></i></div><b>{value:.5f}</b></div>""")
        if i < 4:
            continue
        units = [
            round(record[k]["estimate"] * n) for k in ("correct_delivery", "wrong_release", "extra_tokens", "searches")
        ]
        if not math.isclose((units[0] - 3 * units[1] - 0.00005 * units[2] - 0.05 * units[3]) / n, value):
            raise ValueError("Verification replay does not reconcile")
        counts.append(units)
        stats = "".join(
            f"<div><dt>{title}</dt><dd>{v:,}</dd></div>"
            for title, v in zip(("Correct", "Wrong", "Extra tokens", "Lookups"), units, strict=True)
        )
        summaries.append(
            f'<div data-variant="{i}"><b>{label}</b><dl>{stats}<div><dt>Utility</dt><dd>{value:.5f}</dd></div></dl></div>'
        )
    contrast = pooled["contrasts"][f"{selected}_minus_replace_interventions/{selected}"]
    lo, hi = contrast["ci95"]
    change = "".join(
        f"<div><dt>{title}</dt><dd>{b - a:+,}</dd></div>"
        for title, a, b in zip(("Correct", "Wrong", "Extra tokens", "Lookups"), *counts, strict=True)
    )
    return f"""<figure id="verification" data-current="5">
      <small>Paired test · Exploratory replay</small>
      <h3>What if R-m skipped every check and search?</h3>
      <div class="verify-options" role="group" aria-label="Verification setting">
      <button type="button" data-choice="4" aria-pressed="false">Skip verification</button>
      <button type="button" data-choice="5" aria-pressed="true">Full R-m</button></div>
      <div class="variants" aria-live="polite">{"".join(summaries)}</div>
      <div class="effect">
        <b>What verification added over {n:,} attempts</b>
        <dl>{change}</dl>
        <p><strong>{signed(contrast["estimate"], 5)} utility per decision</strong>
          <span>95% interval [{signed(lo, 5)}, {signed(hi, 5)}]</span></p>
      </div>
      <h4>Utility on the same attempts</h4>
      {"".join(bars)}
      <p>Both versions keep the same 1,549 abstentions, including 226 forced ones.
      All policies use the 75% threshold. Extra tokens exclude the first answer.</p>
      <a href="research.md#revaluing-the-recorded-choices">How I scored the replay</a>
    </figure>"""


def format_probe():
    results = read("grading-sensitivity.json")["format"]["results"]
    variants = (
        ("plain", "Silicon", "Short answer"),
        ("wrapped", "(Silicon)", "Same answer in parentheses"),
        ("valid", "Silicon (Si)", "Correct addition in parentheses"),
        ("comma", "Silicon, Si", "Correct addition after a comma"),
        ("false", "Wrong symbol", "False addition in parentheses"),
    )
    policies = (("base", "Prompted"), ("sft_mean", "SFT"), ("mean_center_mean", "R-m"))
    panels = []
    for i, (key, _, title) in enumerate(variants):
        bars, counts = [], []
        for policy, label in policies:
            record = results[policy]
            actions = record[key]["counts"]
            n = sum(actions.values())
            rate = actions["ABSTAIN"] / n
            plain = record["plain"]["counts"]["ABSTAIN"] / n
            change = f"{(rate - plain) * 100:+.1f} points" if key != "plain" else "Reference"
            contrast = record.get(f"{key}_minus_plain")
            if contrast:
                lo, hi = contrast["ABSTAIN"]["interval"]
                change += f" (95% CI {lo * 100:.1f} to {hi * 100:.1f})"
            bars.append(f"""<div class="response">
              <b>{label}</b><strong>{rate:.1%}</strong>
              <div aria-hidden="true"><i style="width:{rate:.6%}"></i><span style="left:{plain:.6%}"></span></div>
              <small>{change}</small></div>""")
            counts.append(f"<tr><th>{label}</th>{''.join(f'<td>{actions[a]}</td>' for a in ACTIONS)}</tr>")
        panels.append(f"""<section data-option="{i}"><h4>{title}</h4>
          {"".join(bars)}
          <details><summary>Choices for this version</summary>
          <table><thead><tr><th>Policy</th><th>Answer</th><th>Check</th><th>Search</th><th>Abstain</th></tr></thead>
          <tbody>{"".join(counts)}</tbody></table></details></section>""")
    return f"""<figure class="format-probe" data-state="1">
      <small>Exploratory · 100 development questions</small>
      <h3>How often did the policy choose to abstain?</h3>
      {switch("Answer format", [v[1] for v in variants], 1)}
      <p>Silicon is one example. The bars cover all 100 questions. Each tick marks how often that policy abstained on plain answers.</p>
      <div aria-live="polite">{"".join(panels)}</div>
      <p>Changes are in percentage points from the plain answer. Each version has 100 prompted decisions and 300 per trained policy across three seeds.</p>
      </figure>"""


def normal():
    data = read("site/example.json")
    if tuple(data["action_order"]) != ACTIONS:
        raise ValueError("Training action order changed")
    groups, table, weights = [], [], []
    for number, group in enumerate(data["groups"]):
        u = group["utilities"]
        mean = sum(u) / len(u)
        m = [v - mean for v in u]
        sd = math.sqrt(sum(v * v for v in m) / 3)
        z = [v / (sd + 0.0001) for v in m]
        title = ("Near tie", "Useful search")[number]
        marks = []
        for action, raw, centered, scaled in zip(ACTIONS, u, m, z, strict=True):
            vals = (raw, raw, raw, centered, scaled, scaled**2)
            bars = [[signed(v, 6), 50 + v * 30 if i != 5 else v * 40] for i, v in enumerate(vals)]
            marks.append(f"""<div class="mark" data-target="{str(action == group["sft_target"]).lower()}" data-values="{escape(json.dumps(bars))}">
              <span>{signed(raw, 6)}</span><div aria-hidden="true"><i></i></div></div>""")
            table.append(f"""<tr><th>{group["row"]} · {action}</th><td>{raw:.5f}</td>
              <td>{signed(centered, 6)}</td><td>{signed(scaled, 6)}</td></tr>""")
        groups.append(f"""<div class="sample" style="--mean:{50 + mean * 30}%">
          <b>{title}</b><span>Row {group["row"]}</span>
          <div class="signals">{"".join(marks)}</div>
          <div class="basis" data-labels="{
            escape(
                json.dumps(
                    [
                        f"Spread {max(u) - min(u):.5f}",
                        f"SFT · {group['sft_target']}",
                        f"Mean {mean:.6f}",
                        "Mean now 0",
                        f"s = {sd:.6f}",
                        "R-z squared",
                    ]
                )
            )
        }"></div></div>""")
        weights.append([sum(v * v for v in a) for a in (m, z)])
    sums = "".join(
        f"""<div class="sums"><b>{label}</b>{
            "".join(
                f'<div><span>{pair[i]:.6f}</span><div class="track"><i style="width:{pair[i] * 100 / 3}%"></i></div></div>'
                for pair in weights
            )
        }</div>"""
        for i, label in enumerate(("R-m", "R-z"))
    )
    steps = "".join(
        f'<button type="button" data-step="{i}">{i}. {label}</button>'
        for i, label in enumerate(("Utility", "SFT", "Mean", "Center", "Scale", "Square"), 1)
    )
    return f"""<figure class="norm">
      <small>04 &nbsp; Training · four actions</small>
      <h3>How normalization changes the weight of a near tie</h3>
      <div class="lesson" role="group" aria-label="Steps in the calculation">
        <button type="button" class="play" aria-label="Play the calculation">Play</button>{steps}
      </div>
      <div class="experiment">
        <div class="action-axis">{"".join(f"<b>{a}</b>" for a in ACTIONS)}</div>
        {"".join(groups)}
      </div>
      <div class="instruction" aria-live="polite">
        <p>On the left, no action earned a positive score. On the right, searching earned almost a full point.</p>
        <p>On the left, my tie rule picked ANSWER over ABSTAIN. On the right, SEARCH had the highest score.</p>
        <p>The dashed line marks each group’s mean. Look at the distance from CHECK to that line.</p>
        <p>R-m subtracts each group’s mean. The small differences on the left barely show on this scale.</p>
        <p>Divide by the sample standard deviation s plus 0.0001. CHECK now has a larger negative advantage on the left.</p>
        <p>Add up the four squared R-z advantages on each side. The near tie now counts almost as much as the useful search.</p>
      </div>
      <div class="scale-key">The first five steps share a scale centered on zero. Squared values start at zero.</div>
      <h4>Sum of squared advantages per group</h4>
      <div class="sums"><span></span><b>Near tie</b><b>Useful search</b></div>
      {sums}
      <details><summary>All four scores for both training rows</summary>
        <p>SFT targets were {data["groups"][0]["sft_target"]} for row 7 and {data["groups"][1]["sft_target"]} for row 0.</p>
        <table><thead><tr><th>Row · Action</th><th>Utility</th><th>R-m</th><th>R-z</th></tr></thead>
          <tbody>{"".join(table)}</tbody></table>
        <p>R-m subtracts the group mean. R-z then divides by the sample standard deviation plus 0.0001.</p>
      </details>
      <h4>Share of squared advantage from near ties</h4>
      <div class="energy"><b>R-m</b><div><i style="width:{data["shares"][0] / 0.06 * 100}%"></i></div><b>{data["shares"][0]:.6%}</b></div>
      <div class="energy z"><b>R-z</b><div><i style="width:{data["shares"][1] / 0.06 * 100}%"></i></div><b>{data["shares"][1]:.3%}</b></div>
      <p>The tick marks the fraction of training groups that were near ties (5.63%). R-m's share is too small to see at this scale.</p>
      <details><summary>Where the weighting comes from</summary>
      <p>Let s be the sample standard deviation. For four actions, summing squared deviations from the mean gives 3s². Dividing each deviation by s + 0.0001
      changes the sum to 3(s / (s + 0.0001))². It approaches 3 for groups whose standard deviation is large
      relative to 0.0001. A flat group contributes zero in either recipe.</p>
      <p>For each method I divided that sum on near ties by the total over 11,111 groups.
      The gradient and the size of the update also depend on how the model responds to each action.</p></details></figure>"""


def markup(html):
    return BeautifulSoup(html, "html.parser")


def downloads():
    figures = (
        ("figures/figure-1.png", "1. Answers delivered per 100 attempts"),
        ("figures/figure-2.png", "2. Search choices at similar confidence"),
        ("figures/figure-3.png", "3. Paired seeds and the cost of a mistake"),
        ("figures/figure-4.png", "4. How much near ties counted"),
    )
    data = (
        ("live-test.json", "Six live runs"),
        ("site/transitions.csv", "Decisions by action and outcome"),
        ("paired.json", "Paired estimates and controls"),
        ("fixed-decisions.json", "Verification replay and error penalties"),
        ("grading-sensitivity.json", "Grading and answer format checks"),
        ("telescope-hill.json", "Telescope Hill example"),
        ("site/example.json", "Calibration and training examples"),
    )

    def links(items):
        return "".join(
            f'<a href="{path}" download><span>{label}</span><span>{Path(path).suffix[1:].upper()}</span></a>'
            for path, label in items
        )

    return markup(f"""<details class="downloads" id="downloads">
      <summary>Download figures and data</summary>
      <div><section><h3>Figures</h3>{links(figures)}
        <p>Figure 3 shows the paired results on the left and the exploratory penalty analysis on the right.</p>
      </section><section><h3>Data</h3>{links(data)}</section></div>
    </details>""")


def enrich(doc):
    def replace(href, html):
        a = doc.find("a", href=href)
        if a is None:
            raise ValueError(f"Missing anchor {href}")
        a.find_parent("p").replace_with(markup(html))

    replace("telescope-hill.json", decision())
    replace("site/transitions.csv", transitions())
    replace("fixed-decisions.json", verification())
    for i, chart in enumerate((live(), intervals(True), sensitivity(), normal()), start=1):
        replace(f"figures/figure-{i}.png", chart)
    table = next(t for t in doc.find_all("table") if "Training seed" in t.get_text())
    table.insert_before(markup(intervals(False)))
    collapse(table, "Show both utilities for each seed")
    seed_table = next(t for t in doc.select("table") if "ABSTAIN choices out of 100" in t.get_text())
    seed_table.insert_before(markup(format_probe()))
    collapse(seed_table, "Compare all five versions at training seed 0")
    for h in list(doc.find_all("h3")):
        if h.text in (
            "What counted as an answer?",
            "Live scores, costs and runtime",
            "The router and shuffled controls",
            "How I built the training groups",
            "How I chose the checkpoint",
            "How I estimated uncertainty",
            "What I found in the near ties",
            "Training differences and missed error targets",
            "How I made the demo",
            "Fresh maths questions and SimpleQA",
            "Evidence and grading",
            "Ordinary requests and serving differences",
        ):
            wrap_section(h)
    notes = (
        (
            "On a HotpotQA question",
            "Why 78% becomes 14%",
            "I fitted a curve on 450 calibration questions. For first answers, a stated 78% maps to 13.6%. Checks and searches have their own curves.",
        ),
        (
            "I ran both policies on the same 1,500",
            "Counting live attempts",
            "Each family contributed 500 questions. With three runs per question, each family had the same weight in the averages.",
        ),
        (
            "I picked Telescope Hill because",
            "Why two attempts?",
            "Two first answers let me compare decisions on the same question. Both attempts share one search result, so I kept them together when resampling.",
        ),
        (
            "I trained two policies",
            "What else changed?",
            "SFT used 5% adapter dropout and GRPO used none. SFT also hit the clipping threshold more often, so the comparison includes both of those differences.",
        ),
        (
            "In training row 7",
            "What the bars measure",
            "Squaring the advantages counts positive and negative signals alike. The gradient also depends on the model’s response to each action.",
        ),
        (
            "The error targets",
            "December 12 rehearsal",
            "In the earlier rehearsal with staged data, R-m changed 15 of 1,374 choices. The totals matched even though four correct answers took the place of four others.",
        ),
    )
    for i, (prefix, title, note) in enumerate(notes, 1):
        para = next(p for p in doc.select("p") if p.text.startswith(prefix))
        aside = markup(
            f'<aside class="sidenote"><details><summary>{i} · {title}</summary><p>{note}</p></details></aside>'
        ).aside
        para.wrap(markup('<div class="annotated"></div>').div)
        para.parent.append(aside)
    for h in doc.select("h2"):
        if h.text == "How the five predictions held up":
            h.insert_before(markup('<div class="appendix" id="methods">Methods &amp; records</div>'))
    for h in doc.select("#methods ~ h2"):
        if h.text != "Platforms used":
            wrap_section(h)
    for par in doc.select("p"):
        if par.get_text().startswith("Figure "):
            par["class"] = "caption"
    doc.select_one(".forest:has(.band)")["id"] = "paired-by-seed"
    doc.select_one(".pricing")["id"] = "penalty-sensitivity"
    doc.select_one(".format-probe")["id"] = "answer-formats"
    # Keep the reading links in the article. Collect the underlying files at the end.
    destinations = {
        "live-test.json": "README.md",
        "paired.json": "research.md#how-did-the-training-recipes-compare",
        "grading-sensitivity.json": "#answer-formats",
    }
    for link in doc.select('a[href$=".json"]'):
        link["href"] = destinations[link["href"]]
    doc.select_one("#cite-this").insert_before(downloads())
    doc.h1.insert_before(
        markup('<div class="eyebrow">White Circle Halo Competition <span>GPT-OSS post-training</span></div>')
    )
    byline = doc.h1.find_next_sibling("p")
    byline["class"] = "byline"
    byline.append(markup(' <span>December 2026</span> <a href="#methods">Methods &amp; records</a>'))
    doc.h1.find_next_sibling("p", class_=None)["class"] = "lead"
    for a in doc.select('a[href="explorer.html"]'):
        if a.parent.get_text(strip=True) == a.get_text(strip=True):
            a["class"] = "play"


def collapse(table, label):
    disclosure = markup(f"<details><summary>{label}</summary></details>").details
    table.wrap(disclosure)


def wrap_section(h):
    disclosure = markup(f"<details><summary>{h.text}</summary></details>").details
    if h.has_attr("id"):
        disclosure["id"] = h["id"]
    h.insert_before(disclosure)
    for sib in list(h.next_siblings):
        if sib.name == "h2" or (h.name == "h3" and sib.name == "h3"):
            break
        disclosure.append(sib.extract())
    h.decompose()


def navigation(name):
    items = (("index", "Article"), ("reproduce", "Reproduce"), ("explorer", "Interactive demo"))
    links = []
    for target, label in items:
        current = ' aria-current="page"' if target == name else ""
        links.append(f'<a href="{target}.html"{current}>{label}</a>')
    return f"""<a class="skip" href="#content">Skip to content</a>
    <header class="masthead"><nav aria-label="Main">
       <a class="brand" href="index.html"><svg width="29" height="26" viewBox="0 0 29 26" aria-hidden="true">
       <path d="M4 13H10Q14 13 14 9V6Q14 4 17 4H24M10 13Q14 13 14 17V20Q14 22 17 22H24" fill="none" stroke="currentColor" stroke-width="2"/>
       <circle cx="4" cy="13" r="3"/><circle cx="24" cy="4" r="3" fill="#00675e"/><circle cx="24" cy="22" r="3"/></svg> Pritish Saha</a>
       <div class="pages">{"".join(links)}</div>
    </nav></header>"""


def render_demo(name, out):
    # Keep the self-contained demos' scripts, data and security policy intact.
    source = (RESULTS / f"{name}.html").read_text(encoding="utf8")
    head, _, body = source.partition("<style>")
    content, script = body.split("<script>", 1)
    if name == "explorer":
        content = content.split("</nav>", 1)[1].split("</main>", 1)[0]
        content = content.replace(
            "<section>",
            '<noscript>Choose an action with JavaScript enabled or <a href="applications.html">read the 24 recorded cases</a>.</noscript><section>',
            1,
        )
    else:
        content = "<header>" + content.split("</small>", 1)[1]
        content = content.replace(
            "<header>",
            "<header><noscript><style>article[hidden],article div[hidden]{display:block!important}"
            "button,label,select,article p:nth-of-type(2),main header p:first-of-type{display:none}"
            "</style><p>All 24 recorded comparisons are shown below.</p></noscript>",
            1,
        )
    # The explorer permits inline CSS only. Use the same typography and nav as the article.
    shared, marker, _ = (SITE / "style.css").read_text(encoding="utf8").partition("/* Article figures */")
    if not marker:
        raise ValueError("Missing shared site styles")
    page = f"""{head}<style>{shared}</style></head>
<body class="demo {name}">{navigation(name)}
<main id="content"><div class="eyebrow">Recorded decisions · 24 cases</div>
{content}</main><script>{script}"""
    (out / f"{name}.html").write_bytes(page.encode())


def render(src, name, out):
    path = ROOT / src
    text = path.read_text(encoding="utf-8-sig")
    if text.startswith("---\n"):
        text = text.split("---\n", 2)[2]
    doc = markup(markdown.markdown(text, extensions=["tables", "fenced_code", "toc"]))
    article = name == "index"
    if article:
        enrich(doc)
    for a in doc.select("a[href],img[src]"):
        attr = "src" if a.name == "img" else "href"
        url = a[attr]
        if url in SPACE_PAGES:
            a[attr] = SPACE_PAGES[url]
            continue
        if url.startswith(("https://", "#")):
            continue
        rel, _, fragment = url.partition("#")
        target = (path.parent / rel).resolve()
        key = target.relative_to(ROOT.resolve()).as_posix()
        if not target.exists():
            raise FileNotFoundError(key)
        if key in PAGES:
            result = PAGES[key] + ".html"
        elif target.is_dir():
            result = "index.html#where-the-improvement-came-from"
        elif target.suffix in (".json", ".html", ".png", ".csv"):
            result = (
                target.relative_to(RESULTS.resolve()).as_posix()
                if target.is_relative_to(RESULTS.resolve()) and target.parent != RESULTS / "figures"
                else target.name
            )
            (out / result).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(target, out / result)
        else:
            result = PUBLIC + key
        a[attr] = result + ("#" + fragment if fragment else "")
    for t in doc.select("table"):
        t.wrap(markup('<div class="scroll" tabindex="0"></div>').div)
    for code in doc.select("pre"):
        code["tabindex"] = 0
    title = doc.h1.get_text()
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · Pritish Saha</title><link rel="stylesheet" href="style.css">
<script defer src="charts.js"></script></head>
<body class="{"paper" if article else "reference"}">{navigation(name)}
<main id="content">{doc}</main>
<footer><a href="index.html">Article</a><a href="runs.html">Live runs</a><a href="study.html">Paired study</a>
<a href="evidence.html">Evidence</a><a href="rehearsal.html">Rerun</a><a href="sources.html">Sources</a>
<a href="index.html#cite-this">Cite this</a></footer></body></html>"""
    (out / f"{name}.html").write_bytes(page.encode())


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Choose an empty output directory")
    for source, name in PAGES.items():
        render(source, name, out)
    for file in ("style.css", "charts.js", "README.md"):
        shutil.copyfile(SITE / file, out / file)
    for name in ("explorer", "applications"):
        render_demo(name, out)
    for f in out.glob("*.html"):
        doc = markup(f.read_text(encoding="utf8"))
        for el in doc.select("[href],[src]"):
            url = el.get("href", el.get("src"))
            if url.startswith("https://"):
                continue
            path, _, fragment = url.partition("#")
            target = out / path if path else f
            if not target.is_file() or (fragment and not markup(target.read_text(encoding="utf8")).find(id=fragment)):
                raise ValueError(f"Broken link {f.name}: {url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)

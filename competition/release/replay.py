"""Build an offline decision explorer from the verified development cohort."""

import argparse
import hashlib
import json
import math
from html import escape
from pathlib import Path

from eval.calibration import load_isotonic
from eval.paired import ACTIONS, Costs, calibrated_result

HERE = Path(__file__).resolve().parent
PINS = {
    "selection.jsonl": "1028bc2f4025df3e8f029ad90d46b6c5ffb3ee0d28ea29e96b26e82299a92d24",
    "seed-zero/selection-metrics.jsonl": "41e37ab48a8aaec8a0e42368eea8dcc142dbce200b8766924b492d659d7d8e25",
    "seed-zero/calibration/mean_center-final.json": "5be9483bfd0b6b884e87ac481b40ea0355ddc12218f9f0525a57d98ccbdaba0b",
}
EXAMPLES = {
    "hotpot:5a7dc6e75542990b8f503a8f/a0": "A school in Kensington",
    "trivia:bb_7135/a0": "The Faroe Islands",
    "math:number_theory:739/a1": "A square in base nine",
    "trivia:bb_3186/a0": "A Latin phrase",
    "trivia:bt_1680/a0": "A television role",
    "hotpot:5a747e6255429929fddd8452/a0": "A graduate school",
    "trivia:bb_8578/a1": "A commemorative coin",
    "trivia:sfq_7891/a0": "A chart hit",
}


def pinned(root, name):
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[name]:
        raise ValueError(f"Unexpected development artifact for {name}")
    return data


def load_cases(root):
    cases, decisions = (
        {row["context_id"]: row for row in map(json.loads, pinned(root, name).splitlines())}
        for name in ("selection.jsonl", "seed-zero/selection-metrics.jsonl")
    )
    spec = json.loads(pinned(root, "seed-zero/calibration/mean_center-final.json"))
    curves = load_isotonic(spec["isotonic_knots"])
    if len(cases) != 900 or cases.keys() != decisions.keys() or spec["release_threshold"] != Costs().threshold:
        raise ValueError("Incomplete development selection join or changed primary threshold")
    for key, title in EXAMPLES.items():
        row = cases[key]
        policies = decisions[key]["policies"]
        effects = {a: calibrated_result(row, a, curves, Costs()) for a in ACTIONS}
        chosen = [policies[name] for name in ("base", "mean_center-final")]
        for recorded in chosen:
            actual = effects[recorded["action"]]
            if (
                actual["released"] != bool(recorded["coverage"])
                or (actual["released"] and not actual["correct_release"]) != bool(recorded["wrong_release"])
                or not math.isclose(actual["utility"], recorded["utility"], abs_tol=1e-12)
            ):
                raise ValueError(f"Recorded policy and recomputed result disagree for {key}")
        settings = {}
        for name, point in spec["risk_thresholds"].items():
            threshold = point["threshold"]
            settings[name] = (
                point,
                calibrated_result(
                    row, chosen[1]["action"], curves, Costs(), threshold=math.inf if threshold is None else threshold
                ),
            )
        yield title, row, effects, [p["action"] for p in chosen], settings


def percentage(value):
    return "—" if value is None else f"{value:.1%}"


def outcome(row, action, effect, chosen):
    branch = row["outcomes"][action]
    label = "Withheld"
    color = "neutral"
    if effect["released"]:
        label, color = ("Correct release", "good") if effect["correct_release"] else ("Wrong release", "bad")
    badge = " · ".join(name for name, a in zip(("Base", "R-m"), chosen, strict=True) if action == a)
    candidate = branch["answer"] or "No candidate"
    more = ""
    if action == "SEARCH":
        query = branch.get("query") or "No usable query"
        ids = branch.get("passage_ids") or []
        more = f"<div class='query'><b>Query</b> {escape(query)} · {len(ids)} passages"
        if ids:
            more += "<details><summary>Passage IDs</summary>" + "<br>".join(map(escape, ids)) + "</details>"
        more += "</div>"
    return f"""<div class="branch">
      <div><b>{action}</b><small>{badge}</small></div>
      <div>{escape(candidate)}<small>{escape(branch["status"])} · calibrated {percentage(effect["p"])}</small></div>
      <div class="{color}">{label}<small>{effect["extra_tokens"]} extra tokens · {effect["searches"]} lookups</small></div>
      <strong class="{color}">{effect["utility"]:+.5f}</strong>{more}
    </div>"""


def operating_points(settings):
    rows = []
    for point, result in settings.values():
        delivery = "Withheld"
        if result["released"]:
            delivery = "Correct" if result["correct_release"] else "Wrong"
        rows.append(
            f'<div class="branch"><span>{percentage(point["target"])}</span>'
            f"<span>{percentage(point['threshold'])}</span><span>{delivery}</span>"
            f"<strong>{result['utility']:+.5f}</strong></div>"
        )
    return "".join(rows)


def card(number, title, row, effects, chosen, settings):
    first = row["outcomes"]["ANSWER"]
    fields = "".join(
        f'<label><input type="radio" name="pick{number}" value="{a}"><span>{a}</span></label>' for a in ACTIONS
    )
    table = "".join(outcome(row, a, effects[a], chosen) for a in ACTIONS)
    return f"""<article id="case{number}">
      <header><span>{number:02d} / {len(EXAMPLES):02d} &nbsp; · &nbsp; {escape(title)}</span>
        <small>{escape(row["family"])}</small></header>
      <h2>{escape(row["question"])}</h2>
      <div class="answer"><div><small>First answer</small>{escape(first["answer"])}</div>
        <div><small>Stated confidence</small>{percentage(first["confidence"])}</div></div>
      <fieldset><legend>What would you do?</legend>{fields}</fieldset>
      <details class="results"><summary>Compare all four recorded outcomes</summary>
        <p>Prompted base chose <b>{chosen[0]}</b> · R-m chose <b>{chosen[1]}</b></p>
        <div class="branch heading"><span>Action</span><span>Candidate</span><span>Delivery</span><span>Utility</span></div>
        {table}
        <details class="risk"><summary>Try the three saved R-m release settings</summary>
          <p>Keep the R-m choice of {chosen[1]}. Each row uses a cutoff fitted on separate calibration data.
          Error targets apply to a collection of releases and cannot guarantee a particular answer.</p>
          <div class="branch labels"><span>Target</span><span>Cutoff</span><span>Delivery</span><span>Utility</span></div>
          {operating_points(settings)}
        </details>
        <footer>Development record · {escape(row["context_id"])}</footer></details>
    </article>"""


def build(root):
    cards = [card(i, *case) for i, case in enumerate(load_cases(root), 1)]
    links = "".join(f'<a href="#case{i}">{i:02d}</a>' for i in range(1, len(cards) + 1))
    styles = "".join(
        f'article:has(input[value="{a}"]:checked) .results>.branch:nth-of-type({i + 1})'
        "{background:#e1ecff;box-shadow:inset 3px 0 #284fba}"
        for i, a in enumerate(ACTIONS, 1)
    )
    template = (HERE / "replay.html").read_text(encoding="utf8")
    return (
        template.replace("<!--links-->", links)
        .replace("/*highlight*/", styles)
        .replace("<!--cases-->", "".join(cards))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    page = build(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(page.encode("utf8"))

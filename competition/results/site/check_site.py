"""Run with Python 3.12+, Markdown 3.10.2 and beautifulsoup4 4.15.0.

From the checkout run python competition/results/site/check_site.py.
Build with python competition/results/site/build.py PATH_TO_EMPTY_DIRECTORY.
Only the output directory goes to the static Space. The demo uses recorded cases.
Supply --audit PATH_TO_EXPORT/audit.jsonl for the optional training-data check.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import build
import transitions


def check_audit(path):
    data = build.read("site/example.json")
    examples = {g["row"]: g for g in data["groups"]}
    answers = ties = 0
    energy = [0.0, 0.0]
    total = [0.0, 0.0]
    errors = {}
    ids = set()
    n = 0
    with path.open("rb") as source:
        for r in map(json.loads, source):
            if r["status"] != "exported":
                continue
            assert r["training_row"] == n
            u = [r["utilities"][a] for a in build.ACTIONS]
            if n in examples:
                example = examples.pop(n)
                assert example["utilities"] == u and example["sft_target"] == r["action"]
            if r["action"] == "ANSWER":
                answers += 1
                ties += r["utilities"]["ANSWER"] == r["utilities"]["ABSTAIN"] == max(u) == 0
            n += 1
            # The two prices are integral in units of 1/20,000.
            ticks = [round(x * 20000) for x in u]
            near = max(ticks) - min(ticks) < 1000
            if near:
                assert r["utilities"]["ANSWER"] == r["utilities"]["ABSTAIN"] == 0
                assert r["utilities"]["CHECK"] < 0 and r["utilities"]["SEARCH"] < 0
                ids.add(r["context_id"].rsplit("/a", 1)[0])
                status = r["branch_status"]["SEARCH"]
                errors[status] = errors.get(status, 0) + 1
            ss = sum((x - sum(u) / 4) ** 2 for x in u)
            for i, v in enumerate([ss, ss / (math.sqrt(ss / 3) + 0.0001) ** 2]):
                total[i] += v
                if near:
                    energy[i] += v
    assert not examples and n == 11111
    assert (answers, ties) == (8123, 3091)
    assert len(ids) == 378 and errors == {"parse_error": 324, "truncated": 301}
    for i in range(2):
        assert math.isclose(energy[i] / total[i], data["shares"][i], rel_tol=1e-10)


def check_site(graded):
    test = build.read("live-test.json")
    a, b = (test["global_metrics"]["all"][k] for k in ("base", "mean_center-final"))
    assert a["n"] == b["n"] == 4500
    assert a["first_tokens"] == b["first_tokens"] == 943509
    assert a["extra_tokens"] - b["extra_tokens"] == 245874
    assert b["correct"] - a["correct"] == 567 and a["wrong"] - b["wrong"] == 145
    assert b["lookups"] - a["lookups"] == 206
    for item, key in [(a, "base_mean"), (b, "adapter_mean")]:
        u = item["correct"] - 3 * item["wrong"] - 0.00005 * item["extra_tokens"] - 0.05 * item["lookups"]
        assert math.isclose(u / item["n"], test[key], abs_tol=1e-12)
    paired = build.read("paired.json")
    fixed = build.read("fixed-decisions.json")
    # The digest identifies the input JSONL shared by the reports.
    prov = paired["provenance"]
    assert prov["paired_sha256"] == fixed["paired_sha256"]
    assert prov["frozen_choices_digest"] == fixed["choices_digest"]
    if graded:
        assert hashlib.sha256(graded.read_bytes()).hexdigest() == fixed["paired_sha256"]
    hashes = build.read("site/example.json")["calibration_sha256"]
    for label, key in [("base", "base"), ("mean_center-final", paired["selected"])]:
        assert hashes[label] == prov["policies"][key]["calibration_sha256"]
    contrasts = paired["primary"]["pooled"]["contrasts"]
    primary = contrasts["mean_center_minus_sft"]
    assert primary["ci95"][0] > 0.005
    curve = fixed["penalty"]["curve"]
    assert [x["penalty"] for x in curve] == [i * 0.05 for i in range(121)]
    assert math.isclose(curve[60]["estimate"], primary["estimate"], abs_tol=1e-12)
    assert round(fixed["penalty"]["equal_utility"]["estimate"], 2) == 1.33
    with TemporaryDirectory() as directory:
        out = Path(directory)
        build.build(out)
        index = build.markup((out / "index.html").read_text(encoding="utf8"))
        assert len(list(out.glob("*.html"))) == 13
        assert index.select_one("main > h1:first-child")
        assert index.select_one('.byline a[href="#methods"]').text == "Methods"
        assert index.select_one("#methods").text == "Methods"
        assert "White Circle Halo Competition" in index.get_text()
        card = build.markup((out / "model.html").read_bytes())
        assert [a["href"] for a in card.select("main a[href]")][:2] == ["index.html", "explorer.html"]
        for name in ("index", "reproduce", "explorer", "applications"):
            page = build.markup((out / f"{name}.html").read_bytes())
            assert page.select_one("main#content")
            assert [(a.text, a["href"]) for a in page.select("nav .pages a")] == [
                ("Article", "index.html"),
                ("Reproduce", "reproduce.html"),
                ("Interactive demo", "explorer.html"),
            ]
            current = page.select('nav [aria-current="page"]')
            assert [a["href"] for a in current] == ([] if name == "applications" else [f"{name}.html"])
            if name in ("explorer", "applications"):
                source = (build.RESULTS / f"{name}.html").read_text(encoding="utf8")
                assert page.script.string == build.markup(source).script.string
                if name == "explorer":
                    assert page.select_one("[http-equiv]") == build.markup(source).select_one("[http-equiv]")
        assert index.select_one('.pathway + p a[href="explorer.html"]')
        assert len(index.select("figure")) == 9 and len(index.select(".switch button")) == 12
        assert not index.select("details figure")
        assert len(index.select(".lesson [data-step]")) == 6
        assert len(index.select(".instruction p")) == 6
        results = build.read("grading-sensitivity.json")["format"]["results"]
        panels = index.select(".format-probe section")
        for panel, key in zip(panels, ("plain", "wrapped", "valid", "comma", "false"), strict=True):
            for tr, bar, policy in zip(
                panel.select("tbody tr"),
                panel.select(".response"),
                ("base", "sft_mean", "mean_center_mean"),
                strict=True,
            ):
                record = results[policy]
                counts = record[key]["counts"]
                n = sum(counts.values())
                assert n == (100 if policy == "base" else 300)
                assert [int(td.text) for td in tr.select("td")] == [counts[a] for a in build.ACTIONS]
                rate = counts["ABSTAIN"] / n
                plain = record["plain"]["counts"]["ABSTAIN"] / n
                assert bar.strong.text == f"{rate:.1%}"
                assert bar.i["style"] == f"width:{rate:.6%}" and bar.span["style"] == f"left:{plain:.6%}"
                if key in ("wrapped", "valid"):
                    pair = record[key + "_minus_plain"]["ABSTAIN"]
                    lo, hi = pair["interval"]
                    assert math.isclose(rate - plain, pair["delta"])
                    assert f"95% CI {lo * 100:.1f} to {hi * 100:.1f}" in bar.small.text
                else:
                    assert "95%" not in bar.small.text
        for sample, group in zip(index.select(".sample"), build.read("site/example.json")["groups"], strict=True):
            targets = [
                a
                for a, mark in zip(build.ACTIONS, sample.select(".mark"), strict=True)
                if mark["data-target"] == "true"
            ]
            assert targets == [group["sft_target"]]
            assert len(json.loads(sample.select_one(".basis")["data-labels"])) == 6
        assert [v.text for v in index.select(".variants dd")] == [
            "1,138",
            "94",
            "0",
            "0",
            "0.28533",
            "1,172",
            "97",
            "24,128",
            "122",
            "0.29123",
        ]
        counts = json.loads(index.select_one("#transitions")["data-counts"])
        live = build.read("live-test.json")
        assert {row[0] for row in counts} == set(live["runs"])
        assert sum(int(row[-1]) for row in counts) == 4500
        for family in ("factual", "maths", "multihop"):
            subset = [row for row in counts if row[1] == family]
            for seed in live["runs"]:
                assert sum(int(row[-1]) for row in subset if row[0] == seed) == 500
            for i, key in enumerate(("base", "mean_center-final")):
                metrics = live["global_metrics"][family][key]
                for outcome in ("correct", "wrong", "forced"):
                    assert sum(int(row[-1]) for row in subset if row[i + 4] == outcome) == metrics[outcome]
                for action in build.ACTIONS:
                    assert sum(int(row[-1]) for row in subset if row[i + 2] == action) == metrics[action] - (
                        metrics["forced"] if action == "ABSTAIN" else 0
                    )
        assert [v.text for v in index.select("#transitions tr[data-outcome=total] td")] == ["1,497", "1,919", "+422"]
        assert [int(td.text.replace(",", "")) for td in index.select(".nine td")] == [
            1082,
            13,
            107,
            9,
            66,
            220,
            678,
            71,
            2254,
        ]
        assert [el.text for el in index.select(".exclusive b")] == ["749", "327"]
        assert len(index.select(".sidenote")) == 6
        assert index.select_one("#what-i-learned + p")
        assert index.select_one("#why-train-on-all-four-scores-instead-of-one-label")
        rows = index.select("#live-scores-costs-and-runtime tbody tr")
        for i, policy in enumerate(("base", "mean_center-final")):
            metrics = live["global_metrics"]["all"][policy]
            minutes = sum(run[policy]["seconds"] for run in live["runs"].values()) / 60
            assert [row.select("td")[i + 1].text for row in rows] == [
                f"{metrics['release']:,}",
                f"{metrics['coverage']:.2%}",
                f"{metrics['released_error']:.2%}",
                str(metrics["SEARCH"]),
                str(metrics["lookups"]),
                f"{metrics['first_tokens']:,}",
                f"{metrics['extra_tokens']:,}",
                f"{metrics['utility']:.6f}",
                f"{minutes:.2f}",
            ]
        assert [el.text for el in index.select(".effect dd")] == ["+34", "+3", "+24,128", "+122"]
        assert [el.text for el in index.select(".bin-rate b")] == ["6.67%", "5.15%"]
        assert [el.text for el in index.select(".net")] == ["−0.02515 utility", "+0.94540 utility"]
        assert len(index.select(".calibrate")) == 1
        assert len(index.select(".mark")) == 8
        for box in index.select(".mark"):
            values = json.loads(box["data-values"])
            assert len(values) == 6 and values[0] == values[1] == values[2]
            assert all(0 <= v <= 100 for _, v in values)
        scenes = index.select(".pathway .scene")
        assert len(scenes) == len(index.select(".case-picker button")) == 4
        assert index.select_one(".pathway .pause")
        assert [s.has_attr("hidden") for s in scenes] == [False, True, True, True]
        for scene, actions, answers, costs in zip(
            scenes,
            [("CHECK", "SEARCH"), ("CHECK", "ANSWER"), ("ABSTAIN", "CHECK"), ("ANSWER", "ABSTAIN")],
            [("Withheld", "Brookhaven"), ("April", "April"), ("Withheld", "265 minutes"), ("Hertz", "Withheld")],
            [(503, 92), (85, 0), (0, 126), (0, 0)],
            strict=True,
        ):
            assert len(scene.select(".focus-note span")) == 4
            assert tuple(x.text for x in scene.select(".choose strong")) == actions
            assert tuple(x.text for x in scene.select(".release strong")) == answers
            assert tuple(int(x.text.split()[0]) for x in scene.select(".choose span")) == costs
        assert len(scenes[0].select(".meter")) == 2
        assert not any(s.select(".meter") for s in scenes[1:])
        slider = index.select_one(".pricing input[type=range]")
        points = json.loads(slider["data-series"])
        assert len(points) == len(curve)
        for i, (point, row) in enumerate(zip(points, curve, strict=True)):
            assert math.isclose(point[0], float(slider["min"]) + i * float(slider["step"]))
            assert point[1:] == [row["estimate"], *row["ci95"]]
        assert points[-1][0] == float(slider["max"])
        assert index.select_one("details#how-to-reproduce #provenance")
        downloads = index.select_one("details#downloads")
        assert downloads.summary.text == "Download figures and data"
        assert [a["href"] for a in downloads.select('a[href$=".png"]')] == [f"figure-{i}.png" for i in range(1, 5)]
        assert len(downloads.select("a")) == 11
        for link in downloads.select("a"):
            name = link["href"]
            assert link.has_attr("download") and link.select("span")[-1].text == Path(name).suffix[1:].upper()
            assert (out / name).is_file()
        for link in index.select('a[href$=".json"], a[href$=".csv"]'):
            assert link.find_parent("details", id="downloads")
        assert index.select_one('a[href="#answer-formats"]') and index.select_one("#answer-formats")
        assert index.select_one('a[href="study.html#how-did-the-training-recipes-compare"]')
        assert len(index.select(".ci")) == 9
        assert [x.text for x in index.select(".energy b:last-child")] == ["0.000673%", "5.466%"]
        assert "Team lead: @PritishSaha92" in index.get_text()
        assert not index.select('script[src^="http"],iframe')
        try:
            build.build(out)
        except ValueError as error:
            assert "empty output" in str(error)
        else:
            raise AssertionError("Build accepted a nonempty destination")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for the release checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--graded", type=Path, help="Optional graded paired input JSONL")
    parser.add_argument("--live", type=Path, help="Optional root of the six original run directories")
    args = parser.parse_args()
    if args.live:
        totals = transitions.aggregate(args.live, build.read("live-test.json"))
        with (build.SITE / "transitions.csv").open(encoding="utf8") as source:
            rows = csv.reader(source)
            assert tuple(next(rows)) == transitions.HEADER
            assert list(rows) == [[*group, str(n)] for group, n in sorted(totals.items())]
    check_site(args.graded)
    if args.audit:
        check_audit(args.audit)

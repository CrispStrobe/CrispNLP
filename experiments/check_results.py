"""Reconcile saved paired totals independently of training and model downloads."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "validation/sentence"


def load(name):
    return json.loads((ROOT / (name + ".json")).read_text())


def check_standalone():
    sources = load("standalone/sources")
    assert sum(r.get("scored", 0) for r in sources.values()) == 1981586
    assert sum(r["rows"] for r in sources.values() if r.get("role") == "fresh") == 7
    spans = load("standalone/spans/sources")
    assert sources.keys() == spans.keys()
    for name, old in sources.items():
        new = spans[name]
        if old.get("role") != "related":
            assert old == new
    assert sum(r.get("scored", 0) for r in spans.values()) == 2266466
    assert sum(r.get("recovered", 0) for r in spans.values()) == 284880
    reports_to_check = [("context", "pilot", 21), ("patterns-context", "pilot", 24),
                        ("spans/patterns-context", "pilot", 24),
                        ("spans/patterns-network-context", "pilot", 27)]
    if (ROOT / "standalone/neural-context.json").exists():
        reports_to_check.append(("neural-context", "retrained", 21))
    for report, system, width in reports_to_check:
        model = load("standalone/" + report)
        assert model["fit_reports"] == 86
        assert list(map(len, model["weights"])) == [width, width]
        if width >= 24:
            assert model["pattern_bytes"] == 15728666
            assert model["lexicon_bytes"] == (40190470 if report.startswith("spans/") else 34390973)
        if width == 27:
            assert 16777216 < model["network_bytes"] < 16800000
        if system == "retrained":
            training = load("standalone/neural")
            hits = [epoch["exact"] for epoch in training["history"]]
            assert hits.index(max(hits)) + 1 == training["selected"]
        for subset, reports in (("initial", 66), ("reserve", 259), ("fresh", 7)):
            panel = model[subset]
            assert sum(v["reports"] for v in panel["works"].values()) == reports
            for key in ("paired", system, "standalone"):
                assert sum((Counter(v[key]) for v in panel["works"].values()), Counter()) == panel["total"][key]
            for name, book in panel["works"].items():
                a, b, pairs = book[system], book["standalone"], book["paired"]
                assert a["words"] == b["words"]
                assert b["exact"] - a["exact"] == pairs["corrected"] - pairs["lost"]
                assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= a["words"]
                if width == 27:
                    bins = book["frequency"]
                    assert set(bins) <= {"unseen", "rare", "frequent"}
                    totals = sum(map(Counter, bins.values()), Counter())
                    assert totals["words"] == b["words"]
                    assert totals["pilot"] == a["exact"] and totals["standalone"] == b["exact"]
                    assert totals["ending_only"] + b["exact"] == b["internal"]
                    for group in bins.values():
                        assert group["words"] == sum(group[k] for k in
                            ("standalone", "ending_only", "internal_only", "both_wrong"))
                if subset != "fresh":
                    record = load("reserve" if subset == "reserve" else "confidence")
                    reference = record["works"][name]["pilot"]
                    assert a["words"] == reference["words"]
                    if system == "pilot":
                        assert a == reference


def check_word_context():
    previous = load("standalone/spans/patterns-network-context")
    audit = load("standalone/spans/ambiguity")
    training = load("standalone/spans/word-training")
    cnn = load("standalone/spans/words-context")
    style = load("standalone/spans/explicit-la")
    rank = load("standalone/spans/rank")
    rank_style = load("standalone/spans/rank-style")
    assert len(rank["weights"]) == 43 and rank["fit_candidates"] > 0
    assert rank["table_bytes"] > rank["entries"] > 0
    history = training["history"]
    hits = [epoch["slot_matches"] for epoch in history]
    assert hits.index(max(hits)) + 1 == training["selected"]
    assert training["sha256"] == cnn["word_sha256"]
    assert cnn["probe"]["words"] > 0 and cnn["probe"]["slots"] == 9 * cnn["probe"]["words"]
    assert cnn["probe"]["max_abs"] < .001 and cnn["probe"]["changes"] == 0
    assert cnn["fit_reports"] == previous["fit_reports"] == 86
    assert list(map(len, cnn["weights"])) == [30, 30]
    for subset in ("initial", "reserve", "fresh"):
        books = previous[subset]["works"]
        assert books.keys() == audit[subset].keys()
        for name, book in books.items():
            error = audit[subset][name]
            assert error["correct"] == book["standalone"]["exact"]
            assert error["words"] == book["standalone"]["words"]
            assert error["words"] == sum(error[k] for k in
                ("correct", "unseen_form", "unseen_reading", "known_reading"))
            assert error["unambiguous_gold"] <= error["modal_gold"] <= error["known_reading"]
        assert rank[subset]["matched"] == cnn[subset]["total"]["standalone"]["words"]
        for base, report in ((previous, cnn), (cnn, style), (cnn, rank), (rank, rank_style)):
            books = base[subset]["works"]
            panel = report[subset]
            assert books.keys() == panel["works"].keys()
            for key in ("paired", "previous", "standalone"):
                assert sum((Counter(v[key]) for v in panel["works"].values()), Counter()) == panel["total"][key]
            for name, book in panel["works"].items():
                assert book["reports"] == books[name]["reports"]
                prior, current, pairs = book["previous"], book["standalone"], book["paired"]
                assert prior == books[name]["standalone"]
                assert prior["words"] == current["words"]
                assert current["exact"] - prior["exact"] == pairs["corrected"] - pairs["lost"]
                assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= prior["words"]
                if report is cnn:
                    totals = sum(map(Counter, book["frequency"].values()), Counter())
                    assert totals["previous"] == prior["exact"] and totals["standalone"] == current["exact"]
                    assert totals["words"] == current["words"]


def check_recurrent():
    def report(name):
        return load("standalone/recurrent/" + name)

    scratch, adapted = report("neural"), report("adapted")
    assert scratch["width"] == 256 and adapted["width"] == 192
    assert adapted["marked_words"] == 400941
    precision = report("precision")
    for key, training, start in (("standalone", scratch, 1), ("adapted", adapted, 0)):
        history = training["history"]
        hits = [e["exact"] for e in history]
        assert hits.index(max(hits)) + start == training["selected"]
        export, quant = precision[key]["export"], precision[key]["quantization"]
        for stage in (export, quant):
            assert stage["words"] == 7282 and stage["letters"] == 27873
            assert 0 <= stage["mean_abs"] <= stage["max_abs"]
            assert stage["after"] - stage["before"] == stage["gained"] - stage["lost"]
            assert stage["gained"] + stage["lost"] <= stage["changed"] <= stage["letters"]
        assert export["after"] == quant["before"]
        assert export["before"] == max(hits)
        assert export["changed"] == 0 and export["max_abs"] < .0001

    compact = report("compact")
    selected = report("words-context")
    replaced = report("replacement")
    prior = load("standalone/spans/words-context")
    original = load("standalone/spans/patterns-network-context")
    candidates = ("pilot", "scratch", "adapted")
    winner = max(candidates, key=lambda k: selected["development"][k]["exact"])
    assert winner == selected["selected"]
    assert selected["sha256"] == {"scratch": scratch["sha256"], "adapted": adapted["sha256"],
                                   "pilot": adapted["pilot_sha256"]}[winner]
    assert selected["fit_reports"] == prior["fit_reports"] == 86
    assert list(map(len, selected["weights"])) == [30, 30]
    assert selected["word_sha256"] == prior["word_sha256"]
    for subset in ("initial", "reserve", "fresh"):
        books = original[subset]["works"]
        for result, label in ((compact["scratch"], "previous"), (compact["adapted"], "previous"),
                              (replaced, "previous"), (selected, "pilot")):
            panel = result[subset]
            assert panel["works"].keys() == books.keys()
            for field in (label, "standalone", "paired"):
                assert sum((Counter(w[field]) for w in panel["works"].values()), Counter()) == panel["total"][field]
            for name, book in panel["works"].items():
                a, b, pairs = book[label], book["standalone"], book["paired"]
                assert a["words"] == b["words"] and book["reports"] == books[name]["reports"]
                assert b["exact"] - a["exact"] == pairs["corrected"] - pairs["lost"]
                assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= a["words"]
                if result is replaced:
                    assert a == prior[subset]["works"][name]["standalone"]
                    assert b == selected[subset]["works"][name]["standalone"]
                elif result is selected and winner != "pilot":
                    assert a == compact[winner][subset]["works"][name]["standalone"]
                else:
                    assert a == books[name]["pilot"]


    revision = report("revision")
    binary = report("compact-check")
    assert binary["compact"] == revision["compact"]
    assert binary["files"]["pilot.gguf"]["sha256"] == adapted["pilot_sha256"]
    assert binary["files"]["reviser.gguf"]["sha256"] == scratch["sha256"]
    for panel, works in binary["placement"].items():
        for work, counts in works.items():
            previous = revision["compact"][panel]["works"][work]["standalone"]
            assert counts["words"] == previous["words"] and counts["exact"] == previous["exact"]
            assert counts["words"] == sum(counts[k] for k in ("exact", "placement_only", "choice_only", "both"))
            style = binary["style"][panel]["works"][work]
            assert style["previous"] == previous
            delta = style["paired"]["corrected"] - style["paired"]["lost"]
            assert style["standalone"]["exact"] - previous["exact"] == delta
    ranked = load("standalone/spans/rank")
    patterns = report("neural-patterns-context")
    for subset in ("initial", "reserve", "fresh"):
        for key, base, label in (("compact", original, "pilot"), ("words", prior, "standalone"),
                                 ("ranked", ranked, "standalone")):
            panel = revision[key][subset]
            assert panel["works"].keys() == base[subset]["works"].keys()
            for field in ("previous", "standalone", "paired"):
                assert sum((Counter(w[field]) for w in panel["works"].values()), Counter()) == panel["total"][field]
            for name, book in panel["works"].items():
                a, b, pairs = book["previous"], book["standalone"], book["paired"]
                assert a == base[subset]["works"][name][label]
                assert a["words"] == b["words"]
                assert b["exact"] - a["exact"] == pairs["corrected"] - pairs["lost"]
                assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= a["words"]
        for name, work in patterns[subset]["works"].items():
            assert work["retrained"] == compact["scratch"][subset]["works"][name]["standalone"]


def check_vowel_choices():
    base = load("standalone/recurrent/compact-check")
    scores = load("standalone/choices/choices")
    spelling = load("standalone/choices/vowel-spelling")
    raw = load("standalone/recurrent/compact")["scratch"]
    for panel in ("initial", "fresh", "reserve"):
        books = base["compact"][panel]["works"]
        trial = spelling[panel]
        assert trial["works"].keys() == books.keys() == scores[panel].keys()
        for field in ("previous", "standalone", "paired"):
            assert sum((Counter(w[field]) for w in trial["works"].values()), Counter()) == trial["total"][field]
        for name, work in trial["works"].items():
            before, after, pairs = work["previous"], work["standalone"], work["paired"]
            assert before == books[name]["standalone"]
            assert scores[panel][name]["pilot"] == books[name]["previous"]["exact"]
            assert scores[panel][name]["compact"] == before["exact"]
            assert scores[panel][name]["fresh"] == raw[panel]["works"][name]["standalone"]["exact"]
            assert scores[panel][name]["words"] == before["words"] == after["words"]
            assert work["reports"] == books[name]["reports"]
            assert after["exact"] - before["exact"] == pairs["corrected"] - pairs["lost"]
            assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= before["words"]
            assert all(0 <= n <= before["words"] for n in work["ablation"].values())
    volumes = load("standalone/choices/uyun")
    assert len(volumes) == 2
    assert sum(v["pilot"]["words"] for v in volumes.values()) == 146206
    assert sum(v["pilot"]["exact"] for v in volumes.values()) == 82382
    for v in volumes.values():
        a, b, pairs = v["pilot"], v["compact"], v["paired"]
        assert b["words"] == a["words"] == v["fresh"]["words"] == v["spelling"]["words"]
        assert b["exact"] + sum(v["errors"].values()) == a["words"]
        assert b["exact"] - a["exact"] == pairs["corrected"] - pairs["lost"]
        assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= b["words"]

    learner = load("standalone/choices/placement")
    assert learner["files"] == {k: v["sha256"] for k, v in base["files"].items()}
    assert learner["threshold"] == float(max(learner["cross_validation"], key=learner["cross_validation"].get))
    assert set(learner["panels"]) == set(learner["replay"]) == {"initial", "fresh", "reserve", "uyun"}
    for panel, works in learner["panels"].items():
        replay = learner["replay"][panel]
        assert replay["letters"] > 0 and 0 <= replay["max_abs"] <= 1e-10
        reference = volumes if panel == "uyun" else spelling[panel]["works"]
        assert works.keys() == reference.keys()
        for book, data in works.items():
            counts = data["counts"]
            old = reference[book]
            assert counts["reports"] == old["reports"]
            before = old["compact" if panel == "uyun" else "previous"]
            after = old["spelling" if panel == "uyun" else "standalone"]
            assert counts["compact"] == before["exact"] and counts["spelling"] == after["exact"]
            assert counts["words"] == before["words"] == after["words"]
            assert counts["placement"] - counts["spelling"] == counts["fixed"] - counts["lost"]
            assert counts["fixed"] + counts["lost"] <= counts["changed"] <= counts["words"]
            assert counts["spelling"] <= counts["before_mask"] <= counts["words"]
            assert counts["placement"] <= counts["after_mask"] <= counts["words"]
            for field in ("extra", "missing"):
                assert sum(data[field].values()) == sum(data[field+"_letters"].values())

    weighted = load("standalone/choices/choice")
    assert weighted["source"] == learner["files"]["reviser.gguf"]
    assert weighted["counts"] == {"all": 2266466, "adapt": 400941}
    history = weighted["history"]
    assert len(history) == 8 and all(h["words"] == 7282 for h in history)
    assert weighted["selected"] == max(range(len(history)), key=lambda i: history[i]["exact"])
    native = load("standalone/choices/choice-native")
    assert set(native) == {"dev", "initial", "fresh", "reserve"}
    for panel, result in native.items():
        total = result["total"]
        for field in ("previous", "standalone", "paired"):
            assert sum((Counter(w[field]) for w in result["works"].values()), Counter()) == total[field]
        if panel == "dev":
            assert total["previous"]["exact"] == learner["dev_spelling"]
        else:
            assert total["previous"] == spelling[panel]["total"]["standalone"]
        for work in result["works"].values():
            before, after, pairs = work["previous"], work["standalone"], work["paired"]
            assert before["words"] == after["words"]
            assert after["exact"] - before["exact"] == pairs["corrected"] - pairs["lost"]
            assert pairs["corrected"] + pairs["lost"] <= pairs["changed"] <= before["words"]


def check_edition():
    baseline = load("standalone/choices/placement")
    study = load("standalone/choices/edition")
    assert study["placement"] == baseline["sha256"]
    panels = baseline["panels"]
    assert study["works"].keys() == panels["reserve"].keys()
    profiles = study["editions"]
    assert set(profiles) == {k.split("/")[0] for k in study["works"]}
    for author, profile in profiles.items():
        fit = profile["fit"]
        books = [v["counts"] for k, v in panels["initial"].items() if k.startswith(author+"/")]
        assert fit["reports"] + fit["excluded"] == sum(b["reports"] for b in books)
        assert 0 < fit["words"] <= sum(b["words"] for b in books)
        assert 0 <= fit["compact"] <= fit["words"] and 0 <= fit["placement"] <= fit["words"]
        assert profile["placed"] == (fit["placement"] > fit["compact"])
        assert set(profile["edits"]) <= {"L", "W", "I"}
    for book, counts in study["works"].items():
        old = panels["reserve"][book]["counts"]
        placed = profiles[book.split("/")[0]]["placed"]
        assert all(counts[k] == old[k] for k in ("words", "placement", "reports"))
        assert counts["compact"] == old["spelling"]
        assert counts["routed"] == counts["placement" if placed else "compact"]
        assert counts["adapted"] - counts["compact"] == counts["fixed"] - counts["lost"]
        assert counts["fixed"] + counts["lost"] <= counts["changed"] <= counts["words"]
        assert 0 <= counts["unseen_before"] <= counts["unseen"] <= counts["words"]
        assert 0 <= counts["unseen_after"] <= counts["unseen"]

    scale = load("standalone/choices/edition-scale")
    assert scale.keys() == profiles.keys()
    for author, runs in scale.items():
        profile = profiles[author]
        assert runs["full"]["sha256"] == profile["sha256"]
        assert runs["full"]["labels"] == profile["fit"]["words"]
        total = sum((Counter(w) for k, w in study["works"].items() if k.startswith(author+"/")), Counter())
        assert all(runs["full"][k] == total[k] for k in ("adapted", "routed", "fixed", "lost"))
        assert set(runs) >= {"1", "3", "5", "full"}
        for n, result in runs.items():
            if n.isdigit():
                assert result["lines"] == int(n)
            assert 0 < result["labels"] and result["words"] == total["words"]
            assert result["routed"] == total["placement" if result["placed"] else "compact"]
            assert result["adapted"] - total["compact"] == result["fixed"] - result["lost"]
            assert 0 <= result["lost"] <= total["compact"]
            assert 0 <= result["fixed"] <= total["words"] - total["compact"]
        if "spans" in runs:
            assert runs["spans"]["labels"] > runs["full"]["labels"]


def check_compact_speed():
    speed = load("standalone/choices/compact-speed")
    assert speed["reports"] == 8 and speed["letters"] > speed["words"] > 0
    for model in ("compact", "ranked"):
        result = speed[model]
        assert len(result["runs"]) == 3
        assert result["max_peak_kib"] == max(t["peak_kib"] for t in result["runs"]) > 0
        assert result["median_seconds"] == sorted(t["seconds"] for t in result["runs"])[1] > 0
        assert result["bytes"] > 0


def check_rescore():
    base = load("standalone/choices/placement")
    trial = load("standalone/choices/rescore")
    assert all(trial["files"][k] == v for k, v in base["files"].items())
    assert trial["entries"] > 0
    choice = trial["selection"]
    assert choice["folds"] == 5 and choice["exact"]["base/base"] == base["dev_spelling"]
    assert choice["selected"] == max(choice["exact"], key=choice["exact"].get)
    assert set(trial["live"]) == {"initial", "reserve", "fresh"}
    for panel, count in trial["live"].items():
        assert count == base["replay"][panel]["letters"]
    assert trial["panels"].keys() == base["panels"].keys()
    for panel, books in trial["panels"].items():
        prior = base["panels"][panel]
        assert books.keys() == prior.keys()
        for book, data in books.items():
            previous = prior[book]["counts"]
            assert data["baseline"] == previous["spelling"]
            assert data["words"] == previous["words"] and data["reports"] == previous["reports"]
            assert data["rescored"] - data["baseline"] == data["fixed"] - data["lost"]
            assert data["fixed"] + data["lost"] <= data["changed"] <= data["words"]
            assert data["rescored"] <= previous["before_mask"]
            for key, prefix in (("baseline", "prior_"), ("rescored", "")):
                assert data[key] <= min(data[prefix+"inside"], data[prefix+"ending"])
                assert data[key] >= data[prefix+"inside"] + data[prefix+"ending"] - data["words"]


    grid = choice["exact"]
    assert choice["endings"] == max((k for k in grid if k.startswith("base/")), key=grid.get)
    assert trial["endings"].keys() == trial["ablation"].keys() == trial["panels"].keys()
    for panel, books in trial["endings"].items():
        assert books.keys() == trial["panels"][panel].keys()
        cells = trial["ablation"][panel]
        assert cells.keys() == grid.keys()
        for book, data in books.items():
            previous = trial["panels"][panel][book]
            for k in ("baseline", "reports", "words", "prior_ending", "prior_inside"):
                assert previous[k] == data[k]
            assert data["prior_inside"] == data["inside"]
            assert data["rescored"] - data["baseline"] == data["fixed"] - data["lost"]
            assert data["fixed"] + data["lost"] <= data["changed"] <= data["words"]
        assert cells["base/base"] == sum(b["baseline"] for b in books.values())
        assert cells[choice["selected"]] == sum(b["rescored"] for b in trial["panels"][panel].values())
        assert cells[choice["endings"]] == sum(b["rescored"] for b in books.values())


def check_stability():
    from math import comb
    trial = load("standalone/choices/stability")
    first = load("standalone/choices/edition")
    assert trial.keys() == first["editions"].keys()
    for author, data in trial.items():
        fit = data["fit"]
        assert fit + data["unscored"] == first["editions"][author]["fit"]["reports"]
        relevant = [w for k, w in first["works"].items() if k.startswith(author+"/")]
        assert data["words"] == sum(w["words"] for w in relevant)
        assert data["baseline"] == sum(w["compact"] for w in relevant)
        subsets = data["subsets"]
        assert set(subsets) == {"1", "3", "5", str(fit)}
        assert subsets["1"]["stable"]["placed"] == 0
        assert subsets[str(fit)]["ordinary"]["exact_sum"] == sum(w["adapted"] for w in relevant)
        for k, result in subsets.items():
            n = result["samples"]
            assert n == comb(fit, int(k))
            assert result["ordinary"]["placed"] >= result["stable"]["placed"]
            for name in ("ordinary", "stable"):
                record = result[name]
                assert 0 <= record["placed"] <= n and 0 <= record["worse"] <= n
                assert 0 <= record["minimum"]*n <= record["exact_sum"] <= record["maximum"]*n <= data["words"]*n


def check_attention(name):
    train = load("standalone/attention/"+name)
    test = load("standalone/attention/"+name+"-native")
    baseline = load("standalone/choices/vowel-spelling")
    compact = load("standalone/recurrent/compact-check")
    assert train["source"] == compact["files"]["reviser.gguf"]["sha256"]
    assert train["pilot"] == compact["files"]["pilot.gguf"]["sha256"]
    history = train["history"]
    joint = name in ("joint", "placement")
    single = joint or name in ("single", "padded")
    assert train.get("objective", "spelling") == ("single" if single else "spelling")
    if single:
        mode = "matched" if name == "single" or joint else "padded"
        assert train["counts"] == {mode: 400941}
        assert [(r["phase"], r["epoch"]) for r in history] == [
            ("initial", 0), *((mode, i) for i in range(1, 6))]
        assert train["selected"] == max(range(1, len(history)), key=lambda i: history[i]["single"])
        baseline = load("standalone/recurrent/compact")["scratch"]
    else:
        assert train["counts"] == {"all": 2266466, "adapt": 400941}
        assert [(r["phase"], r["epoch"]) for r in history] == [
            ("initial", 0), *(("all", i) for i in range(1, 5)), *(("adapt", i) for i in range(1, 6))]
        assert train["selected"] == max(range(len(history)), key=lambda i: history[i]["spelling"])
    assert all(r["words"] == 7282 for r in history)
    if joint:
        assert train["parameters"] == train["trainable"] == 3239951
        assert train["joint"] == ("placement" if name == "placement" else "reference")
        if name == "placement":
            assert train["placement"]["added"] > 0 and train["placement"]["removed"] > 0
        else:
            assert "placement" not in train
    else:
        assert train["parameters"]-train["trainable"] == load("standalone/recurrent/neural")["parameters"]
    check_precision(train, test)
    check_attention_panels(test, baseline, single)


def check_precision(train, test):
    history = train["history"]
    precision = test["precision"]
    assert test["probe"] < 1e-4
    objective = train.get("objective", "spelling")
    assert abs(precision["unpadded"][objective]-history[train["selected"]][objective]) <= 2
    check_export(precision)


def check_export(precision):
    assert precision["export"]["max_abs"] < .005
    for name in ("export", "quantization"):
        p = precision[name]
        assert p["words"] == 7282 and p["after"]-p["before"] == p["gained"]-p["lost"]
        assert 0 <= p["changed"] <= p["letters"] and 0 <= p["mean_abs"] <= p["max_abs"]
    assert precision["export"]["after"] == precision["quantization"]["before"]


def check_mixed():
    root = "standalone/attention/"
    prior = load(root+"placement")
    styled = load(root+"single-spelling")
    comparison = load(root+"comparison")
    assert set(comparison) == {"internal", "mixed", "mixed-pilot"}
    for name, test in comparison.items():
        train = load(root+name)
        assert train["joint"] == name and train["reference_fraction_internal"] == (0 if name == "internal" else .25)
        for key in ("source", "pilot", "windows", "objective", "layers", "heads", "parameters", "trainable", "counts"):
            assert train[key] == prior[key]
        assert (train["endings_restored"] == 0) == (name == "mixed-pilot")
        assert sum(train["placement"].values()) + train["endings_restored"] == sum(prior["placement"].values())
        targets = prior if name == "mixed-pilot" else load(root+"internal")
        assert train["placement"] == targets["placement"]
        assert test["baseline"] == prior["q8_0"]["sha256"]
        assert test["candidate"] == train["q8_0"]["sha256"] != test["baseline"]
        history = train["history"]
        assert [(r["phase"], r["epoch"], r["words"]) for r in history] == [
            (r["phase"], r["epoch"], r["words"]) for r in prior["history"]]
        assert train["selected"] == max(range(1, len(history)), key=lambda i: history[i]["single"])
        check_precision(train, test)
        assert test["panels"].keys() == styled.keys()
        for panel, results in test["panels"].items():
            check_report_errors(results)
            baseline = styled[panel]["placement"]["works"]
            assert baseline.keys() == results["works"].keys()
            for book, data in results["works"].items():
                assert data["previous"] == baseline[book]["standalone"]
                assert data["reports"] == baseline[book]["reports"]


def check_report_errors(results):
    check_attention_totals(results)
    stats = results["reports"]
    assert sum(stats[k] for k in ("better", "worse", "tied")) == sum(w["reports"] for w in results["works"].values())
    low, high = stats["delta_pp_95"]
    assert -100 <= low <= high <= 100
    for data in results["works"].values():
        for key in ("previous", "standalone"):
            counts = data["errors"][key]
            wrong = data[key]["words"]-data[key]["exact"]
            assert counts["internal_only"]+counts["ending_only"]+counts["both"] == wrong
            assert counts["placement_only"]+counts["choice_only"]+counts["both_types"] == wrong
            assert data[key]["internal"]-data[key]["exact"] == counts["ending_only"]


def check_conditional():
    root = "standalone/attention/"
    original = load(root+"mixed-pilot")
    alif = load(root+"mixed-alif")["panels"]
    for seed, base, candidate, native in (
            (291231, "mixed-pilot", "conditional", "conditional-native"),
            (291235, "mixed-repeat", "conditional-repeat", "repeat-native")):
        prior, train, test = [load(root+name) for name in (base, candidate, native)]
        assert prior["joint"] == "mixed-pilot" and train["joint"] == "conditional"
        assert train["seed"] == seed == prior.get("seed", 291231)
        assert train["conditional"]["weight"] == .5 and train["conditional"]["marks"] == 1244870
        for model in (prior, train):
            for key in ("source", "pilot", "windows", "objective", "layers", "heads", "parameters", "trainable",
                        "counts", "placement", "reference_fraction_internal", "endings_restored"):
                assert model[key] == original[key]
            history = model["history"]
            assert [r["epoch"] for r in history] == list(range(6))
            assert model["selected"] == max(range(1, len(history)), key=lambda i: history[i]["single"])
        assert test["baseline"] == prior["q8_0"]["sha256"]
        assert test["candidate"] == train["q8_0"]["sha256"] != test["baseline"]
        check_precision(train, test)
        if base == "mixed-repeat":
            check_precision(prior, dict(precision=test["baseline_precision"], probe=test["probe"]))
        assert test["panels"].keys() == test["fixed"].keys() == test["ranks"].keys() == alif.keys()
        for panel, direct in test["panels"].items():
            fixed = test["fixed"][panel]
            for results in direct, fixed:
                check_report_errors(results)
                assert results["works"].keys() == alif[panel].keys()
            same = 0
            for book, data in direct["works"].items():
                result = fixed["works"][book]
                assert data["previous"] == result["previous"]
                assert data["reports"] == result["reports"]
                assert data["errors"]["previous"] == result["errors"]["previous"]
                c = Counter(alif[panel][book])
                assert data["previous"]["words"] == c["words"]
                if base == "mixed-pilot":
                    assert data["previous"]["exact"] == c["exact"]+c["guarded_corrected"]-c["guarded_lost"]
                before, after = [result[k]["exact"]+result["errors"][k]["choice_only"]
                                 for k in ("previous", "standalone")]
                assert before == after
                same += before
            ranks = test["ranks"][panel]
            assert ranks["top1"] == fixed["total"]["standalone"]["exact"]
            assert ranks["top1"] <= ranks["one_swap"] <= ranks["top2"] <= ranks["top3"] <= same
            assert same == ranks["same_mask"] <= ranks["words"] == direct["total"]["previous"]["words"]


def check_average():
    root = "standalone/attention/"
    merged = load(root+"average")
    cpu = load(root+"cpu-alif")
    baseline = load(root+"conditional-native")["panels"]
    results = load(root+"averaged")
    assert merged["parents"] == {"mixed-pilot": load(root+"mixed-pilot")["q8_0"]["sha256"],
                                 "placement": cpu["sha256"],
                                 "conditional": load(root+"conditional")["q8_0"]["sha256"]}
    assert merged["q8_0"]["sha256"] not in merged["parents"].values()
    assert merged["q8_0"]["bytes"] == load(root+"conditional")["q8_0"]["bytes"]
    check_export(merged["precision"])
    assert results["cpu"].keys() == results["average"].keys() == baseline.keys()
    for panel, source in baseline.items():
        first, second = results["cpu"][panel], results["average"][panel]
        for pair in first, second:
            check_report_errors(pair)
            assert pair["works"].keys() == source["works"].keys()
        for book, data in source["works"].items():
            before = first["works"][book]
            after = second["works"][book]
            assert data["reports"] == before["reports"] == after["reports"]
            assert data["previous"] == before["previous"]
            assert before["standalone"] == after["previous"]
            c = Counter(cpu["panels"][panel][book])
            assert before["standalone"]["exact"] == c["exact"]+c["guarded_corrected"]-c["guarded_lost"]


def check_context_rank(variant="context"):
    root = "standalone/attention/"
    spans = load("standalone/spans/sources")
    folds = load(root+"context-folds")
    train = load(root+variant)
    test = load(root+variant+"-native")
    audit = load(root+variant+"-audit")
    if variant == "context-guided":
        assert train["guidance"]["pilot"] == load(root+"conditional-repeat")["pilot"]
        for key in ("added", "removed"):
            assert 0 < train["guidance"][key] <= load(root+"conditional-repeat")["placement"][key]
    else:
        assert "guidance" not in train
    baseline = load(root+"repeat-native")
    assert folds["sources"] == hashlib.sha256((ROOT/"standalone/spans/sources.json").read_bytes()).hexdigest()
    assert set(folds["folds"]) == {"al-kulayni", "al-tusi"}
    for name, fold in folds["folds"].items():
        assert set(folds["folds"])-{name} == {fold["trained_on"]}
        inputs = [v for k, v in spans.items() if k.startswith(name+"/") and v.get("role") == "related"]
        assert fold["reports"] == sum(x["rows"] for x in inputs)
        assert fold["scored"] == sum(x["scored"] for x in inputs)
        assert fold["letters"] >= fold["scored"]
        assert 0 < fold["train"]["words"] <= folds["folds"][fold["trained_on"]]["scored"]
    assert sum(v["scored"] for v in folds["folds"].values()) == 317726
    assert folds["shared"]["words"] >= 350000
    assert folds["seed"] == 291240 and train["seed"] == 291241
    assert test["model"] == train["model"] == baseline["candidate"]
    assert test["files"] == train["files"]
    assert set(train["files"]) == {"selected", "joint"}
    assert train["parameters"] == (7*55+1)*96+97*15
    assert len(train["history"]) == 6 and all(0 < x < 10 for x in train["history"])
    strengths = (0., .25, .5, 1.)
    trials = train["trials"]
    assert [(t["choice"], t["placement"]) for t in trials] == [(a, b) for a in strengths for b in strengths]
    assert train["best"] == max(trials, key=lambda x: x["exact"])
    assert trials[0]["exact"] == baseline["panels"]["dev"]["total"]["standalone"]["exact"]
    assert test["panels"].keys() == baseline["panels"].keys()
    assert set(audit) == set(test["panels"]) | set(folds["folds"])
    for part, info in audit.items():
        total = folds["folds"][part] if part in folds["folds"] else test["panels"][part]
        assert info["letters"] <= total["letters"]
        assert info["changed"] == sum(info["by_label"].values()) == sum(info["by_letter"].values())
        assert info["added"] == sum(v for k, v in info["by_label"].items() if k.startswith("0-"))
        assert info["added"] <= info["predicted_bare"] <= info["letters"]
        assert info["corrected"]+info["lost"] <= info["changed"] <= info["letters"]
    for panel, results in test["panels"].items():
        assert 0 <= results["mean_abs"] <= results["max_abs"] < .0001
        assert results["letters"] >= baseline["panels"][panel]["total"]["standalone"]["marked_letters"]
        for name, trial in (("selected", train["best"]), ("choice", trials[8]),
                            ("placement", trials[2]), ("joint", trials[10])):
            comparison = results[name]
            check_report_errors(comparison)
            if panel == "dev":
                assert comparison["total"]["standalone"]["exact"] == trial["exact"]
            previous = baseline["panels"][panel]["works"]
            assert comparison["works"].keys() == previous.keys()
            for book, data in comparison["works"].items():
                assert data["previous"] == previous[book]["standalone"]
                assert data["reports"] == previous[book]["reports"]


def check_ichkil_adaptation():
    root = "standalone/adaptation/"
    replay = load(root+"spelling")
    assert replay["baseline"] == "58512cdcb82777174786fee001cf03a6c81e527369ae2a4328e32a01070f19fd"
    assert set(replay["panels"]) == {"initial", "reserve", "dev", "fresh"}
    for panel, entry in replay["panels"].items():
        comparison = entry["spelling"]
        check_report_errors(comparison)
        if panel in ("initial", "reserve"):
            earlier = load("paired" if panel == "initial" else "reserve")["works"]
            assert comparison["works"].keys() == earlier.keys()
            for book, data in comparison["works"].items():
                assert data["previous"]["words"] == earlier[book]["ichkil"]["words"]
                assert abs(data["previous"]["exact"]-earlier[book]["ichkil"]["exact"]) <= 1
    for name in ("head", "full"):
        train, native = load(root+name), load(root+name+"-native")
        assert train["source"] == "c19e049de757595c867d9ea84f18218c0c20f07452b6fd62f0ca0b93e1c5ec86"
        assert train["sources"] == hashlib.sha256((ROOT/"standalone/spans/sources.json").read_bytes()).hexdigest()
        assert train["words"] == 400941 and train["segments"] == 22343
        assert train["head"] == (name == "head")
        assert (train["trainable"] == 2576) == train["head"]
        assert len(train["history"]) == (7 if train["head"] else 5)
        assert train["selected"] == max(range(1, len(train["history"])), key=train["history"].__getitem__)
        for key in ("probe", "export"):
            probe = train[key]
            assert probe["letters"] == 265 and 0 <= probe["mean_abs"] <= probe["max_abs"] < .005
            assert 0 <= probe["packed_max_abs"] < .005
        assert native["baseline"] == replay["baseline"]
        assert train["q8_0"]["sha256"] == native["candidate"] != native["baseline"]
        assert native["panels"].keys() == replay["panels"].keys()
        for panel, results in native["panels"].items():
            baseline = replay["panels"][panel]["spelling"]["works"]
            assert results.keys() == {"raw", "matched", "overall"}
            for variant, comparison in results.items():
                check_report_errors(comparison)
                assert comparison["works"].keys() == baseline.keys()
                for book, data in comparison["works"].items():
                    assert data["reports"] == baseline[book]["reports"]
                    assert data["previous"] == baseline[book]["standalone" if variant == "matched" else "previous"]
                    if variant == "overall":
                        assert data["standalone"] == results["matched"]["works"][book]["standalone"]

    transfer = load(root+"transfer")
    assert transfer["baseline"] == replay["baseline"]
    assert transfer["candidate"] == load(root+"full")["q8_0"]["sha256"]
    assert transfer["seed"] == 291249
    volumes = load("standalone/choices/uyun")
    assert transfer["population"] == {k: v["reports"] for k, v in volumes.items()}
    comparisons = transfer["comparisons"]
    assert comparisons.keys() == {"raw", "matched", "overall"}
    for report in comparisons.values():
        check_report_errors(report)
        assert report["works"].keys() == volumes.keys()
        for book, data in report["works"].items():
            assert data["reports"] == (volumes[book]["reports"]+7)//8
            assert data["previous"]["words"] == comparisons["raw"]["works"][book]["previous"]["words"]
    for book, data in comparisons["overall"]["works"].items():
        assert data["previous"] == comparisons["raw"]["works"][book]["previous"]
        assert data["standalone"] == comparisons["matched"]["works"][book]["standalone"]

    complete = load(root+"complete")
    for field in ("population", "baseline", "candidate", "seed"):
        assert complete[field] == transfer[field]
    assert complete["sample"] == comparisons
    for part in ("sample", "remainder", "comparisons"):
        reports = complete[part]
        assert reports.keys() == comparisons.keys()
        for result in reports.values():
            check_report_errors(result)
            assert result["works"].keys() == volumes.keys()
        for book in volumes:
            raw = reports["raw"]["works"][book]
            matched = reports["matched"]["works"][book]
            overall = reports["overall"]["works"][book]
            assert raw["previous"] == overall["previous"]
            assert matched["standalone"] == overall["standalone"]
            assert raw["previous"]["words"] == matched["previous"]["words"]
    for variant, report in complete["comparisons"].items():
        sample = complete["sample"][variant]
        remaining = complete["remainder"][variant]
        for book, data in report["works"].items():
            first = sample["works"][book]
            second = remaining["works"][book]
            assert data["reports"] == volumes[book]["reports"] == first["reports"]+second["reports"]
            assert data["previous"]["words"] == volumes[book]["pilot"]["words"]
            for field in ("previous", "standalone", "paired"):
                assert Counter(first[field])+Counter(second[field]) == Counter(data[field])
            for side in ("previous", "standalone"):
                assert Counter(first["errors"][side])+Counter(second["errors"][side]) == Counter(data["errors"][side])
        for key in ("better", "worse", "tied"):
            assert report["reports"][key] == sample["reports"][key]+remaining["reports"][key]

    student = load(root+"student")
    test = load(root+"student-native")
    prior = load("standalone/attention/repeat-native")
    assert student["teacher"] == load(root+"full")["source"]
    assert student["sources"] == load(root+"full")["sources"]
    assert student["words"] == 400941 and student["parameters"] == 3239951
    assert student["source"] == test["baseline"] == prior["candidate"]
    assert test["candidate"] == student["q8_0"]["sha256"] != test["baseline"]
    assert len(student["history"]) == 6
    assert student["selected"] == max(range(1, 6), key=student["history"].__getitem__)
    check_export(student["precision"])
    assert test["panels"].keys() == prior["panels"].keys()
    for panel, report in test["panels"].items():
        check_report_errors(report)
        old = prior["panels"][panel]["works"]
        assert report["works"].keys() == old.keys()
        for book, data in report["works"].items():
            assert data["reports"] == old[book]["reports"]
            assert data["previous"] == old[book]["standalone"]


def check_distilled_choices():
    root = "standalone/adaptation/"
    prior = load("standalone/attention/repeat-native")
    teacher = load(root+"full")["source"]
    manifest = ROOT/"standalone/spans/sources.json"
    sources = json.loads(manifest.read_text())
    experiments = load(root+"choices")
    blend = load(root+"blend")
    trials = blend["trials"]
    grid = [(name, w) for name in ("domain", "wide") for w in (.125, .25, .5, .75, 1.)]
    assert [(row["name"], row["weight"]) for row in trials] == [("original", 0.)]+grid
    assert blend["parents"] == {k: load(root+k)["q8_0"]["sha256"] for k in ("domain", "wide")}
    assert blend["source"] == prior["candidate"] and blend["sources"] == load(root+"domain")["sources"]
    assert blend["selected"] == max(range(len(trials)), key=lambda i: trials[i]["exact"])
    assert abs(trials[0]["exact"]-load(root+"domain")["history"][0]) <= 2
    selected = trials[blend["selected"]]
    interior = 0 < selected["weight"] < 1
    assert ("q8_0" in blend) == interior
    assert set(experiments) == ({"domain", "wide", "blend"} if interior else {"domain", "wide"})
    for name in ("domain", "wide"):
        train = load(root+name)
        roles = {"pilot", "related"}
        if name == "wide":
            roles.add("hadith")
        assert train["roles"] == sorted(roles)
        assert train["seed"] == 301201 and train["parameters"] == 3239951
        assert train["sources"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
        assert train["teacher"] == teacher
        expected = sum(v["scored"] for k, v in sources.items() if v.get("role", k) in roles)
        assert train["words"] == expected == (2266466 if name == "wide" else 400941)
        labels = train["targets"]
        assert 0 < labels["revised"] <= labels["eligible"]
        assert 0 <= labels["max_sum_error"] < 1e-5 and labels["max_bare_error"] == 0
        history = train["history"]
        assert len(history) == (3 if name == "wide" else 5)
        assert history[0] == load(root+"domain")["history"][0]
        assert train["selected"] == max(range(1, len(history)), key=history.__getitem__)

    for name, result in experiments.items():
        train = load(root+name)
        assert train["source"] == result["baseline"] == prior["candidate"]
        assert train["q8_0"]["sha256"] == result["candidate"] != result["baseline"]
        assert train["q8_0"]["bytes"] == load("standalone/attention/conditional-repeat")["q8_0"]["bytes"]
        check_export(train["precision"])
        assert result["panels"].keys() == result["fixed"].keys() == result["ranks"].keys() == prior["panels"].keys()
        for panel, direct in result["panels"].items():
            fixed = result["fixed"][panel]
            original = prior["panels"][panel]["works"]
            for report in direct, fixed:
                check_report_errors(report)
                assert report["works"].keys() == original.keys()
                for book, data in report["works"].items():
                    assert data["previous"] == original[book]["standalone"]
                    assert data["reports"] == original[book]["reports"]
            ranks = result["ranks"][panel]
            possible = 0
            for book, data in fixed["works"].items():
                a, b = [data[k]["exact"]+data["errors"][k]["choice_only"] for k in ("previous", "standalone")]
                assert a == b
                possible += a
            assert ranks["top1"] == fixed["total"]["standalone"]["exact"]
            assert ranks["top1"] <= ranks["one_swap"] <= ranks["top2"] <= ranks["top3"] <= possible
            assert ranks["same_mask"] == possible <= ranks["words"] == direct["total"]["previous"]["words"]

    teacher_test = load(root+"teacher")
    assert teacher_test["candidate"] == load(root+"wide")["q8_0"]["sha256"]
    assert teacher_test["baseline"] == load(root+"spelling")["baseline"]
    assert teacher_test["panels"].keys() == prior["panels"].keys()
    for panel, results in teacher_test["panels"].items():
        assert results.keys() == {"raw", "matched", "overall"}
        previous = prior["panels"][panel]["works"]
        for report in results.values():
            check_report_errors(report)
            assert report["works"].keys() == previous.keys()
            for book, data in report["works"].items():
                assert data["reports"] == previous[book]["reports"]
                assert data["previous"]["words"] == previous[book]["standalone"]["words"]
        for book, data in results["overall"]["works"].items():
            assert data["previous"] == results["raw"]["works"][book]["previous"]
            assert data["standalone"] == results["matched"]["works"][book]["standalone"]


def check_word_beam(reader=False):
    if reader:
        prior = load("standalone/adaptation/full-native")
        test = load("standalone/adaptation/beam")
        panels = {p: reports["matched"] for p, reports in prior["panels"].items()}
        assert test["reader_header"] == 7+2+len("ابتثجحخدذرزسشصضطظعغفقكلمنهوىيءآأؤإئة")+14
        assert test["entries"] == load("standalone/attention/beam")["entries"]
    else:
        prior = load("standalone/attention/repeat-native")
        panels = prior["panels"]
        test = load("standalone/attention/beam")
        assert "reader_header" not in test
    assert test["sources"] == hashlib.sha256((ROOT/"standalone/spans/sources.json").read_bytes()).hexdigest()
    assert test["model"] == prior["candidate"]
    assert set(test["files"]) == {"ranker.bin"}
    minimum = test.get("reader_header", 0)+400+65536*4+7*test["entries"]
    excess = test["files"]["ranker.bin"]["bytes"]-minimum
    assert 0 <= excess <= 4*test["entries"] and excess % 4 == 0
    for file in test["files"].values():
        assert file["bytes"] > 0 and len(bytes.fromhex(file["sha256"])) == 32
    assert 0 < test["entries"] <= 20000000
    selection = test["selection"]
    grid, folds = selection["grid"], selection["folds"]
    assert grid == [0, .25, .5, .75, 1]
    assert len(folds) == 5 and all(len(row) == len(grid) for row in folds)
    votes = [sum(col) for col in zip(*folds)]
    assert votes[0] == test["coverage"]["dev"]["baseline"]
    assert max(votes) <= test["coverage"]["dev"]["reachable"]
    assert selection["strength"] == grid[votes.index(max(votes))]
    assert test["panels"].keys() == test["full"].keys() == test["coverage"].keys() == panels.keys()
    for panel, selected in test["panels"].items():
        full = test["full"][panel]
        if selection["strength"] == 1:
            assert selected == full
        if not selection["strength"]:
            assert not selected["total"]["paired"]["changed"]
        coverage = test["coverage"][panel]
        assert coverage["baseline"] == panels[panel]["total"]["standalone"]["exact"]
        for report in selected, full:
            check_report_errors(report)
            previous = panels[panel]["works"]
            assert report["works"].keys() == previous.keys()
            compatible = 0
            for book, data in report["works"].items():
                assert data["previous"] == previous[book]["standalone"]
                assert data["reports"] == previous[book]["reports"]
                before, after = [data[k]["exact"]+data["errors"][k]["choice_only"]
                                 for k in ("previous", "standalone")]
                assert before == after
                compatible += before
            assert coverage["baseline"] <= coverage["reachable"] <= compatible
            assert report["total"]["standalone"]["exact"] <= coverage["reachable"]


def check_beam_penalties(reader=False):
    root = "standalone/adaptation/" if reader else "standalone/attention/"
    prior = load(root+"beam")
    run = load(root+"penalties")
    assert run["model"] == prior["model"] and run["sources"] == prior["sources"]
    assert run["previous"] == prior["files"]["ranker.bin"] and run["cutoff"] == 12
    variants = run["variants"]
    assert set(variants) == {"full", "compact"}
    assert 0 < variants["compact"]["entries"] < variants["full"]["entries"] == prior["entries"]
    for name, result in variants.items():
        # Only counts below 12 were removed, all in the seven-byte encoding.
        assert result["bytes"] == run["previous"]["bytes"]-7*(prior["entries"]-result["entries"])
        assert len(bytes.fromhex(result["sha256"])) == 32
        sel = result["selection"]
        grid, folds = sel["grid"], sel["folds"]
        assert grid == [0, .25, -.25, .5, -.5, 1, -1, 2, 4]
        assert len(folds) == 5 and all(len(f) == len(grid) for f in folds)
        assert all(len(row) == len(grid) and min(row) >= 0 for f in folds for row in f)
        votes = {(a, b): sum(f[i][j] for f in folds)
                 for i, a in enumerate(grid) for j, b in enumerate(grid)}
        assert votes[0, 0] == sel["neutral"]
        shared = max(grid, key=lambda a: votes[a, a])
        assert shared == sel["shared"] and votes[shared, shared] == sel["shared_exact"]
        best = max(votes, key=votes.get)
        assert best == (sel["internal"], sel["ending"])
        assert votes[best] == sel["exact"] <= prior["coverage"]["dev"]["reachable"]
        if name == "full":
            assert [f[0][0] for f in folds] == [row[-1] for row in prior["selection"]["folds"]]
        assert prior["panels"].keys() == result["panels"].keys() == result["effect"].keys()
        for panel, report in result["panels"].items():
            old = prior["panels"][panel]
            effect = result["effect"][panel]
            if name == "full":
                assert report == effect
            if best == (0, 0):
                assert effect["total"]["paired"].get("changed", 0) == 0
            assert report["total"]["standalone"]["exact"] <= prior["coverage"][panel]["reachable"]
            for comparison in (report, effect):
                check_report_errors(comparison)
                assert comparison["works"].keys() == old["works"].keys()
                for book, data in comparison["works"].items():
                    assert data["reports"] == old["works"][book]["reports"]
                    assert data["standalone"] == report["works"][book]["standalone"]
                    assert data["previous"]["exact"]+data["errors"]["previous"]["choice_only"] == (
                        data["standalone"]["exact"]+data["errors"]["standalone"]["choice_only"])
                    assert report["works"][book]["previous"] == old["works"][book]["standalone"]

    main = variants["full"]["panels"]["reserve"]
    counts = sum((Counter(w["errors"]["standalone"]) for w in main["works"].values()), Counter())
    metrics = main["total"]["standalone"]
    reachable = prior["coverage"]["reserve"]["reachable"]
    missed = reachable-metrics["exact"]
    excluded = counts["choice_only"]-missed
    placement = counts["placement_only"]+counts["both_types"]
    assert missed+excluded+placement == metrics["words"]-metrics["exact"]
    assert (missed, excluded, placement) == ((977, 115, 588) if reader else (1400, 208, 644))

    bench = load(root+"beam-speed")
    reference = load("standalone/choices/compact-speed")
    for field in ("reports", "words", "letters", "input_sha256"):
        assert bench[field] == reference[field]
    for key, size in (("base", 0), ("published", run["previous"]["bytes"]),
                      ("compact", variants["compact"]["bytes"])):
        timing = bench[key]
        assert timing["bytes"] == bench["base"]["bytes"]+size
        assert len(bytes.fromhex(timing["digest"])) == 32 and len(timing["runs"]) == 3
        assert timing["median_seconds"] == sorted(t["seconds"] for t in timing["runs"])[1] > 0
        assert timing["max_peak_kib"] == max(t["peak_kib"] for t in timing["runs"]) > 0


def check_beam_reference():
    test = load("standalone/beam-reference")
    original = load("standalone/adaptation/full-native")
    assert test["ichkil"] == original["baseline"]
    assert test["panels"].keys() == original["panels"].keys()
    assert set(test["models"]) == {"independent", "adapted"}
    for name, folder in (("independent", "attention"), ("adapted", "adaptation")):
        prior = load(f"standalone/{folder}/beam")
        candidate = load(f"standalone/{folder}/penalties")["variants"]["full"]
        assert test["models"][name] == dict(model=prior["model"], full=candidate["sha256"])
        for panel, results in test["panels"].items():
            baseline = prior["panels"][panel]["works"]
            reference = original["panels"][panel]["matched"]["works"]
            expected = candidate["panels"][panel]["works"]
            for suffix, before in (("ichkil", reference), (name+"_base", baseline)):
                report = results[name+"_vs_"+suffix]
                check_report_errors(report)
                assert report["works"].keys() == expected.keys() == before.keys()
                for book, data in report["works"].items():
                    assert data["previous"] == before[book]["previous"]
                    assert data["standalone"] == expected[book]["standalone"]
                    assert data["reports"] == expected[book]["reports"] == before[book]["reports"]


def check_context_audit(folder, data):
    root = "standalone/"+folder+"/"
    audit = load(root+"beam-context-audit")
    beam = load(root+"beam")
    assert audit["ranker"] == data["sha256"]
    assert audit["panels"].keys() == data["panels"].keys()
    absent = {"placement", "spelling", "top_three", "beam_width"}
    missed = {"unknown_base", "fixed_rival", "wrong_direction", "no_grid_win", "grid_win"}
    for panel, stats in audit["panels"].items():
        report = data["panels"][panel]
        assert stats["works"].keys() == report["works"].keys()
        assert sum((Counter(w) for w in stats["works"].values()), Counter()) == stats["total"]
        for book, values in stats["works"].items():
            counts = Counter(values)
            assert counts.keys() <= absent | missed | {"correct", "recovered", "lost"}
            assert all(isinstance(v, int) and v >= 0 for v in values.values())
            old = report["works"][book]
            err = old["errors"]["previous"]
            assert counts["placement"] == err["placement_only"]+err["both_types"]
            assert counts["correct"] == old["previous"]["exact"]
            assert sum(counts[k] for k in absent | missed) == old["previous"]["words"]-counts["correct"]
            assert counts["recovered"] == old["paired"]["corrected"] <= counts["grid_win"]
            assert counts["lost"] == old["paired"]["lost"]
        total = Counter(stats["total"])
        assert total["correct"]+sum(total[k] for k in missed) == beam["coverage"][panel]["reachable"]


def check_beam_context():
    root = "standalone/"
    train = load(root+"context-training")
    assert train["seed"] == 301201 and train["scored"] == 2266466
    assert 0 < train["groups"] <= train["domain"] < train["train"] < train["scored"]
    assert train["bytes"] == 4+4*(16384*24+24*96+24+8192*24)
    assert len(bytes.fromhex(train["sha256"])) == 32
    assert [(h["phase"], h["epoch"]) for h in train["history"]] == [
        (phase, n+1) for phase, epochs in (("all", 4), ("domain", 2)) for n in range(epochs)]
    assert 0 < train["frequent"] <= train["dev"] <= 7282
    assert train["best"] == max(h["exact"] for h in train["history"]) <= train["dev"]
    benchmark = load(root+"beam-reference")
    for folder, model in (("attention", "independent"), ("adaptation", "adapted")):
        prior = load(root+folder+"/penalties")
        full = prior["variants"]["full"]
        data = load(root+folder+"/beam-context")
        check_context_audit(folder, data)
        assert train["sources"] == prior["sources"] and data["context"] == train["sha256"]
        assert data["previous"] == full["sha256"] and data["model"] == prior["model"]
        assert data["ichkil"] == benchmark["ichkil"]
        assert data["bytes"] == full["bytes"]+8+train["bytes"]
        assert len(bytes.fromhex(data["sha256"])) == 32
        sel = data["selection"]
        grid, folds = sel["grid"], sel["folds"]
        assert grid == [0, .125, .25, .5, .75, 1, 1.5, 2]
        assert len(folds) == 5 and all(len(row) == len(grid) and min(row) >= 0 for row in folds)
        totals = [sum(col) for col in zip(*folds)]
        costs = full["selection"]
        i, j = (costs["grid"].index(costs[k]) for k in ("internal", "ending"))
        assert [f[0] for f in folds] == [f[i][j] for f in costs["folds"]]
        assert sel["strength"] == grid[totals.index(max(totals))]
        assert data["tested_strength"] == (sel["strength"] or .5)
        assert data["panels"].keys() == data["reference"].keys() == data["probe"].keys() == full["panels"].keys()
        for panel, report in data["panels"].items():
            ref = data["reference"][panel]
            old = benchmark["panels"][panel][model+"_vs_ichkil"]
            probe = data["probe"][panel]
            assert 0 <= probe["max_error"] < 1e-4
            assert 0 <= probe["words"] <= probe["alternatives"] <= 11*probe["words"]
            check_report_errors(report)
            check_report_errors(ref)
            assert report["works"].keys() == ref["works"].keys() == old["works"].keys()
            for book, after in report["works"].items():
                before = old["works"][book]
                direct = ref["works"][book]
                assert after["reports"] == before["reports"] == direct["reports"]
                assert after["previous"] == before["standalone"]
                assert direct["previous"] == before["previous"]
                assert direct["standalone"] == after["standalone"]
                compatible = [after[k]["exact"]+after["errors"][k]["choice_only"]
                              for k in ("standalone", "previous")]
                assert compatible[0] == compatible[1]


def check_beam_patterns():
    root = "standalone/"
    train = load(root+"pattern-training")
    assert train["seed"] == 301202 and train["scored"] == 2266466
    assert 0 < train["domain"] < train["marks"] and train["scored"] <= train["marks"]
    assert train["dev"] == 7282 and train["dev_marks"] >= train["dev"]
    assert train["bytes"] == 4+4*(32768*24+120*64+64+64*14+14)
    assert len(bytes.fromhex(train["sha256"])) == 32
    assert [(h["phase"], h["epoch"]) for h in train["history"]] == [
        (phase, n+1) for phase, epochs in (("all", 4), ("domain", 2)) for n in range(epochs)]
    assert train["best"] == max(h["exact"] for h in train["history"]) <= train["dev"]
    for h in train["history"]:
        assert 0 <= h["exact"] <= h["marks"] <= train["dev_marks"]
    for folder in ("attention", "adaptation"):
        path = root+folder+"/"
        prior = load(path+"penalties")
        context = load(path+"beam-context")
        audit = load(path+"beam-context-audit")
        data = load(path+"beam-patterns")
        old = context if folder == "attention" else prior["variants"]["full"]
        assert train["sources"] == prior["sources"] and data["patterns"] == train["sha256"]
        assert data["previous"] == old["sha256"] and data["model"] == prior["model"]
        assert data["ichkil"] == context["ichkil"]
        assert data["bytes"] == old["bytes"]+20+train["bytes"]
        assert len(bytes.fromhex(data["sha256"])) == 32
        assert old["panels"]["dev"]["total"]["standalone"]["marked_letters"] == train["dev_marks"]
        sel = data["selection"]
        grid, folds = sel["grid"], sel["folds"]
        assert grid == [0, .0625, .125, .25, .5, .75, 1, 1.5]
        assert set(folds) == {"unsupported", "supported"}
        for k, name in enumerate(("unsupported", "supported")):
            votes = folds[name]
            assert len(votes) == 5 and all(len(row) == len(grid) and min(row) >= 0 for row in votes)
            totals = [sum(col) for col in zip(*votes)]
            assert sel["strengths"][k] == grid[totals.index(max(totals))]
        baseline = context["selection"]
        idx = baseline["grid"].index(baseline["strength"])
        assert [a[0]+b[0] for a, b in zip(folds["unsupported"], folds["supported"])] == [
            v[idx] for v in baseline["folds"]]
        assert data["tested_strengths"] == (sel["strengths"] if any(sel["strengths"]) else [.125, .125])
        for key in ("panels", "probe", "breakdown", "reference"):
            assert data[key].keys() == old["panels"].keys()
        for panel, report in data["panels"].items():
            ref = data["reference"][panel]
            check_report_errors(report)
            check_report_errors(ref)
            probe = data["probe"][panel]
            assert probe["positions"] >= report["total"]["previous"]["marked_letters"]
            assert 0 <= probe["max_error"] < .0002
            groups = data["breakdown"][panel]["groups"]
            assert groups.keys() == folds.keys()
            for k, name in enumerate(("unsupported", "supported")):
                group = groups[name]
                assert group["trial"]-group["previous"] == group["corrected"]-group["lost"]
                assert 0 <= group["corrected"] <= group["words"]-group["previous"]
                assert 0 <= group["lost"] <= group["previous"]
                if not data["tested_strengths"][k]:
                    assert not group["corrected"] and not group["lost"]
            total = sum((Counter(group) for group in groups.values()), Counter())
            for key, field in (("previous", "previous"), ("trial", "standalone")):
                assert total[key] == report["total"][field]["exact"]
                assert total["words"] == report["total"][field]["words"]
            for key in ("corrected", "lost"):
                assert total[key] == report["total"]["paired"].get(key, 0)
            blocked = data["breakdown"][panel]["blocked"]
            for reason, group in (("unknown_base", "unsupported"), ("fixed_rival", "supported")):
                counts = Counter(blocked[reason])
                assert counts["words"] == audit["panels"][panel]["total"].get(reason, 0)
                assert 0 <= counts["corrected"] <= min(counts["words"], groups[group]["corrected"])
            assert report["works"].keys() == ref["works"].keys() == old["panels"][panel]["works"].keys()
            for book, after in report["works"].items():
                before = old["panels"][panel]["works"][book]
                direct = ref["works"][book]
                assert after["reports"] == before["reports"] == direct["reports"]
                assert after["previous"] == before["standalone"]
                assert direct["previous"] == context["reference"][panel]["works"][book]["previous"]
                assert direct["standalone"] == after["standalone"]
                assert after["previous"]["exact"]+after["errors"]["previous"]["choice_only"] == (
                    after["standalone"]["exact"]+after["errors"]["standalone"]["choice_only"])


def check_compact_patterns():
    path = "standalone/attention/"
    full = load(path+"beam-patterns")
    parent = load(path+"beam")
    run = load(path+"compact-patterns")
    assert run["model"] == full["model"] and run["full"] == full["sha256"]
    assert run["patterns"] == full["patterns"] and len(bytes.fromhex(run["sha256"])) == 32
    assert run["bytes"] == load("standalone/pattern-training")["bytes"]+20
    selection = run["selection"]
    grid, votes = selection["grid"], selection["votes"]
    assert grid == full["selection"]["grid"]
    assert len(votes) == len(grid) and all(len(row) == len(grid) and min(row) >= 0 for row in votes)
    assert votes[0][0] == parent["coverage"]["dev"]["baseline"]
    scores = {(a, b): votes[i][j] for i, a in enumerate(grid) for j, b in enumerate(grid)}
    best = max(scores, key=scores.get)
    assert list(best) == selection["strengths"]
    assert scores[best] == run["panels"]["dev"]["total"]["standalone"]["exact"]
    for field in ("ranked", "panels", "comparison", "probe"):
        assert run[field].keys() == full["panels"].keys()
    for panel, report in run["panels"].items():
        probe = run["probe"][panel]
        assert probe["positions"] == full["probe"][panel]["positions"]
        assert 0 <= probe["max_error"] < .0002
        expected = full["panels"][panel]["works"]
        for field in ("ranked", "panels", "comparison"):
            pair = run[field][panel]
            check_report_errors(pair)
            assert pair["works"].keys() == expected.keys()
            for book, data in pair["works"].items():
                base = parent["panels"][panel]["works"][book]["previous"]
                ranked = expected[book]["standalone"]
                compact = report["works"][book]["standalone"]
                assert data["reports"] == expected[book]["reports"]
                assert data["previous"] == (ranked if field == "comparison" else base)
                assert data["standalone"] == (ranked if field == "ranked" else compact)
                assert data["previous"]["exact"]+data["errors"]["previous"]["choice_only"] == (
                    data["standalone"]["exact"]+data["errors"]["standalone"]["choice_only"])
    speed = load(path+"pattern-speed")
    ref = load(path+"beam-speed")
    for field in ("reports", "words", "letters", "input_sha256", "base"):
        if field == "base":
            assert speed[field]["bytes"] == ref[field]["bytes"]
            assert speed[field]["digest"] == ref[field]["digest"]
        else:
            assert speed[field] == ref[field]
    for key, size in (("base", 0), ("published", full["bytes"]), ("compact", run["bytes"])):
        timing = speed[key]
        assert timing["bytes"] == speed["base"]["bytes"]+size
        assert len(bytes.fromhex(timing["digest"])) == 32 and len(timing["runs"]) == 3
        assert timing["median_seconds"] == sorted(t["seconds"] for t in timing["runs"])[1] > 0
        assert timing["max_peak_kib"] == max(t["peak_kib"] for t in timing["runs"]) > 0


def check_transfer():
    root = "standalone/transfer/"
    split = load(root+"transfer-data")
    fit = load(root+"transfer-fit")
    evaluation = load(root+"transfer-eval")
    frozen = load(root+"transfer-readers")
    parent = load("standalone/attention/compact-patterns")
    reader = load("standalone/adaptation/beam-patterns")

    def digest(name):
        return hashlib.sha256((ROOT/(root+name+".json")).read_bytes()).hexdigest()

    assert evaluation["fit"] == digest("transfer-fit")
    assert frozen["split"] == fit["split"] == digest("transfer-data")
    assert split["registry"] == "32dd45bfd265eb6ee285597e90bb944e07c74ddf0ea750fab96568d722e9f25c"
    assert split["seed"] == fit["seed"] == 301230
    assert fit["model"] == frozen["model"] == parent["model"]
    assert frozen["independent"] == parent["full"] and fit["parent"] == parent["sha256"]
    assert frozen["reader"] == evaluation["reader"] == reader["model"]
    assert frozen["ichkil"] == evaluation["ichkil"] == reader["ichkil"]
    assert frozen["full"] == reader["previous"] and evaluation["ranked"] == reader["sha256"]
    works = split["works"]
    test = {k for k, v in works.items() if v["role"] == "transfer"}
    train = {k for k, v in works.items() if v["role"] == "extra"}
    assert test == {"al-maghazi", "al-sahifa-al-sajjadiyya"}
    assert train == {"al-muhalla", "al-rawd-al-unuf", "al-sira-al-nabawiyya", "al-umm"}
    assert test | train == works.keys()
    for name, v in works.items():
        assert 8*v["rows"] <= v["words"] <= min(60*v["rows"], v["raw_words"])
        assert .90*v["words"] <= v["scored"] <= v["words"]
        assert len(bytes.fromhex(v["sha256"])) == 32
        if name in test:
            assert v["rows"] <= v["passages"] and 4000 <= v["scored"] < 4060
    assert fit["words"] == sum(works[k]["scored"] for k in train) == 305684
    assert fit["words"] <= fit["marks"] and fit["per_epoch"] == 2*fit["marks"]
    assert fit["arms"].keys() == {"replay", "mixed"}
    options = dict(parent=fit["dev_start"])
    for arm in ("replay", "mixed"):
        info = fit["arms"][arm]
        scores = info["exact"]
        assert len(scores) == 2 and info["epoch"] == 1+scores.index(max(scores))
        assert len(bytes.fromhex(info["sha256"])) == 32
        options[arm] = max(scores)
    assert fit["selected"] == max(options, key=options.get)
    panels = evaluation["panels"]
    assert panels.keys() == {"dev", "reserve", "transfer"}
    for panel, results in panels.items():
        metrics, ceiling = {}, {}
        pairs = {"parent_to_mixed", "parent_to_replay", "replay_to_mixed"}
        if panel == "transfer":
            pairs.update(("base_to_parent", "ichkil_to_adapted", "adapted_to_ranked",
                          "ichkil_to_ranked", "ichkil_to_parent", "ichkil_to_mixed"))
        assert results.keys() == pairs
        comparisons = list(results.items())
        if panel == "transfer":
            assert frozen["comparisons"]["ichkil_to_adapted"] == results["ichkil_to_adapted"]
            comparisons.extend(frozen["comparisons"].items())
        for pair, report in comparisons:
            check_report_errors(report)
            names = pair.split("_to_")
            for name, field in zip(names, ("previous", "standalone"), strict=True):
                values = {k: v[field] for k, v in report["works"].items()}
                assert metrics.setdefault(name, values) == values
                if panel == "dev":
                    assert report["total"][field]["exact"] == options[name]
                if panel == "transfer":
                    assert values.keys() == test
                    for k, v in values.items():
                        if name in ("base", "parent", "replay", "mixed", "independent"):
                            # Changing a vowel's identity cannot repair missing or extra marks.
                            bound = v["exact"]+report["works"][k]["errors"][field]["choice_only"]
                            assert ceiling.setdefault(k, bound) == bound
                        assert v["words"] == works[k]["scored"]
                        assert report["works"][k]["reports"] == works[k]["rows"]
                elif name == "parent":
                    assert values == {k: v["standalone"] for k, v in parent["panels"][panel]["works"].items()}
        if panel == "transfer":
            assert {"ichkil_raw", "adapted_raw", "independent", "full"} <= metrics.keys()
            assert sum(ceiling.values()) == 7640


def check_joint_letters():
    root = "standalone/"
    fit = load(root+"transfer/joint-fit")
    run = load(root+"transfer/joint-eval")
    plain = load(root+"attention/compact-patterns")
    ranked = load(root+"attention/beam-patterns")
    transfer = load(root+"transfer/transfer-eval")["panels"]["transfer"]
    readers = load(root+"transfer/transfer-readers")["comparisons"]
    assert run["model"] == plain["model"] and run["full"] == ranked["sha256"]
    assert fit["sha256"] == run["network"] and len(bytes.fromhex(fit["sha256"])) == 32
    assert fit["split"] == load(root+"transfer/transfer-fit")["split"]
    assert fit["sources"] == load(root+"pattern-training")["sources"]
    assert fit["seed"] == 301231 and fit["words"] == 2266466+305684
    assert 0 < fit["related"] < fit["letters"] and 0 < fit["bare"] < fit["letters"]
    assert fit["bytes"] == 4*(1+32768*32+7*32*96+96+15*96+15)
    assert fit["dev"] == 7282 and fit["best"] == max(t["exact"] for t in fit["history"])
    assert [(t["phase"], t["epoch"]) for t in fit["history"]] == [
        (phase, i+1) for phase, n in (("all", 4), ("domain", 2)) for i in range(n)]
    assert all(0 <= t["exact"] <= t["mask"] <= fit["dev"] for t in fit["history"])
    grid = run["grid"]
    assert grid == [0, .0625, .125, .25, .5, 1]
    assert run["selection"].keys() == {"plain", "ranked"}
    assert run["panels"].keys() == run["probe"].keys() == {*ranked["panels"], "transfer"}
    pairs = [[p, c] for p in grid for c in grid]
    for name, result in run["selection"].items():
        votes = result["exact"]
        assert len(votes) == len(pairs) and 0 <= min(votes) <= max(votes) <= fit["dev"]
        assert result["best"] == pairs[votes.index(max(votes))]
        assert result["tested"] == (result["best"] if any(result["best"]) else [.125, .125])
        assert result["bytes"] == fit["bytes"]+12 and len(bytes.fromhex(result["sha256"])) == 32
        dev = run["panels"]["dev"][name]["total"]
        assert votes[0] == dev["previous"]["exact"]
        assert votes[pairs.index(result["tested"])] == dev["standalone"]["exact"]
    for panel, results in run["panels"].items():
        probe = run["probe"][panel]
        assert 0 <= probe["max_error"] < .0002 and probe["letters"] > 0
        assert results.keys() == run["selection"].keys()
        if panel == "transfer":
            references = (transfer["base_to_parent"], readers["ichkil_to_independent"])
        else:
            references = (plain["panels"][panel], ranked["panels"][panel])
        for (name, field), reference in zip((("plain", "previous"), ("ranked", "standalone")), references):
            report = results[name]
            check_report_errors(report)
            assert report["works"].keys() == reference["works"].keys()
            for work, row in report["works"].items():
                assert row["previous"] == reference["works"][work][field]
                assert row["reports"] == reference["works"][work]["reports"]
            e = report["edits"]
            assert min(e.values()) >= 0
            assert e["added"]+e["removed"] == e["fixed"]+e["lost"]
            assert report["total"]["paired"].get("changed", 0) <= e["fixed"]+e["lost"]+e["switched"] <= probe["letters"]


def check_joint_source():
    root = "standalone/transfer/"
    source = load(root+"joint-source")
    previous = load(root+"joint-eval")
    assert source["previous"] == hashlib.sha256((ROOT/(root+"joint-eval.json")).read_bytes()).hexdigest()
    assert source["ichkil"] == load(root+"transfer-readers")["ichkil"]
    assert source["grid"] == previous["grid"]
    grid = source["grid"]
    pairs = [[p, c] for p in grid for c in grid]
    votes = source["votes"]
    assert len(votes) == len(pairs) and source["best"] == pairs[votes.index(max(votes))]
    assert len(bytes.fromhex(source["sha256"])) == 32
    panels = source["panels"]
    assert panels.keys() == {"calibration", "unseen", "transfer"}
    required = {"calibration": {"akhlaq-hamalat-al-quran", "kashf-al-asrar"},
                "unseen": {"al-turuq-al-hukmiyya", "ahkam-al-quran"}}
    assert source["sources"].keys() == required["calibration"] | required["unseen"]
    for panel, results in panels.items():
        assert 0 <= results["max_error"] < .0002 and results["letters"] > 0
        base = results["base"]
        changed = results["edits"]
        assert changed["fixed"]+changed["lost"] == changed["added"]+changed["removed"]
        assert changed["switched"]+changed["added"]+changed["removed"] <= results["letters"]
        if panel == "calibration":
            assert votes[0] == base["total"]["previous"]["exact"]
            assert max(votes) == base["total"]["standalone"]["exact"]
            assert "ichkil" not in results
        if panel in required:
            assert base["works"].keys() == required[panel]
        else:
            assert base["works"].keys() == previous["panels"]["transfer"]["plain"]["works"].keys()
        for key in ["base", "pilot", "source_only"]+([] if panel == "calibration" else ["ichkil"]):
            check_report_errors(results[key])
            assert results[key]["works"].keys() == base["works"].keys()
        for book, record in base["works"].items():
            pilot = results["pilot"]["works"][book]
            assert pilot["standalone"] == record["standalone"]
            assert pilot["previous"] == results["source_only"]["works"][book]["previous"]
            if panel != "calibration":
                assert results["ichkil"]["works"][book]["standalone"] == record["standalone"]
            if panel in required:
                work = source["sources"][book]
                assert work["role"] == panel and work["passages"] >= work["rows"] == record["reports"]
                assert 100 <= work["scored"] == record["standalone"]["words"] < 4060
                assert .9*work["words"] <= work["scored"] <= work["words"]
            else:
                prior = previous["panels"]["transfer"]["plain"]["works"][book]
                assert prior["standalone"] == pilot["previous"] and prior["previous"] == record["previous"]
                ref = load(root+"transfer-readers")["comparisons"]["ichkil_to_independent"]["works"][book]
                assert results["ichkil"]["works"][book]["previous"] == ref["previous"]


def check_joint_profiles(auto=False):
    root = "standalone/transfer/"
    source = load(root+"joint-source")
    cache = load(root+"joint-cache")
    new = load(root+"joint-panels")
    styled = load(root+"joint-profiles")
    result = load(root+"joint-auto") if auto else styled
    assert result["cache"] == hashlib.sha256((ROOT/(root+"joint-cache.json")).read_bytes()).hexdigest()
    assert cache["joint"] == source["sha256"] and cache["ichkil"] == source["ichkil"]
    assert cache["panels"].keys() == {"calibration", "unseen", "transfer", "additional"}
    for panel in cache["panels"].values():
        assert panel.keys() == {"independent", "adapted", "network", "ichkil", "input", "labels"}
        assert all(len(bytes.fromhex(value)) == 32 for value in panel.values())
    assert new.keys() == {"al-waraqat", "nasb-al-raya", "nayl-al-awtar", "al-siyasa-al-shariyya"}
    assert sum(v["scored"] for v in new.values()) == 4845
    inventory = {name: v for name, v in source["sources"].items() if v["role"] == "unseen"}
    inventory.update({name: v for name, v in load(root+"transfer-data")["works"].items()
                      if v["role"] == "transfer"})
    inventory.update(new)
    assert inventory.keys() == result["reports"].keys()
    for name, v in inventory.items():
        split = result["reports"][name]
        assert split["panel"] == v.get("role", "additional")
        assert split["fit"] == v["rows"]//5 and split["fit"]+split["test"] == v["rows"]
        assert split["labeled"]+split["scored"] == v["scored"]
        assert split["labeled"] > 0 and split["scored"] > 0
        if auto:
            assert {k: v for k, v in split.items() if k != "reference"} == styled["reports"][name]
            ref = split["reference"]
            assert ref["raw"] == (ref["scores"][0] > ref["scores"][1])
            assert 0 <= min(ref["scores"]) <= max(ref["scores"]) <= split["labeled"]
    grid = result["grid"]
    assert grid == [0, .125, .25, .5, 1, 2]
    choices = [[p, c] for p in grid for c in grid]
    refs = {}
    assert result["models"].keys() == {"independent", "adapted"}
    for name, model in result["models"].items():
        old = load("standalone/"+("attention" if name == "independent" else "adaptation")+"/penalties")
        assert cache[name] == dict(model=old["model"], table=old["variants"]["full"]["sha256"])
        fixed = model["fixed"]
        assert fixed["labeled"] == 8057 and fixed["reports"] == 200
        votes = fixed["votes"]
        assert len(votes) == len(choices)*(2 if auto else 1)
        best = votes.index(max(votes))
        assert fixed["strengths"] == choices[best % len(choices)]
        if auto:
            assert fixed["raw"] == (best >= len(choices))
            assert votes[:len(choices)] == styled["models"][name]["fixed"]["votes"]
        if name == "independent":
            assert votes[0] == 6016 and votes[choices.index([1, 1])] == 6221
        assert model["local"].keys() == inventory.keys()
        for book, v in model["local"].items():
            assert v["strengths"] in choices and len(bytes.fromhex(v["sha256"])) == 32
            assert v["reports"] == result["reports"][book]["fit"]
            assert v["labeled"] == result["reports"][book]["labeled"]
        assert model["frozen"].keys() == model["panels"].keys() == {"transfer", "unseen", "additional"}
        for mode in ("frozen", "panels"):
            for panel, pairs in model[mode].items():
                expected = {b for b, v in result["reports"].items() if v["panel"] == panel}
                keys = {"raw", "ichkil", "base"} if mode == "frozen" else {
                    "base_to_fixed", "raw_to_fixed", "ichkil_to_fixed", "fixed_to_weights",
                    "weights_to_edited", "fixed_to_edited", "ichkil_to_edited"}
                if auto and mode == "panels":
                    keys.update(("raw_to_edited", "reference_to_edited"))
                assert pairs.keys() == keys
                for pair, scores in pairs.items():
                    check_report_errors(scores)
                    assert scores["works"].keys() == expected
                    a, b = (pair, "fixed") if mode == "frozen" else pair.split("_to_")
                    for book, data in scores["works"].items():
                        split = result["reports"][book]
                        whole = mode == "frozen"
                        assert data["reports"] == (inventory[book]["rows"] if whole else split["test"])
                        assert data["previous"]["words"] == (inventory[book]["scored"] if whole else split["scored"])
                        for role, field in ((a, "previous"), (b, "standalone")):
                            key = (mode, book, role, None if role in ("raw", "ichkil", "reference") else name)
                            assert refs.setdefault(key, data[field]) == data[field]
                        if auto and a in ("base", "raw", "ichkil") and pair in styled["models"][name][mode][panel]:
                            before = styled["models"][name][mode][panel][pair]["works"][book]
                            assert before["previous"] == data["previous"]
                        if whole and panel != "additional" and pair == "ichkil":
                            assert data["previous"] == source["panels"][panel]["ichkil"]["works"][book]["previous"]


def check_expanded():
    root = "standalone/expanded/"
    old = "standalone/transfer/"

    def digest(path):
        return hashlib.sha256((ROOT/(path+".json")).read_bytes()).hexdigest()

    data = load(root+"expanded-data")
    run = load(root+"expanded-eval")
    previous = load(old+"joint-auto")
    cache = load(old+"joint-cache")
    capped = load(old+"joint-fit")
    transfer = load(old+"transfer-data")
    assert run["prior"] == digest(old+"joint-auto") and run["grid"] == previous["grid"]
    assert data["sources"] == capped["sources"] and data["registry"] == transfer["registry"]
    assert data["calibration"] == cache["panels"]["calibration"]["labels"]
    known = {**transfer["works"], **load(old+"joint-source")["sources"], **load(old+"joint-panels")}
    assert data["works"].keys() == known.keys()
    extra = 0
    for book, v in data["works"].items():
        prior = known[book]
        assert all(v[k] == prior[k] for k in ("revision", "sha256"))
        if book in previous["reports"]:
            assert v["role"] == ("excluded" if previous["reports"][book]["panel"] == "additional" else "protected")
        elif prior["role"] == "calibration":
            assert v == prior
        else:
            assert prior["role"] == "extra" and v["role"] == "training"
            assert v["passages"] == prior["passages"] and v["raw_words"] == prior["raw_words"]
            assert 0 < v["scored"] <= v["words"] <= v["raw_words"]
            extra += v["scored"]
    assert extra == 852025
    keys = ("expanded", "specialist", "average")
    assert run["networks"].keys() == set(keys)
    for key, file in zip(keys[:2], ("joint-fit", "special-fit")):
        net = run["networks"][key]
        fit = load(root+file)
        assert net["fit"] == digest(root+file) and fit["split"] == digest(root+"expanded-data")
        assert fit["sources"] == data["sources"] and fit["seed"] == capped["seed"]
        assert fit["bytes"] == capped["bytes"]
        assert all(len(bytes.fromhex(r["sha256"])) == 32 for r in (fit, net))
        mixed = key == "expanded"
        assert fit["words"] == extra + (2266466 if mixed else 0)
        assert fit["related"] == (capped["related"] if mixed else 0)
        assert fit["letters"] > fit["words"] and 0 < fit["bare"] < fit["letters"]
        assert fit["dev"] == (7282 if mixed else 8057)
        assert fit["best"] == max(t["exact"] for t in fit["history"])
        phases = [("all", 4), ("domain", 2)] if mixed else [("tashkeela", 6)]
        assert [(t["phase"], t["epoch"]) for t in fit["history"]] == [
            (p, i+1) for p, n in phases for i in range(n)]
        assert all(0 <= t["exact"] <= t["mask"] <= fit["dev"] for t in fit["history"])
    average = run["networks"]["average"]
    assert average["bytes"] == 12+2*capped["bytes"] and len(bytes.fromhex(average["sha256"])) == 32
    for net in run["networks"].values():
        assert net["probe"].keys() == cache["panels"].keys()
        for panel, probe in net["probe"].items():
            assert 0 <= probe["max_error"] < .0002 and probe["letters"] > 0
            assert probe["letters"] == run["networks"]["expanded"]["probe"][panel]["letters"]

    grid = [[p, c] for p in run["grid"] for c in run["grid"]]
    assert run["models"].keys() == previous["models"].keys()
    for name, result in run["models"].items():
        before = previous["models"][name]
        profiles = result["profiles"]
        assert profiles.keys() == {"network", *keys} and profiles["network"] == before["fixed"]
        for profile in profiles.values():
            assert profile["labeled"] == 8057 and profile["reports"] == 200
            votes = profile["votes"]
            assert len(votes) == 2*len(grid) and 0 <= min(votes) <= max(votes) <= 8057
            best = votes.index(max(votes))
            assert profile["strengths"] == grid[best % len(grid)] and profile["raw"] == (best >= len(grid))
        scores = {k: max(v["votes"]) for k, v in profiles.items()}
        assert result["selected"] == max(("network", *keys), key=scores.get)
        tested = result["tested"]
        assert tested == max(keys, key=scores.get)
        fixed, local = result["fixed"], result["local"]
        assert fixed.keys() == {"ichkil", *keys} and local.keys() == {"network", "reference"}
        assert result["works"].keys() == previous["reports"].keys()
        for pair in (*fixed.values(), *local.values()):
            check_report_errors(pair)
            assert pair["works"].keys() == previous["reports"].keys()
        for book, split in previous["reports"].items():
            fits = result["works"][book]
            assert fits["network"] == before["local"][book]
            assert fits[tested]["labeled"] == split["labeled"] and fits[tested]["reports"] == split["fit"]
            assert fits[tested]["strengths"] in grid and len(bytes.fromhex(fits[tested]["sha256"])) == 32
            panel = split["panel"]
            frozen = before["frozen"][panel]["raw"]["works"][book]
            calibrated = before["panels"][panel]["reference_to_edited"]["works"][book]
            for key, pair in fixed.items():
                work = pair["works"][book]
                assert work["reports"] == split["fit"]+split["test"]
                assert work["previous"] == frozen["previous" if key == "ichkil" else "standalone"]
            assert fixed["ichkil"]["works"][book]["standalone"] == fixed[tested]["works"][book]["standalone"]
            for key, pair in local.items():
                work = pair["works"][book]
                assert work["reports"] == split["test"]
                assert work["previous"] == calibrated["previous" if key == "reference" else "standalone"]
            assert local["network"]["works"][book]["standalone"] == local["reference"]["works"][book]["standalone"]


def check_sequence():
    root = "standalone/sequence/"
    earlier = "standalone/expanded/"

    def digest(path):
        return hashlib.sha256((ROOT/(path+".json")).read_bytes()).hexdigest()

    previous = load(earlier+"expanded-eval")
    manifest = load(earlier+"expanded-data")
    result = load(root+"sequence-eval")
    assert result["prior"] == digest(earlier+"expanded-eval") and result["grid"] == previous["grid"]
    counts = Counter({k: v["scored"] for k, v in manifest["works"].items() if v["role"] == "training"})
    for key, value in load("standalone/spans/sources").items():
        if "scored" in value:
            counts[value.get("role", key)] += value["scored"]
    assert sum(counts.values()) == 3118491
    fits = {}
    votes = {}
    params = (32768*(32+24)+2*320*(128+80+2+160+80+2)+128*(160+1+72)+15*129)
    for key, file in (("full", "sequence-fit"), ("balanced", "balanced-fit")):
        fit = fits[key] = load(root+file)
        assert result["fits"][key] == digest(root+file)
        assert fit["seed"] == 311201 and fit["split"] == digest(earlier+"expanded-data")
        assert fit["sources"] == counts and fit["letters"] == 12070847
        assert fit["parameters"] == params and fit["bytes"] == 12+4*params
        assert len(bytes.fromhex(fit["sha256"])) == 32
        assert len(fit["history"]) == 9
        if key == "balanced":
            assert fit["sampling_scale"] == 320
        for epoch in fit["history"]:
            assert 0 <= epoch["exact"] <= epoch["placement"] <= epoch["words"] == 8057
            if key == "balanced":
                assert 0 < epoch["training_words"] < sum(counts.values())
        exact = [e["exact"] for e in fit["history"]]
        assert fit["epoch"] == exact.index(max(exact))+1
        votes[key] = max(exact)
    assert votes == result["votes"] and result["chosen"] == max(votes, key=votes.get)
    chosen = fits[result["chosen"]]
    nets = result["networks"]
    assert nets.keys() == {"sequence", "combined"}
    assert nets["sequence"]["sha256"] == chosen["sha256"] and nets["sequence"]["bytes"] == chosen["bytes"]
    ref = previous["networks"]["average"]
    assert nets["combined"]["bytes"] == chosen["bytes"]+ref["bytes"]-12
    for net in nets.values():
        assert net["probe"].keys() == ref["probe"].keys() and len(bytes.fromhex(net["sha256"])) == 32
        for panel, probe in net["probe"].items():
            assert probe["letters"] == ref["probe"][panel]["letters"] and 0 <= probe["max_error"] < .0005
    grid = [[p, c] for p in result["grid"] for c in result["grid"]]
    assert result["models"].keys() == previous["models"].keys()
    for name, run in result["models"].items():
        old = previous["models"][name]
        assert old["selected"] == old["tested"] == "average"
        assert run["profiles"]["network"] == old["profiles"]["average"]
        scores = {}
        for key in ("network", "sequence", "combined"):
            profile = run["profiles"][key]
            assert profile["labeled"] == 8057 and profile["reports"] == 200
            votes = profile["votes"]
            assert len(votes) == 2*len(grid) and 0 <= min(votes) <= max(votes) <= 8057
            best = votes.index(max(votes))
            assert profile["strengths"] == grid[best % len(grid)] and profile["raw"] == (best >= len(grid))
            scores[key] = max(votes)
        assert run["selected"] == max(scores, key=scores.get)
        tested = run["tested"]
        assert tested == max(("sequence", "combined"), key=scores.get)
        assert run["works"].keys() == old["works"].keys()
        for book, profiles in run["works"].items():
            assert profiles["network"] == old["works"][book]["average"]
            assert profiles[tested]["strengths"] in grid
            for field in ("reports", "labeled"):
                assert profiles[tested][field] == profiles["network"][field]
        for mode, reference in (("fixed", "ichkil"), ("local", "reference")):
            pairs = run[mode]
            assert pairs.keys() == ({"sequence", "combined", reference} if mode == "fixed" else {"network", reference})
            for key, pair in pairs.items():
                check_report_errors(pair)
                assert pair["works"].keys() == run["works"].keys()
                for book, work in pair["works"].items():
                    prior = old[mode][reference]["works"][book]
                    assert work["reports"] == prior["reports"]
                    assert work["previous"] == prior["previous" if key == reference else "standalone"]
                    if key == reference:
                        candidate = tested if mode == "fixed" else "network"
                        assert work["standalone"] == pairs[candidate]["works"][book]["standalone"]


def check_endings():
    root = "standalone/"
    prior = load(root+"sequence/sequence-eval")
    run = load(root+"sequence/endings")
    for field, path in (("prior", "sequence/sequence-eval"), ("cache", "transfer/joint-cache")):
        assert run[field] == hashlib.sha256((ROOT/(root+path+".json")).read_bytes()).hexdigest()
    assert run["grid"] == prior["grid"] and run["endings"] == run["grid"]+[3., 4.]
    assert run["models"].keys() == prior["models"].keys()
    pairs = [[p, c] for p in run["grid"] for c in run["grid"]]
    endings = [[p, c] for p in run["endings"] for c in run["endings"]]
    for name, result in run["models"].items():
        old = prior["models"][name]
        fitted = result["profile"]
        pooled = old["profiles"]["combined"]
        assert result["works"].keys() == old["works"].keys()
        for book, split in [(None, fitted), *result["works"].items()]:
            before = pooled if book is None else old["works"][book]["combined"]
            for field in ("reports", "labeled", "raw"):
                assert split[field] == before[field]
            assert split["inner"] in pairs and split["final"] in endings
            assert len(bytes.fromhex(split["sha256"])) == 32 and split["bytes"] > 0
            assert split["edits"] >= 0
        assert len(bytes.fromhex(fitted["fixed_sha256"])) == 32
        score = max(pooled["votes"])
        for stage, choices, field in (("ending_votes", endings, "final"), ("inner_votes", pairs, "inner")):
            votes = fitted[stage]
            assert len(votes) == len(choices) and 0 <= min(votes) <= max(votes) <= fitted["labeled"]
            incumbent = pooled["strengths"]
            assert votes[choices.index(incumbent)] == score
            want = choices[votes.index(max(votes))] if max(votes) > score else incumbent
            assert fitted[field] == want
            score = max(votes)
        for mode, reference in (("fixed", "ichkil"), ("local", "reference")):
            comparisons = result[mode]
            assert comparisons.keys() == {"original", "ichkil"}
            for key, pair in comparisons.items():
                check_report_errors(pair)
                assert pair["works"].keys() == result["works"].keys()
                for book, data in pair["works"].items():
                    baseline = old[mode][reference]["works"][book]
                    assert data["reports"] == baseline["reports"]
                    assert data["previous"] == baseline["previous" if key == "ichkil" else "standalone"]
                    assert data["standalone"] == comparisons["original"]["works"][book]["standalone"]


def check_source_gru():
    root = "standalone/"
    fit = load(root+"sequence/gru-fit")
    result = load(root+"sequence/gru-eval")
    previous = load(root+"sequence/sequence-eval")
    for key, file in (("fit", "sequence/gru-fit"), ("prior", "sequence/sequence-eval"),
                      ("cache", "transfer/joint-cache")):
        assert result[key] == hashlib.sha256((ROOT/(root+file+".json")).read_bytes()).hexdigest()
    assert fit["split"] == load(root+"sequence/sequence-fit")["split"]
    assert fit["sources"] == [83215, 317726, 1865525, 852025]
    assert fit["seed"] == 301236 and fit["parameters"] == 5273487
    initial = load(root+"sequence/gru-initial")
    assert len(initial["history"]) == 10 and fit["history"][:10] == initial["history"]
    assert fit["specialization"]["words"] == fit["sources"][-1]
    assert fit["specialization"]["initial"] == hashlib.sha256(
        (ROOT/(root+"sequence/gru-initial.json")).read_bytes()).hexdigest()
    first = [e["exact"] for e in initial["history"]]
    assert fit["specialization"]["selected"] == initial["selected"] == first.index(max(first))+1
    assert len(fit["history"]) == 14 and len(bytes.fromhex(fit["probe"])) == 32
    scores = []
    for epoch in fit["history"]:
        assert 0 <= epoch["exact"] <= epoch["words"] == 8057
        assert 0 <= epoch["placement_wrong"] <= epoch["letters_wrong"]
        scores.append(epoch["exact"])
    assert fit["selected"] == scores.index(max(scores))+1
    assert 0 < fit["q8_0"]["bytes"] < fit["f32"]["bytes"]
    for fmt in ("f32", "q8_0"):
        assert len(bytes.fromhex(fit[fmt]["sha256"])) == 32
        assert result["probe"][fmt]["letters"] == 1024
        assert 0 <= result["raw_exact"][fmt] <= 8057
    for probe in (*result["probe"].values(), result["quantization"]):
        assert 0 <= probe["mean_abs"] <= probe["max_abs"]
        assert 0 <= probe["changed"] <= probe["letters"]
    assert result["probe"]["f32"]["max_abs"] < .002
    assert result["quantization"]["letters"] == previous["networks"]["combined"]["probe"]["calibration"]["letters"]
    grid = [[p, c] for p in previous["grid"] for c in previous["grid"]]
    for key in ("pair_profile", "profile"):
        fixed = result[key]
        assert fixed["labeled"] == 8057 and fixed["reports"] == 200
        votes = fixed["votes"]
        assert len(votes) == 2*len(grid) and 0 <= min(votes) <= max(votes) <= 8057
        best = votes.index(max(votes))
        assert fixed["strengths"] == grid[best % len(grid)] and fixed["raw"] == (best >= len(grid))
    votes = result["profile"]["votes"]
    if fit["selected"] <= 10:
        for key in ("probe", "f32", "q8_0"):
            assert fit[key] == initial[key]
    assert result["raw_exact"]["f32"] == max(scores)
    assert votes[len(grid)] == result["raw_exact"]["q8_0"]
    assert result["single_raw"] == (votes[len(grid)] > votes[0])
    base = load(root+"transfer/joint-auto")["models"]["independent"]["frozen"]
    singles = {book: v["previous"] for panel in base.values() for book, v in panel["base"]["works"].items()}
    prior = previous["models"]["independent"]
    for works in (result["works"], result["pair_works"]):
        assert works.keys() == prior["works"].keys()
        for book, local in works.items():
            assert local["strengths"] in grid and len(bytes.fromhex(local["sha256"])) == 32
            for field in ("labeled", "reports"):
                assert local[field] == prior["works"][book]["combined"][field]
    for mode, reference in (("fixed", "ichkil"), ("local", "reference")):
        cases = {"previous_to_joint", "ichkil_to_joint", "previous_to_pair", "ichkil_to_pair", "joint_to_pair"}
        if mode == "fixed":
            cases.update(("base_to_single", "previous_to_single", "ichkil_to_single", "single_to_joint"))
        assert result[mode].keys() == cases
        seen = {}
        for case, pair in result[mode].items():
            check_report_errors(pair)
            assert pair["works"].keys() == result["works"].keys()
            a, b = case.split("_to_")
            for book, work in pair["works"].items():
                before = prior[mode][reference]["works"][book]
                assert work["reports"] == before["reports"]
                if a == "base":
                    assert work["previous"] == singles[book]
                elif a in ("previous", "ichkil"):
                    assert work["previous"] == before["previous" if a == "ichkil" else "standalone"]
                for key, field in ((a, "previous"), (b, "standalone")):
                    assert seen.setdefault((book, key), work[field]) == work[field]


def check_calibration():
    root = "standalone/sequence/"
    result = load(root+"calibration")
    cache = load(root+"pair-cache")
    gru = load(root+"gru-eval")
    endings = load(root+"endings")
    sequence = load(root+"sequence-eval")
    for field, name in (("cache", "pair-cache"), ("previous", "gru-eval"), ("endings", "endings")):
        assert result[field] == hashlib.sha256((ROOT/(root+name+".json")).read_bytes()).hexdigest()
    assert cache["cache"] == gru["cache"] == endings["cache"]
    assert cache["model"] == load(root+"gru-fit")["q8_0"]["sha256"]
    assert cache["context"] == sequence["networks"]["combined"]["sha256"]
    assert cache["panels"].keys() == load("standalone/transfer/joint-cache")["panels"].keys()
    for panel in cache["panels"].values():
        assert panel.keys() == {"gru", "context"}
        assert all(len(value) == 64 and len(bytes.fromhex(value)) == 32 for value in panel.values())

    adapted = endings["models"]["adapted"]
    priors = {
        "independent": (gru, gru["pair_profile"], gru["pair_works"], "previous_to_pair", "ichkil_to_pair"),
        "adapted": (adapted, adapted["profile"], adapted["works"], "original", "ichkil"),
    }
    assert result["models"].keys() == priors.keys()
    for name, model in result["models"].items():
        previous, shared, works, earlier_key, ichkil_key = priors[name]
        assert model.keys() == {"profile", "works", "fixed", "local"}
        assert model["works"].keys() == works.keys()
        for book, split in [(None, model["profile"]), *model["works"].items()]:
            before = shared if book is None else works[book]
            assert split.keys() == {"labeled", "reports", "scales", "full", "choice"}
            for field in ("labeled", "reports"):
                assert type(split[field]) is int and split[field] == before[field]
            assert split["choice"]["weights"] == split["full"]["weights"]
            for kind in ("scales", "full", "choice"):
                profile = split[kind]
                fields = {"sha256", "bytes", "raw", "edits", "weights"}
                assert profile.keys() == (fields | {"votes"} if book is None else fields)
                digest = profile["sha256"]
                assert len(digest) == 64 and len(bytes.fromhex(digest)) == 32
                assert type(profile["bytes"]) is int and profile["bytes"] > 0
                assert type(profile["raw"]) is bool
                assert type(profile["edits"]) is int and 0 <= profile["edits"] <= 100000
                weights = profile["weights"]
                assert len(weights) == 2
                for group in weights:
                    assert len(group) == 2
                    for readers in group:
                        assert len(readers) == 3 and all(0 <= weight <= 3 for weight in readers)
                if book is None:
                    assert profile["edits"] == 0
                    votes = profile["votes"]
                    assert len(votes) == 2
                    assert all(type(vote) is int and 0 <= vote <= split["labeled"] for vote in votes)
                    assert profile["raw"] == (votes[1] > votes[0])

        for mode in ("fixed", "local"):
            comparisons = model[mode]
            assert comparisons.keys() == {"earlier_to_scales", "earlier_to_full", "scales_to_full",
                                          "ichkil_to_scales", "ichkil_to_full", "earlier_to_choice",
                                          "ichkil_to_choice", "scales_to_choice", "full_to_choice"}
            earlier = previous[mode][earlier_key]["works"]
            ichkil = previous[mode][ichkil_key]["works"]
            seen = {}
            for case, pair in comparisons.items():
                check_report_errors(pair)
                assert pair["works"].keys() == works.keys() == earlier.keys() == ichkil.keys()
                source, target = case.split("_to_")
                for book, work in pair["works"].items():
                    assert work["reports"] == earlier[book]["reports"] == ichkil[book]["reports"]
                    before, after = work["previous"], work["standalone"]
                    counts = work["paired"]
                    assert 0 <= counts["corrected"] <= min(after["exact"], before["words"]-before["exact"])
                    assert 0 <= counts["lost"] <= min(before["exact"], after["words"]-after["exact"])
                    if source == "earlier":
                        assert before == earlier[book]["standalone"]
                    elif source == "ichkil":
                        assert before == ichkil[book]["previous"]
                    for key, field in ((source, "previous"), (target, "standalone")):
                        score = work[field], work["errors"][field]
                        assert seen.setdefault((book, key), score) == score


def check_calibration_samples():
    root = "standalone/sequence/"
    prior = load(root+"calibration")
    trial = load(root+"samples")
    assert trial["cache"] == prior["cache"]
    assert trial["works"].keys() == prior["models"]["independent"]["works"].keys()
    samples = ("first", "second", "third", "pooled")
    assert set(trial["samples"]) == set(samples)
    for book, data in trial["works"].items():
        blocks = data["samples"]
        assert set(blocks) == set(samples)
        size = data["reports"]//5
        assert size > 0 and data["scored"] == data["reports"]-3*size
        assert all(blocks[k]["reports"] == size for k in samples[:3])
        for field in ("reports", "labeled"):
            assert sum(blocks[k][field] for k in samples[:3]) == blocks["pooled"][field]
        for name, result in prior["models"].items():
            baseline = result["fixed"]["earlier_to_full"]["works"][book]
            assert baseline["reports"] == data["reports"]
            assert baseline["previous"]["words"] == data["words"]+blocks["pooled"]["labeled"]
            first = result["works"][book]
            assert first["full"]["sha256"] == blocks["first"][name]
            assert first["labeled"] == blocks["first"]["labeled"]
            for block in blocks.values():
                assert block["labeled"] > 0 and len(bytes.fromhex(block[name])) == 32
    for models in trial["samples"].values():
        assert models.keys() == prior["models"].keys()
        for result in models.values():
            check_report_errors(result)
            assert result["works"].keys() == trial["works"].keys()
            for book, report in result["works"].items():
                assert report["previous"] == models["independent"]["works"][book]["previous"]
                assert report["reports"] == trial["works"][book]["scored"]
                assert report["standalone"]["words"] == trial["works"][book]["words"]


def check_reading_votes():
    folder = "standalone/"
    extra = load(folder+"votes/ilam")
    table = load(folder+"votes/table")
    result = load(folder+"votes/votes")
    old = load(folder+"sequence/calibration")
    pair = load(folder+"sequence/pair-cache")
    meta = load(folder+"transfer/joint-cache")
    for field, path in (("prior", "sequence/calibration"), ("table", "votes/table"), ("extra", "votes/ilam")):
        assert result[field] == hashlib.sha256((ROOT/(folder+path+".json")).read_bytes()).hexdigest()
    assert extra["split"] == load(folder+"sequence/gru-fit")["split"]
    assert extra["cache"] == pair["cache"]
    assert extra["registry"] == load(folder+"expanded/expanded-data")["registry"]
    assert extra["models"] == dict(ichkil=meta["ichkil"], gru=pair["model"], network=pair["context"],
                                    independent=meta["independent"]["model"], adapted=meta["adapted"]["model"])
    assert extra["scores"].keys() == extra["models"].keys()
    assert extra["files"].keys() == set(meta["panels"]) | {"fit", "dev", "initial", "reserve", "fresh", "training"}
    for key, panel in meta["panels"].items():
        assert extra["files"][key] == panel["labels"]
    for field in [extra["source"], extra["labels"], table["sha256"], *extra["files"].values(), *extra["scores"].values()]:
        assert len(bytes.fromhex(field)) == 32
    assert extra["screen"] == dict(passages=29, raw_words=4638, rows=28, words=1415, scored=1411)
    assert extra["letters"] == 6001 and extra["matched_keys"] == 56
    assert min(table["bytes"], table["word"], table["pair"]) > 0
    grid = result["grid"]
    assert grid == [0, .125, .25, .5, 1, 2]
    book = "ilam-al-muwaqqiin"
    assert result["models"].keys() == old["models"].keys()
    for name, modes in result["models"].items():
        assert modes.keys() == {"fixed", "local"}
        baseline = old["models"][name]
        for mode, trial in modes.items():
            local = mode == "local"
            variant = "full" if local else "scales"
            assert 0 < trial["tuning"] <= 8057
            assert trial["tuning"] == result["models"]["independent"][mode]["tuning"]
            if not local:
                assert trial["tuning"] == 8057
            count = trial["start"]
            weights = [0]*8
            order = [i for i in range(8) if local or i%4 != 3]
            for j, step in zip(order, trial["search"], strict=True):
                votes = step["votes"]
                assert step["index"] == j and len(votes) == len(grid) and votes[0] == count
                assert 0 <= min(votes) <= max(votes) <= trial["tuning"]
                count = max(votes)
                weights[j] = grid[votes.index(count)]
            assert count == trial["selected"] and weights == trial["weights"]
            assert trial["works"].keys() == set(baseline["works"]) | {book}
            for key, stats in trial["works"].items():
                assert 0 <= stats["changed"] <= stats["letters"]
                assert 0 <= stats["mean_error"] <= stats["max_error"] <= .0001
                for field in ("profile", "stack"):
                    assert len(bytes.fromhex(stats[field])) == 32
                if key == book and local:
                    assert stats["reports"] == 5
                else:
                    ref = baseline["works"][key] if local else baseline["profile"]
                    assert stats["stack"] == ref[variant]["sha256"]
                    assert stats["reports"] == ref["reports"] and stats["labeled"] == ref["labeled"]
            for group in ("eight", "extra"):
                comparisons = trial[group]
                assert comparisons.keys() == {"before", "ichkil", "training"}
                for tag, pair_result in comparisons.items():
                    check_report_errors(pair_result)
                    assert pair_result["works"].keys() == ({book} if group == "extra" else set(baseline["works"]))
                    for key, item in pair_result["works"].items():
                        assert item["standalone"] == comparisons["before"]["works"][key]["standalone"]
                        if group == "extra":
                            assert item["reports"] == (23 if local else 28)
                            assert item["previous"]["words"] == 1411-(trial["works"][key]["labeled"] if local else 0)
                            if tag == "ichkil":
                                assert item["previous"] == result["models"]["independent"][mode][group][tag]["works"][key]["previous"]
                        else:
                            earlier = baseline[mode]["ichkil_to_"+variant]["works"][key]
                            assert item["reports"] == earlier["reports"]
                            if tag in ("before", "ichkil"):
                                assert item["previous"] == earlier["previous" if tag == "ichkil" else "standalone"]

    prior_samples = load(folder+"sequence/samples")
    samples = load(folder+"votes/vote-samples")
    for field, path in (("prior", "sequence/samples"), ("votes", "votes/votes")):
        assert samples[field] == hashlib.sha256((ROOT/(folder+path+".json")).read_bytes()).hexdigest()
    assert samples["changes"].keys() == prior_samples["samples"].keys()
    for block, comparisons in samples["changes"].items():
        assert comparisons.keys() == result["models"].keys()
        for name, pairings in comparisons.items():
            previous = prior_samples["samples"][block][name]
            assert pairings.keys() == {name, "ichkil"}
            for tag, data in pairings.items():
                check_report_errors(data)
                assert data["works"].keys() == previous["works"].keys()
                for key, row in data["works"].items():
                    ref = previous["works"][key]
                    assert row["reports"] == ref["reports"]
                    assert row["previous"] == ref["previous" if tag == "ichkil" else "standalone"]
                    assert row["standalone"] == pairings[name]["works"][key]["standalone"]
                    assert row["errors"]["standalone"] == pairings[name]["works"][key]["errors"]["standalone"]


def check_gru_edition():
    root = "standalone/"
    fit = load(root+"embeddings/embeddings")
    result = load(root+"embeddings/edition-eval")
    package = load(root+"embeddings/edition-pack")
    previous = load(root+"votes/votes")
    original = load(root+"sequence/gru-eval")
    trained = load(root+"sequence/gru-fit")

    def sha(file):
        return hashlib.sha256((ROOT/(root+file+".json")).read_bytes()).hexdigest()

    assert fit["fit"] == sha("sequence/gru-fit") and fit["cache"] == sha("transfer/joint-cache")
    assert len(bytes.fromhex(fit["checkpoint"])) == 32
    assert fit["extra"] == previous["extra"] == sha("votes/ilam")
    assert result["prior"] == sha("votes/votes")
    assert result["embeddings"] == package["embeddings"] == sha("embeddings/embeddings")
    assert package["base"] == trained["q8_0"]["sha256"]
    book = "ilam-al-muwaqqiin"
    assert package["editions"].keys() == {"fixed", book}
    for key, data in package["editions"].items():
        assert data["model"] == fit["editions"][key]["model"]
        assert data["bytes"] == 104 + 384*4*38
    books = set(previous["models"]["independent"]["local"]["works"])
    assert fit["editions"].keys() == books | {"fixed"}
    for key, data in fit["editions"].items():
        fixed = key == "fixed"
        prior = previous["models"]["independent"]["fixed" if fixed else "local"]["works"][book if fixed else key]
        assert data["words"] == prior["labeled"] and data["reports"] == prior["reports"]
        assert data["dimension"] == 384 and data["steps"] == len(data["loss"]) == 12
        assert data["seed"] == 311247 and all(0 < x < 100 for x in data["loss"])
        assert data["letters"] >= data["words"] and 0 < data["windows"] <= data["letters"]
        assert 0 < data["source_norm"] < 100 and 0 < data["letter_norm"] < 100
        assert 0 < data["changed_rows"] <= 38
        assert data["scores"].keys() == (books | {"calibration"} if fixed else {key})
        assert data["bytes"] == trained["q8_0"]["bytes"] and data["model"] != package["base"]
        for value in (data["model"], *data["scores"].values()):
            assert len(bytes.fromhex(value)) == 32
        for kind in ("f32", "q8"):
            probe = data[kind]
            assert probe["letters"] == 1024 and 0 <= probe["changed"] <= 1024
            assert 0 <= probe["mean_abs"] <= probe["max_abs"] < (.002 if kind == "f32" else 2)
    assert result["modes"].keys() == {"fixed", "local"}
    names = {"independent", "adapted"}
    for mode, trial in result["modes"].items():
        assert trial["profiles"].keys() == books
        for key, values in trial["profiles"].items():
            assert values.keys() == names
            for name, pair in values.items():
                assert pair["frozen"] == previous["models"][name][mode]["works"][key]["stack"]
                assert len(bytes.fromhex(pair["refit"])) == 32
        for group in ("eight", "extra"):
            variants = trial[group]
            assert variants.keys() == {"single_after"} | {n+"_"+v for n in names for v in ("frozen", "refit")}
            for label, comparisons in variants.items():
                name = label.split("_")[0]
                earlier = previous["models"]["adapted" if name == "adapted" else "independent"][mode][group]
                assert comparisons.keys() == {"ichkil", "before"}
                for tag, pair in comparisons.items():
                    check_report_errors(pair)
                    assert pair["works"].keys() == ({book} if group == "extra" else books-{book})
                    for key, item in pair["works"].items():
                        old = earlier["ichkil"]["works"][key]
                        assert item["reports"] == old["reports"]
                        assert item["standalone"] == comparisons["before"]["works"][key]["standalone"]
                        assert item["errors"]["standalone"] == comparisons["before"]["works"][key]["errors"]["standalone"]
                        if tag == "ichkil":
                            assert item["previous"] == old["previous"]
                        elif name == "independent":
                            assert item["previous"] == old["standalone"]
                        elif name == "adapted":
                            assert item["previous"] == earlier["before"]["works"][key]["previous"]
                        elif group == "eight" and mode == "fixed":
                            assert item["previous"] == original["fixed"]["base_to_single"]["works"][key]["standalone"]

    solo = load(root+"embeddings/solo")
    assert solo["prior"] == sha("embeddings/edition-eval")
    assert solo["cache"] == sha("sequence/pair-cache")
    assert solo["profiles"].keys() == books
    for profiles in solo["profiles"].values():
        assert profiles.keys() == {"original", "refit"}
        for entry in profiles.values():
            assert 0 < entry["bytes"] < trained["q8_0"]["bytes"]
            assert len(bytes.fromhex(entry["sha256"])) == 32
    for group in ("eight", "extra"):
        old = result["modes"]["local"][group]["single_after"]
        assert solo[group].keys() == {"original", "frozen", "refit"}
        for variant, pairs in solo[group].items():
            assert pairs.keys() == ({"base", "ichkil"} if variant == "original" else {"original", "tuned", "ichkil"})
            for tag, pair in pairs.items():
                check_report_errors(pair)
                assert pair["works"].keys() == old["ichkil"]["works"].keys()
                for key, row in pair["works"].items():
                    assert row["reports"] == old["ichkil"]["works"][key]["reports"]
                    assert row["standalone"] == pairs["ichkil"]["works"][key]["standalone"]
                    initial = dict(base=old["before"]["works"][key]["previous"],
                                   tuned=old["before"]["works"][key]["standalone"],
                                   ichkil=old["ichkil"]["works"][key]["previous"],
                                   original=solo[group]["original"]["ichkil"]["works"][key]["standalone"])
                    assert row["previous"] == initial[tag]


def check_output_fit():
    root = "standalone/"
    cache = load(root+"output/output-cache")
    result = load(root+"output/output-eval")
    solo = load(root+"embeddings/solo")
    stacks = load(root+"embeddings/edition-eval")["modes"]["local"]
    groups = load(root+"sequence/samples")
    trained = load(root+"sequence/gru-fit")

    def sha(path):
        return hashlib.sha256((ROOT/(root+path+".json")).read_bytes()).hexdigest()

    assert cache["fit"] == sha("sequence/gru-fit") and cache["model"] == trained["q8_0"]["sha256"]
    assert cache["pair"] == sha("sequence/pair-cache") and cache["extra"] == sha("votes/ilam")
    assert result["cache"] == sha("output/output-cache") and result["votes"] == sha("votes/votes")
    assert cache["panels"].keys() == {"calibration", "unseen", "transfer", "additional", "extra"}
    assert sum(p["letters"] for p in cache["panels"].values()) == 119949
    for data in cache["panels"].values():
        assert 0 <= data["mean"] <= data["maximum"] < .001 and data["changed"] == 0
        assert len(bytes.fromhex(data["sha256"])) == 32
    assert result["grid"] == [1024, 256, 64, 16, 4]
    selection = result["selection"]
    assert selection.keys() == {"akhlaq-hamalat-al-quran", "kashf-al-asrar"}
    assert sum(s["words"] for s in selection.values()) == 6231
    assert sum(s["labels"] for s in selection.values()) == 1826
    for s in selection.values():
        assert len(s["counts"]) == len(result["grid"])
        assert all(0 <= n <= s["words"] for n in [s["original"], *s["counts"]])
    totals = [sum(col) for col in zip(*(s["counts"] for s in selection.values()), strict=True)]
    assert result["penalty"] == result["grid"][totals.index(max(totals))]
    book = "ilam-al-muwaqqiin"
    assert result["main"].keys() == {"eight", "extra"}
    assert result["samples"].keys() == groups["samples"].keys()
    for block, trial in {**result["main"], **result["samples"]}.items():
        main = block in result["main"]
        books = {book} if block == "extra" else set(groups["works"])
        assert trial["works"].keys() == books
        for key, info in trial["works"].items():
            assert info["bytes"] == 4+15*193*4 and len(bytes.fromhex(info["correction"])) == 32
            if key == book:
                assert info["reports"] == 5 and info["labels"] == 270
            else:
                sample = groups["works"][key]["samples"]["first" if main else block]
                assert info["reports"] == sample["reports"] and info["labels"] == sample["labeled"]
            if main:
                assert info["size"] == trained["q8_0"]["bytes"] and info["model"] != cache["model"]
                assert len(bytes.fromhex(info["model"])) == 32
                assert 0 <= info["mean"] <= info["maximum"] < .001 and info["changed"] >= 0
            elif block == "first":
                assert info["correction"] == result["main"]["eight"]["works"][key]["correction"]
        pairs = trial["pairs"]
        assert pairs.keys() == {"output", "frozen", "refit"} | ({"independent_after", "adapted_after"} if main else set())
        for variant, tests in pairs.items():
            assert tests.keys() == {"before", "ichkil"}
            for tag, pair in tests.items():
                check_report_errors(pair)
                assert pair["works"].keys() == books
                for key, row in pair["works"].items():
                    assert row["standalone"] == tests["before"]["works"][key]["standalone"]
                    assert row["errors"]["standalone"] == tests["before"]["works"][key]["errors"]["standalone"]
                    if main:
                        control = solo[block]["original"]["ichkil"]["works"][key]
                        if tag == "ichkil":
                            ref = control["previous"]
                        elif variant == "output":
                            ref = solo[block]["original"]["base"]["works"][key]["previous"]
                        elif variant.endswith("_after"):
                            combo = variant.replace("_after", "_frozen")
                            ref = stacks[block][combo]["before"]["works"][key]["previous"]
                        else:
                            ref = control["standalone"]
                        assert row["reports"] == control["reports"] and row["previous"] == ref
                    else:
                        control = groups["samples"][block]["independent"]["works"][key]
                        assert row["reports"] == control["reports"] and row["previous"]["words"] == control["previous"]["words"]
                        if tag == "ichkil":
                            assert row["previous"] == control["previous"]
                        if variant == "refit" and tag == "before":
                            assert row["previous"] == pairs["frozen"]["before"]["works"][key]["previous"]
                        if variant == "output" and tag == "before":
                            assert row["previous"] == result["samples"]["first"]["pairs"]["output"]["before"]["works"][key]["previous"]

    cross = load(root+"output/crossfit")
    assert cross["prior"] == sha("output/output-eval")
    for section in ("main", "samples"):
        assert cross[section].keys() == result[section].keys()
        for block, trial in cross[section].items():
            baseline = result[section][block]
            assert trial["works"].keys() == baseline["works"].keys()
            names = {"solo", "independent", "adapted"} if section == "main" else {"solo"}
            assert trial["pairs"].keys() == names
            for key, record in trial["works"].items():
                prior = baseline["works"][key]
                assert record["profiles"].keys() == names
                for profile in record["profiles"].values():
                    assert len(bytes.fromhex(profile["sha256"])) == 32 and 0 < profile["bytes"] < 100000
                if section == "main":
                    assert 0 <= record["maximum"] < .001
                elif block == "first":
                    assert record["folds"] == cross["main"]["eight"]["works"][key]["folds"]
                folds = record["folds"]
                assert len(folds) == min(3, prior["reports"])
                for i, fold in enumerate(folds):
                    assert fold["held"] == list(range(i, prior["reports"], len(folds)))
                    assert len(bytes.fromhex(fold["correction"])) == 32
                    assert fold["train_words"] + fold["validation_words"] == prior["labels"]
                    assert min(fold["train_words"], fold["validation_words"]) > 0
                assert sum(f["validation_words"] for f in folds) == prior["labels"]
            for name, pairs in trial["pairs"].items():
                assert pairs.keys() == {"ichkil", "before"}
                earlier = baseline["pairs"]["refit" if name == "solo" else name+"_after"]
                for tag, pair in pairs.items():
                    check_report_errors(pair)
                    assert pair["works"].keys() == trial["works"].keys()
                    for key, row in pair["works"].items():
                        ref = earlier[tag]["works"][key]
                        assert row["reports"] == ref["reports"] and row["previous"] == ref["previous"]
                        assert row["standalone"] == pairs["before"]["works"][key]["standalone"]
                        assert row["errors"]["standalone"] == pairs["before"]["works"][key]["errors"]["standalone"]

    live = load(root+"output/cli")
    expected = {}
    for group, trial in cross["main"].items():
        for key, record in trial["works"].items():
            assert key not in expected
            score = trial["pairs"]["adapted"]["before"]["works"][key]["standalone"]
            expected[key] = dict(profile=record["profiles"]["adapted"]["sha256"],
                                 correction=result["main"][group]["works"][key]["correction"],
                                 exact=score["exact"], words=score["words"])
    assert live == expected


def check_two_stage():
    root = "standalone/"
    parent = load(root+"embeddings/embeddings")
    previous = load(root+"embeddings/edition-eval")["modes"]
    old_solo = load(root+"embeddings/solo")
    old_fit = load(root+"output/output-eval")
    size = load(root+"sequence/gru-fit")["q8_0"]["bytes"]

    def sha(path):
        return hashlib.sha256((ROOT/(root+path+".json")).read_bytes()).hexdigest()

    def compare(candidate, prior, source):
        assert candidate["works"].keys() == prior["works"].keys()
        for key, row in candidate["works"].items():
            ref = prior["works"][key]
            assert row["reports"] == ref["reports"] and row["previous"] == ref[source]

    def best(options, rows):
        assert all(len(row) == len(options) for row in rows)
        totals = [sum(col) for col in zip(*rows, strict=True)]
        return totals.index(max(totals)), totals

    fixed = load(root+"dual/fixed-fit")
    assert fixed["embeddings"] == sha("embeddings/embeddings") and fixed["hidden"] == sha("output/output-cache")
    assert fixed["labels"] == parent["editions"]["fixed"]["words"] == 8057
    receipt = load(root+"dual/rebuild")
    assert receipt["recipe"] == sha("dual/fixed-fit")
    assert receipt["reports"] == parent["editions"]["fixed"]["reports"]
    assert receipt["labels"] == fixed["labels"] and len(bytes.fromhex(receipt["sample"])) == 32
    assert fixed["models"]["output"].items() <= receipt.items()
    assert fixed["winner"] == fixed["selected"]["output"]
    drift = fixed["embedding_drift"]
    assert drift["maximum"] >= 0
    assert drift["panels"].keys() == parent["editions"]["fixed"]["scores"].keys()
    for scores in drift["panels"].values():
        assert scores.keys() == {"fresh", "restored"}
        for row in scores.values():
            assert min(row["maximum"], row["changed"], row["lines"]) >= 0
        assert scores["restored"]["maximum"] <= .001 and scores["restored"]["lines"] == 0
    assert fixed["models"]["embedding"]["sha256"] == parent["editions"]["fixed"]["model"]
    assert fixed["models"]["original"]["sha256"] == load(root+"output/output-cache")["model"]
    options = fixed["options"]
    assert options == [[False, 0, 0], [True, 0, 0]] + [
        [e, p, m] for e in (False, True) for p in (1024, 256, 64, 16, 4) for m in (.5, 1)]
    assert fixed["selection"].keys() == old_fit["selection"].keys()
    for key, row in fixed["selection"].items():
        assert row["train"] != key and row["labels"] == fixed["selection"][row["train"]]["words"]
        assert row["words"] == sum(old_fit["selection"][key][k] for k in ("labels", "words"))
        assert all(0 <= v <= row["words"] for v in row["counts"])
    winner, totals = best(options, [v["counts"] for v in fixed["selection"].values()])
    assert fixed["winner"] == winner and fixed["selected"]["original"] == 0 and fixed["selected"]["embedding"] == 1
    assert fixed["selected"].keys() == fixed["models"].keys() == {"original", "embedding", "output", "dual"}
    for kind, record in fixed["models"].items():
        assert record["bytes"] == size and len(bytes.fromhex(record["sha256"])) == 32
        if kind in ("output", "dual"):
            ids = [i for i, (emb, penalty, _) in enumerate(options) if emb == (kind == "dual") and penalty]
            assert fixed["selected"][kind] == max(ids, key=totals.__getitem__)
            assert len(bytes.fromhex(record["correction"])) == 32
    assert fixed["results"].keys() == {"eight", "extra"}
    for group, models in fixed["results"].items():
        assert models.keys() == {"output", "dual"}
        prior = previous["fixed"][group]["single_after"]
        for tests in models.values():
            assert tests.keys() == {"original", "embedding", "ichkil"}
            for tag, pair in tests.items():
                check_report_errors(pair)
                compare(pair, prior["ichkil" if tag == "ichkil" else "before"],
                        "standalone" if tag == "embedding" else "previous")
                for key, row in pair["works"].items():
                    assert row["standalone"] == tests["original"]["works"][key]["standalone"]

    cache = load(root+"dual/dual-cache")
    recipe = load(root+"dual/dual-recipe")
    results = load(root+"dual/dual-eval")
    assert cache["embeddings"] == sha("embeddings/embeddings") and cache["pair"] == sha("sequence/pair-cache")
    assert recipe["cache"] == sha("dual/dual-cache") and results["recipe"] == sha("dual/dual-recipe")
    assert results["retrain"]["max_parameter_difference"] >= 0
    for mode in ("alone", "profile"):
        fresh = results["retrain"][mode]
        assert type(fresh["same_profile"]) is bool and type(fresh["same_correction"]) is bool
        assert 0 <= fresh["exact"] <= 1141 and 0 <= fresh["changed_lines"] <= 23
        if not fresh["changed_lines"]:
            assert fresh["exact"] == results["main"]["extra"]["pairs"][mode]["embedding"]["total"]["standalone"]["exact"]
    assert results["hidden"] == sha("output/output-cache")
    assert recipe["inputs"] == {"gru.pt": parent["checkpoint"], "gru-fit.json": parent["fit"]}
    assert recipe["grid"] == [[0, 0]]+[[p, m] for p in (256, 64, 16, 4, 2, 1) for m in (.5, 1)]
    assert recipe["selection"].keys() == old_fit["selection"].keys()
    assert recipe["selected"].keys() == {"alone", "profile"}
    for mode, choice in recipe["selected"].items():
        rows = []
        for key, row in recipe["selection"].items():
            assert row["words"] == old_fit["selection"][key]["words"]
            assert all(0 <= x <= row["words"] for x in row["counts"][mode])
            rows.append(row["counts"][mode])
        winner, _ = best(recipe["grid"], rows)
        assert choice == recipe["grid"][winner]
    assert cache["blocks"].keys() == {"main", "second", "third", "pooled"}
    for block, trials in cache["blocks"].items():
        expected = set(old_fit["main"]["eight"]["works"])
        if block == "main":
            expected.update(old_fit["selection"])
            expected.update(old_fit["main"]["extra"]["works"])
        assert trials.keys() == expected
        for key, item in trials.items():
            n = cache["blocks"]["main"][key]["stop"]
            a, b = {"main": (0, 1), "second": (1, 2), "third": (2, 3), "pooled": (0, 3)}[block]
            assert n > 0 and (item["start"], item["stop"]) == (n*a, n*b)
            assert len(bytes.fromhex(item["sha256"])) == 32 and 0 <= item["maximum"] < .001
            assert 0 <= item["changed"] <= item["positions"]
            if block == "main":
                assert len(bytes.fromhex(item["checkpoint"])) == 32
                prior = old_fit["selection"].get(key) or parent["editions"][key]
                assert item["labels"] == (prior["labels"] if key in old_fit["selection"] else prior["words"])
            else:
                assert item["labels"] == old_fit["samples"][block]["works"][key]["labels"]
    assert sum(v["positions"] for v in cache["blocks"]["main"].values()) == 119949
    for section in ("main", "samples"):
        assert results[section].keys() == old_fit[section].keys()
        for group, report in results[section].items():
            prior = old_fit[section][group]
            assert report["works"].keys() == prior["works"].keys()
            assert report["pairs"].keys() == {"alone", "profile"}
            for key, trial in report["works"].items():
                n = cache["blocks"]["main"][key]["stop"]
                assert trial["start"] == n*(1 if section == "main" else 3)
                assert trial["reports"] == prior["pairs"]["output"]["before"]["works"][key]["reports"]
                assert trial["models"].keys() == {"alone", "profile"}
                for mode, data in trial["models"].items():
                    if recipe["selected"][mode][0]:
                        assert len(bytes.fromhex(data["correction"])) == 32
                    else:
                        assert data["correction"] is None
                    if mode == "profile":
                        assert len(bytes.fromhex(data["profile"])) == 32
                    if section == "main":
                        assert data["bytes"] == size and 0 <= data["maximum"] < .001 and data["changed"] >= 0
                        if group == "extra":
                            assert data["live"]
                    elif group == "first":
                        assert data["correction"] == results["main"]["eight"]["works"][key]["models"][mode]["correction"]
            for mode, tests in report["pairs"].items():
                assert tests.keys() == ({"embedding", "ichkil", "output"} if mode == "alone" else {"embedding", "ichkil"})
                for tag, pair in tests.items():
                    check_report_errors(pair)
                    assert pair["works"].keys() == report["works"].keys()
                    for key, row in pair["works"].items():
                        assert row["standalone"] == tests["embedding"]["works"][key]["standalone"]
                    if tag == "ichkil":
                        compare(pair, prior["pairs"]["output"]["ichkil"], "previous")
                    elif tag == "output":
                        compare(pair, prior["pairs"]["output"]["before"], "standalone")
                    elif section == "main":
                        ref = (old_solo[group]["refit"]["tuned"] if mode == "profile"
                               else previous["local"][group]["single_after"]["before"])
                        compare(pair, ref, "standalone")


def check_edit_gate():
    root = "standalone/attention/"
    for compact in (False, True):
        previous = load(root+("compact-patterns" if compact else "beam-patterns"))
        run = load(root+("compact-gate" if compact else "full-gate"))
        assert run["compact"] == compact and run["model"] == previous["model"]
        assert run["previous"] == previous["sha256"]
        assert run["bytes"] == previous["bytes"]+100 and len(bytes.fromhex(run["sha256"])) == 32
        sel = run["selection"]
        assert sel["policies"] == ["accept", "margin-0.125", "margin-0.25", "margin-0.5",
                                   "margin-1.0", "margin-2.0", "logistic-0.4", "logistic-0.5", "logistic-0.6"]
        assert len(sel["folds"]) == len(sel["training"]) == 5
        assert all(len(row) == len(sel["policies"]) and min(row) >= 0 for row in sel["folds"])
        assert min(sel["training"]) > 0 and sel["refit"] > 0
        assert len(sel["weights"]) == 12 and all(-100 <= v <= 100 for v in sel["weights"])
        totals = [sum(col) for col in zip(*sel["folds"])]
        assert sel["selected"] == sel["policies"][totals.index(max(totals))]
        assert sel["tested"] == ("logistic-0.5" if sel["selected"] == "accept" else sel["selected"])
        if compact:
            assert totals[0] == previous["panels"]["dev"]["total"]["standalone"]["exact"]
        else:
            selection = previous["selection"]
            i, j = (selection["grid"].index(v) for v in selection["strengths"])
            votes = selection["folds"]
            assert [v[0] for v in sel["folds"]] == [
                a[i]+b[j] for a, b in zip(votes["unsupported"], votes["supported"])]
        for field in ("parent", "panels", "groups", "probe"):
            assert run[field].keys() == previous["panels"].keys()
        for panel, report in run["panels"].items():
            old = previous["panels"][panel]
            parent = run["parent"][panel]
            check_report_errors(report)
            check_report_errors(parent)
            assert report["works"].keys() == parent["works"].keys() == old["works"].keys()
            for book, data in report["works"].items():
                baseline = old["works"][book]
                relative = parent["works"][book]
                assert data["reports"] == relative["reports"] == baseline["reports"]
                assert data["previous"] == baseline["standalone"]
                assert relative["previous"] == baseline["previous"]
                assert relative["standalone"] == data["standalone"]
            groups = run["groups"][panel]
            assert set(groups) == {"unsupported", "supported"}
            for group in groups.values():
                c = Counter(group)
                assert 0 <= c["protected"] <= c["lost"] and 0 <= c["forgone"] <= c["corrected"]
                assert c["protected"]+c["forgone"] <= c["rejected"] <= c["changes"] <= c["words"]
            total = sum((Counter(group) for group in groups.values()), Counter())
            assert total["words"] == old["total"]["previous"]["words"]
            for key, a, b in (("corrected", "forgone", "protected"), ("lost", "protected", "forgone"),
                              ("changed", "rejected", "rejected")):
                n = total["changes" if key == "changed" else key]
                assert n == old["total"]["paired"].get(key, 0)
                assert n-total[a] == parent["total"]["paired"].get(key, 0)
                assert total[b] == report["total"]["paired"].get(key, 0)
            probe = run["probe"][panel]
            assert probe["words"] >= total["words"] and probe["edits"] >= total["changes"]
            assert 0 <= probe["scores"] < 1e-8 and 0 <= probe["features"] < 1e-8


def check_joint_patterns():
    root = "standalone/attention/"
    previous = load(root+"beam-patterns")
    run = load(root+"joint-patterns")
    assert run["model"] == previous["model"] and run["previous"] == previous["sha256"]
    assert run["ichkil"] == previous["ichkil"] and run["bytes"] == previous["bytes"]
    assert len(bytes.fromhex(run["sha256"])) == 32
    sel = run["selection"]
    assert sel["grid"] == [0, .25, .5, .75, 1]
    assert len(sel["folds"]) == 5
    for fold in sel["folds"]:
        assert len(fold) == len(sel["grid"])
        assert len({v["words"] for v in fold}) == 1
        assert all(v["words"] > 0 and v["exact"] >= 0 and 0 <= v["log_loss"] < 1000 for v in fold)
    default = load(root+"full-gate")["selection"]["folds"]
    assert [row[0]["exact"] for row in sel["folds"]] == [row[0] for row in default]
    totals = [sum(v["exact"] for v in fold) for fold in zip(*sel["folds"])]
    assert sel["selected"] == sel["grid"][totals.index(max(totals))]
    t = sel["tested"]
    assert t == (sel["selected"] or 1)
    for name in ("prior", "joint", "exported"):
        assert len(sel[name]) == 52 and all(-100 <= v <= 100 for v in sel[name])
        assert all(0 <= v <= 4 for v in sel[name][-3:])
    assert sel["prior"][-2:] == previous["tested_strengths"]
    assert sel["prior"][-3] == load(root+"beam-context")["tested_strength"]
    for a, b, c in zip(sel["prior"], sel["joint"], sel["exported"]):
        assert abs((1-t)*a+t*b-c) < 1e-10
    for key in ("panels", "reference", "likelihood", "groups"):
        assert run[key].keys() == previous["panels"].keys()
    for panel, report in run["panels"].items():
        ref = run["reference"][panel]
        check_report_errors(report)
        check_report_errors(ref)
        groups = run["groups"][panel]
        assert set(groups) == {"unsupported", "supported"}
        for k in ("corrected", "lost"):
            assert sum(v[k] for v in groups.values()) == report["total"]["paired"].get(k, 0)
        old, new = run["likelihood"][panel]
        assert 0 < old["words"] == new["words"] <= report["total"]["standalone"]["words"]
        if panel == "dev":
            assert old["words"] == sum(fold[0]["words"] for fold in sel["folds"])
        for metrics, field in ((old, "previous"), (new, "standalone")):
            assert metrics["exact"] == report["total"][field]["exact"] and 0 <= metrics["log_loss"] < 1000
        assert report["works"].keys() == ref["works"].keys() == previous["panels"][panel]["works"].keys()
        for book, data in report["works"].items():
            before = previous["panels"][panel]["works"][book]
            direct = ref["works"][book]
            assert data["previous"] == before["standalone"]
            assert data["reports"] == before["reports"] == direct["reports"]
            assert direct["standalone"] == data["standalone"]
            assert direct["previous"] == previous["reference"][panel]["works"][book]["previous"]


def check_attention_cpu():
    root = "standalone/attention/"
    repeats = load(root+"cpu")
    assert set(repeats) == {"joint", "placement"}
    raw = load("standalone/recurrent/compact")["scratch"]
    pairs = load(root+"attention-native")["panels"]
    for name, result in repeats.items():
        train, native = result["train"], result["native"]
        prior = load(root+name)
        for key in ("source", "pilot", "windows", "objective", "joint", "parameters", "trainable", "counts"):
            assert train[key] == prior[key]
        assert train.get("placement") == prior.get("placement")
        history = train["history"]
        assert [r["epoch"] for r in history] == list(range(6))
        assert train["selected"] == max(range(1, len(history)), key=lambda i: history[i]["single"])
        check_precision(train, native)
        check_attention_panels(native, raw, True)
        assert result["pair"].keys() == pairs.keys()
        for panel, results in result["pair"].items():
            check_attention_totals(results)
            before = pairs[panel]["works"]
            assert before.keys() == results["works"].keys()
            for book, data in results["works"].items():
                assert data["previous"] == before[book]["previous"]
                assert data["reports"] == before[book]["reports"]


def check_final_alif():
    root = "standalone/attention/"
    baseline = load(root+"single-spelling")
    guided = {k: v["placement"] for k, v in baseline.items()}
    mixed = load(root+"comparison")["mixed-pilot"]["panels"]
    for file, model, panels in (("final-alif", "placement", guided), ("mixed-alif", "mixed-pilot", mixed)):
        test = load(root+file)
        assert test["sha256"] == load(root+model)["q8_0"]["sha256"]
        assert test["panels"].keys() == panels.keys()
        for panel, books in test["panels"].items():
            check_alif_books(books, panels[panel]["works"])

    cpu = load(root+"cpu")["placement"]
    test = load(root+"cpu-alif")
    assert test["sha256"] == cpu["train"]["q8_0"]["sha256"]
    assert test["panels"].keys() == cpu["native"]["panels"].keys()
    for panel, books in test["panels"].items():
        check_alif_books(books, cpu["native"]["panels"][panel]["works"], raw=True)


def check_alif_books(books, prior, raw=False):
    assert books.keys() == prior.keys()
    for book, data in books.items():
        c = Counter(data)
        assert c["words"] == prior[book]["standalone"]["words"]
        assert 0 <= c["exact"] <= c["words"]
        if not raw:
            assert c["exact"] == prior[book]["standalone"]["exact"]
        assert 0 <= c["missing"] <= c["eligible"] <= c["words"]
        assert 0 <= c["guarded_changed"] <= c["changed"] <= c["eligible"]
        assert 0 <= c["guarded_corrected"] <= c["corrected"] <= c["missing"]
        assert 0 <= c["guarded_lost"] <= c["lost"] <= c["exact"]
        for prefix in ("", "guarded_"):
            assert c[prefix+"corrected"] + c[prefix+"lost"] <= c[prefix+"changed"]


def check_bare_row():
    test = load("standalone/attention/bare")
    compact = load("standalone/recurrent/compact-check")["files"]
    assert test["source"] == compact["reviser.gguf"]["sha256"]
    assert test["pilot"] == compact["pilot.gguf"]["sha256"]
    fit = test["fit"]
    assert fit["trainable"] == 257 and fit["words"] == 400941
    assert 0 < fit["teacher_bare"] < fit["positions"]
    assert 0 <= fit["disagreement_after"] <= fit["disagreement_before"] < fit["positions"]
    assert test["tensors"] == 17
    assert test["export"]["letters"] == 27873 and test["export"]["max_abs"] < .005
    assert test["export"]["after"] == test["quantization"]["before"]
    assert test["quantization"]["letters"] == 27873
    assert test["q8_0"]["sha256"] != test["source"]
    check_attention_panels(test, load("standalone/recurrent/compact")["scratch"], True)


def check_attention_totals(results):
    for data in results["works"].values():
        before, after, delta = data["previous"], data["standalone"], data["paired"]
        assert before["words"] == after["words"]
        assert after["exact"]-before["exact"] == delta["corrected"]-delta["lost"]
        assert delta["corrected"]+delta["lost"] <= delta["changed"] <= before["words"]
    for field in ("previous", "standalone", "paired"):
        assert sum((Counter(w[field]) for w in results["works"].values()), Counter()) == results["total"][field]


def check_attention_panels(test, baseline, single):
    assert set(test["panels"]) == {"dev", "initial", "reserve", "fresh"}
    for panel, results in test["panels"].items():
        check_attention_totals(results)
        if panel == "dev":
            assert results["total"]["previous"]["exact"] == (6240 if single else 6200)
        else:
            prior = baseline[panel]["works"]
            assert results["works"].keys() == prior.keys()
            for book, data in results["works"].items():
                assert data["previous"] == prior[book]["standalone"]
                assert data["reports"] == prior[book]["reports"]


def check_single_spelling():
    raw = load("standalone/attention/placement-native")["panels"]
    styled = load("standalone/attention/single-spelling")
    assert raw.keys() == styled.keys()
    for panel, comparisons in styled.items():
        assert set(comparisons) == {"original", "placement", "comparison"}
        for variant, results in comparisons.items():
            check_attention_totals(results)
            assert results["works"].keys() == raw[panel]["works"].keys()
            for book, data in results["works"].items():
                baseline = raw[panel]["works"][book]
                assert data["reports"] == baseline["reports"]
                if variant == "comparison":
                    assert data["previous"] == comparisons["original"]["works"][book]["standalone"]
                    assert data["standalone"] == comparisons["placement"]["works"][book]["standalone"]
                else:
                    assert data["previous"] == baseline["previous" if variant == "original" else "standalone"]


def check_attention_pair(name="attention"):
    native = load("standalone/attention/attention-native")["panels"]
    comparison = load("standalone/attention/"+name+"-pair")
    assert set(comparison) == ({"single", "padded"} if name == "attention" else {name})
    for panels in comparison.values():
        assert panels.keys() == native.keys()
        for panel, results in panels.items():
            check_attention_totals(results)
            prior = native[panel]["works"]
            assert results["works"].keys() == prior.keys()
            for book, data in results["works"].items():
                assert data["previous"] == prior[book]["previous"]
                assert data["reports"] == prior[book]["reports"]


def check():
    check_standalone()
    check_vowel_choices()
    check_edition()
    check_compact_speed()
    check_rescore()
    check_stability()
    check_recurrent()
    check_attention("attention")
    check_attention("single")
    check_attention("padded")
    check_attention_pair()
    for name in ("joint", "placement"):
        check_attention(name)
        check_attention_pair(name)
    check_bare_row()
    check_single_spelling()
    check_mixed()
    check_conditional()
    check_average()
    check_context_rank()
    check_context_rank("context-guided")
    check_ichkil_adaptation()
    check_distilled_choices()
    check_word_beam()
    check_word_beam(reader=True)
    check_beam_penalties()
    check_beam_penalties(reader=True)
    check_beam_reference()
    check_beam_context()
    check_beam_patterns()
    check_compact_patterns()
    check_transfer()
    check_joint_letters()
    check_joint_source()
    check_joint_profiles()
    check_joint_profiles(auto=True)
    check_expanded()
    check_sequence()
    check_endings()
    check_source_gru()
    check_calibration()
    check_calibration_samples()
    check_reading_votes()
    check_gru_edition()
    check_output_fit()
    check_two_stage()
    from summarize_joint_profiles import totals
    assert totals(load("standalone/transfer/joint-auto")) == load("standalone/transfer/joint-totals")
    check_edit_gate()
    check_joint_patterns()
    check_final_alif()
    check_attention_cpu()
    check_word_context()
    paired = load("paired")
    total = Counter()
    for book, data in paired["works"].items():
        ids = set()
        counts = Counter()
        for row in data["reports"]:
            assert row["ref"] not in ids, book
            ids.add(row["ref"])
            counts.update({k: v for k, v in row.items() if k != "ref"})
        hits = counts["both"] + counts["pilot_only"] + counts["ichkil_only"]
        assert hits + counts["neither"] == data["pilot"]["words"] == data["ichkil"]["words"]
        assert counts["both"] + counts["pilot_only"] == data["pilot"]["exact"]
        assert counts["both"] + counts["ichkil_only"] == data["ichkil"]["exact"]
        assert hits <= counts["splice"] <= counts["letter_choice"] <= data["pilot"]["words"] - counts["same_wrong"]
        total.update(counts)
    assert total == paired["total"]
    for name in ("metrics", "marks64", "nolex64", "marks224"):
        record = load(name)
        assert sum((Counter(v) for v in record["works"].values()), Counter()) == record["total"]
        assert record["total"]["words"] == 6388
        hits = [e["exact"] for e in record["history"]]
        assert hits.index(max(hits)) + 1 == record["selected_epoch"]
    for report, reference in [("quantized", "metrics"), ("quantized224", "marks224")]:
        native = load(report)
        assert native["changes"] == 0 and native["scores"] == load(reference)["total"]
        for trial in native["compressed"].values():
            assert trial["scores"]["words"] == 6388
            assert abs(trial["scores"]["exact"] - native["scores"]["exact"]) <= trial["words_changed"]
    initial, reserve, routed = map(load, ("confidence", "reserve", "routed"))
    assert initial["weights"] == reserve["weights"] and len(initial["weights"]) == 15
    assert reserve["reports"] == routed["reports"] == 259
    for report in initial, reserve:
        assert report["works"].keys() == paired["works"].keys()
        for system in "ichkil", "pilot", "combined":
            assert report["total"][system] == sum((Counter(w[system]) for w in report["works"].values()), Counter())
        for name, book in report["works"].items():
            assert book["combined"]["exact"] - book["ichkil"]["exact"] == book["corrected"] - book["lost"]
            if report is initial:
                for system in "ichkil", "pilot":
                    assert book[system] == paired["works"][name][system]
            else:
                system = "combined" if name.startswith("al-kulayni/al-kafi-vol-2-") else "ichkil"
                assert book[system] == routed["works"][name]
    assert sum(map(Counter, routed["works"].values()), Counter()) == routed["total"]
    assert routed["total"]["exact"] - reserve["total"]["ichkil"]["exact"] == 78
    supplement = load("supplement")
    readers = supplement["greek"]["readers"]
    assert len(readers) == 9
    assert sum(r["tokens"] for r in readers.values()) == 174628
    assert sum(r["headword"] for r in readers.values()) == 56898
    for corpus, size, marked in [("otzar_gap", 3951734, 111), ("otzar_biur", 472513, 1)]:
        sources = list(supplement[corpus]["licences"].values())
        assert sum(s["words"] for s in sources) == size
        assert sum(s["marked"] for s in sources) == marked
    for lang in ("ar", "he", "grc", "la", "fa"):
        fit = load(lang + ".words")
        assert fit["language"] == lang and fit["history"][0]["joint_targets"] > 0
        trained = load("fit/" + lang)
        decoded = load("fit/" + lang + ".native")
        assert decoded["lang"] == trained["language"] == lang
        hits = [epoch["joint"] for epoch in trained["history"]]
        assert len(hits) == 12 and hits.index(max(hits)) + 1 == trained["selected_epoch"]
        chosen = trained["history"][trained["selected_epoch"] - 1]
        scores = decoded["scores"]
        assert scores["words"] == chosen["joint_targets"]
        assert 0 < scores["joint"] <= min(scores[k] for k in ("lemma", "upos", "features"))
        assert all(scores[k] <= scores["words"] for k in ("lemma", "upos", "features"))
        assert decoded["probe_words"] > 0 and not any(decoded["disagreements"].values())
        lex = load("fit/" + lang + ".restore")
        assert lex["words"] == scores["words"] and 0 <= lex["changed"] <= lex["matched"] <= lex["words"]
        for metric in ("lemma", "joint"):
            assert lex[metric + "_before"] == scores[metric]
            assert lex[metric + "_after"] == scores[metric] + lex[metric + "_corrected"] - lex[metric + "_lost"]
            assert lex[metric + "_corrected"] + lex[metric + "_lost"] <= lex["changed"]
        assert lex["joint_after"] <= lex["lemma_after"] <= scores["words"]
        if lang == "grc":
            assert "arcs" not in scores and "trees" not in scores
        else:
            assert scores["trees"] == trained["dev"] and scores["arcs"] == chosen["labeled_arc_targets"]
            assert 0 <= scores["las"] <= scores["uas"] <= scores["arcs"]
        if lang == "he":
            assert scores["correct_spans"] <= min(scores["predicted_spans"], scores["gold_spans"])
    for lang in ("ar", "grc"):
        baseline = None
        for kind in ("baseline", "extra", "folio", "layered"):
            with (ROOT / f"{lang}.{kind}.tsv").open() as stream:
                rows = {r["metric"]: r for r in csv.DictReader(stream, delimiter="\t")}
            for metric in ("lemma", "joint"):
                row = rows[metric]
                assert int(row["crisp"]) == int(row["both"]) + int(row["corrected"])
                assert int(row["prior"]) == int(row["both"]) + int(row["lost"])
                assert int(row["targets"]) == int(row["crisp"]) + int(row["lost"]) + int(row["neither"])
            fixed = [(rows[k]["targets"], rows[k]["prior"]) for k in ("lemma", "joint")]
            if baseline is None:
                baseline = fixed
            assert baseline == fixed
    print("Paired counts, development selections, five word panels and native reference agree.")


if __name__ == "__main__":
    check()

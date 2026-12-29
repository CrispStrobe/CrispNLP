"""Reconcile saved paired totals independently of training and model downloads."""
import csv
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


def check():
    check_standalone()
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

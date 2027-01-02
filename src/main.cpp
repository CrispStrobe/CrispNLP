#include "internal.h"
#include <iostream>
#include <charconv>
using namespace std;
using namespace crispnlp;

int main(int argc, char ** argv) {
    try {
        if (argc < 2 || string(argv[1]) == "--help") {
            cout
                << "crispnlp analyze LANG [--model GGUF] [--pos-model FILE] [--morph FILE] [--lemma-model FILE] "
                   "[--joint-model FILE] [--joint-retag | --selector-model FILE] [--context-model FILE] [--inflections "
                   "FILE.folio [--fallback-inflections FILE.folio]]\n"
                   "    [--paradigm-model FILE [--paradigm-all]] [--clitic-model FILE [--word-model FILE "
                   "[--word-backoff | --case-model FILE]]]\n"
                   "    [--entities TSV] [--entity-model FILE] [--threads N] [--diacritizer GGUF] [--manifest FILE "
                   "--sha256 HASH]\n"
                   "    [--format json|native|components|conllu|expanded] [--learned-splits [--component-pos FILE]] [--news-pos FILE | --news-pos=embedded] [--news-splits] [--split-articles] [--resolve-names[=per-loc-org] [--name-model FILE]] [--nominal-adverbs] [--nominal-context] [--pud-tags[=context]] [--lines] [--] [TEXT]\n"
                   "crispnlp train-case ar FIT.conllu > MODEL\n"
                   "crispnlp train-words LANG FIT.conllu > MODEL\n"
                   "crispnlp export-words LANG GGUF CLITICS INPUT.conllu\n"
                   "crispnlp compare-words LANG GGUF CLITICS WORDS INPUT.conllu PEER.conllu [--review] [--case-model "
                   "FILE]\n"
                   "crispnlp audit-words LANG GGUF CLITICS WORDS DEV.conllu [--word-backoff | --case-model FILE]\n"
                   "crispnlp train-name-net ar GGUF TRAIN.tsv VALID.tsv [--projectable] > MODEL\n"
                   "crispnlp pack-news-pos ar GGUF NEWS_POS OUTPUT.gguf\n"
                   "crispnlp train-news-pos ar GGUF TRAIN.tsv VALID.tsv [--boundaries] [--crossfit] > MODEL\n"
                   "crispnlp train-component-pos LANG GGUF CLITICS CALIBRATION.conllu > MODEL\n"
                   "crispnlp train-clitics LANG FIT.conllu > MODEL\n"
                   "crispnlp audit-clitics LANG GGUF MODEL DEV.conllu\n"
                   "crispnlp train LANG TRAIN.conllu > MODEL\n"
                   "crispnlp train-lemma LANG FIT.conllu [--unpointed|--vocalized] > MODEL\n"
                   "crispnlp audit-lemma LANG GGUF MORPH LEMMA DEV.conllu [PACK.folio [FALLBACK.folio]]\n"
                   "crispnlp train-joint LANG FIT.conllu [--suffixes] > MODEL\n"
                   "crispnlp train-selector LANG EXAMPLES0 EXAMPLES1 [--rank] > MODEL\n"
                   "crispnlp audit-inventory LANG GGUF MORPH LEMMA POS JOINT DEV.conllu [--context-model FILE] "
                   "[--inflections FILE [--fallback-inflections FILE]]\n"
                   "crispnlp select-examples LANG GGUF MORPH LEMMA POS JOINT HELDOUT.conllu [--context-model FILE] "
                   "[--inflections FILE [--fallback-inflections FILE]]\n"
                   "crispnlp audit-joint LANG GGUF MORPH LEMMA POS JOINT DEV.conllu [--joint-retag | --selector-model "
                   "FILE [--prior-retag]] [--paradigm-model FILE [--paradigm-all]] [--context-model "
                   "FILE] "
                   "[--inflections FILE [--fallback-inflections FILE]]\n"
                   "crispnlp audit-paradigm LANG GGUF MORPH LEMMA POS PARADIGM DEV.conllu [--paradigm-all]\n"
                   "crispnlp train-paradigm LANG FIT.conllu > MODEL\n"
                   "crispnlp train-context LANG FIT.conllu [--agreement|--wide|--compact] > MODEL\n"
                   "crispnlp audit-context LANG GGUF MORPH LEMMA POS CONTEXT DEV.conllu [PACK.folio]\n"
                   "crispnlp train-pos LANG FIT.conllu > MODEL\n"
                   "crispnlp audit-pos LANG GGUF MORPH LEMMA POS DEV.conllu [PACK.folio]\n"
                   "crispnlp train-split LANG TRAIN.conllu > MODEL\n"
                   "crispnlp evaluate LANG MODEL DEV.conllu\n"
                   "crispnlp evaluate-pipeline LANG GGUF MODEL DEV.conllu\n"
                   "crispnlp surfaces LANG INPUT.conllu\n"
                   "crispnlp audit LANG GGUF MODEL DEV.conllu [PEER.conllu]\n"
                   "crispnlp train-ner LANG TRAIN.jsonl > MODEL\n"
                   "crispnlp evaluate-ner LANG GGUF MODEL DEV.jsonl\n"
                   "LANG is la, grc, he, ar or fa. Without TEXT, read UTF-8 stdin.\n";
            return argc < 2;
        }
        if (argc < 3 || !supported_language(argv[2])) throw invalid_argument("expected la, grc, he, ar or fa");
        string cmd = argv[1], lang = argv[2];
        if ((cmd == "train" || cmd == "train-split") && argc == 4) {
            auto input = open_file(argv[3]);
            (cmd == "train" ? train : train_split)(lang, input, cout);
        } else if (cmd == "train-case" && argc == 4) {
            auto input = open_file(argv[3]);
            train_case(lang, input, cout);
        } else if (cmd == "train-words" && argc == 4) {
            auto input = open_file(argv[3]);
            train_words(lang, input, cout);
        } else if (cmd == "export-words" && argc == 6) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.clitic_model = argv[4];
            auto corpus = open_file(argv[5]);
            export_words(cfg, corpus, cout);
        } else if ((cmd == "audit-words" && argc >= 7 && argc <= 9) ||
                   (cmd == "compare-words" && argc >= 8 && argc <= 11)) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.clitic_model = argv[4];
            cfg.word_model = argv[5];
            auto gold = open_file(argv[6]);
            bool compare = cmd == "compare-words", review = false;
            for (int i = compare ? 8 : 7; i < argc; ++i) {
                string opt = argv[i];
                if (opt == "--case-model" && cfg.case_model.empty() && i + 1 < argc && *argv[i + 1])
                    cfg.case_model = argv[++i];
                else if (compare && opt == "--review" && !review)
                    review = true;
                else if (!compare && opt == "--word-backoff" && !cfg.word_backoff)
                    cfg.word_backoff = true;
                else
                    throw invalid_argument("invalid word audit option");
            }
            if (compare) {
                auto peer = open_file(argv[7]);
                compare_words(cfg, gold, peer, cout, review);
            } else
                audit_words(cfg, gold, cout);
        } else if (cmd == "train-name-net" && (argc == 6 || argc == 7)) {
            if (argc == 7 && string(argv[6]) != "--projectable")
                throw invalid_argument("invalid name calibration option");
            Options options;
            options.language = lang;
            options.model = argv[3];
            auto training = open_file(argv[4]);
            auto validation = open_file(argv[5]);
            train_name_net(options, training, validation, cout, argc == 7);
        } else if (cmd == "pack-news-pos" && argc == 6) {
            if (lang != "ar") throw invalid_argument("pack-news-pos requires Arabic");
            pack_news_pos(argv[3], argv[4], argv[5]);
        } else if (cmd == "train-news-pos" && argc >= 6) {
            bool boundaries = false, crossfit = false;
            for (int i = 6; i < argc; ++i) {
                string arg(argv[i]);
                if (arg == "--boundaries" && !boundaries) boundaries = true;
                else if (arg == "--crossfit" && !crossfit) crossfit = true;
                else throw invalid_argument("unknown or repeated news training option");
            }
            Options options;
            options.language = lang;
            options.model = argv[3];
            auto training = open_file(argv[4]);
            auto validation = open_file(argv[5]);
            train_news_pos(options, training, validation, cout, boundaries, crossfit);
        } else if (cmd == "train-component-pos" && argc == 6) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.clitic_model = argv[4];
            auto input = open_file(argv[5]);
            train_component_pos(cfg, input, cout);
        } else if (cmd == "train-clitics" && argc == 4) {
            auto input = open_file(argv[3]);
            train_clitics(lang, input, cout);
        } else if (cmd == "audit-clitics" && argc == 6) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.clitic_model = argv[4];
            auto gold = open_file(argv[5]);
            audit_clitics(cfg, gold, cout);
        } else if (cmd == "train-paradigm" && argc == 4) {
            auto input = open_file(argv[3]);
            train_context(lang, input, cout, ContextMode::Paradigm);
        } else if (cmd == "train-context" && (argc == 4 || argc == 5)) {
            ContextMode mode = ContextMode::Surface;
            if (argc == 5) {
                string option = argv[4];
                if (option == "--wide")
                    mode = ContextMode::Wide;
                else if (option == "--agreement")
                    mode = ContextMode::Agreement;
                else if (option == "--compact")
                    mode = ContextMode::Compact;
                else
                    throw invalid_argument("unknown context training option");
            }
            auto input = open_file(argv[3]);
            train_context(lang, input, cout, mode);
        } else if (cmd == "train-joint" && (argc == 4 || (argc == 5 && string(argv[4]) == "--suffixes"))) {
            auto input = open_file(argv[3]);
            train_joint(lang, input, cout, argc == 5);
        } else if (cmd == "train-pos" && argc == 4) {
            auto input = open_file(argv[3]);
            train_pos(lang, input, cout);
        } else if (cmd == "train-selector" && (argc == 5 || (argc == 6 && string(argv[5]) == "--rank"))) {
            auto a = open_file(argv[3]), b = open_file(argv[4]);
            train_selector(lang, a, b, cout, argc == 6);
        } else if (((cmd == "audit-joint" || cmd == "select-examples" || cmd == "audit-inventory") && argc >= 9) ||
                   (cmd == "audit-paradigm" && (argc == 9 || argc == 10)) ||
                   (cmd == "audit-pos" && (argc == 8 || argc == 9)) ||
                   (cmd == "audit-context" && (argc == 9 || argc == 10))) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.morphology = argv[4];
            cfg.lemma_model = argv[5];
            cfg.pos_model = argv[6];
            int arg = 7;
            if (cmd == "audit-paradigm") cfg.paradigm_model = argv[arg++];
            if (cmd == "audit-context") cfg.context_model = argv[arg++];
            bool use_joint = cmd == "audit-joint" || cmd == "select-examples" || cmd == "audit-inventory";
            bool prior_retag = false;
            if (use_joint) cfg.joint_model = argv[arg++];
            auto gold = open_file(argv[arg++]);
            if (use_joint) {
                while (arg < argc) {
                    string option = argv[arg++];
                    if (cmd == "audit-joint" && option == "--paradigm-all") {
                        cfg.paradigm_all = true;
                        continue;
                    }
                    if (cmd == "audit-joint" && option == "--prior-retag") {
                        prior_retag = true;
                        continue;
                    }
                    if (cmd == "audit-joint" && option == "--joint-retag") {
                        cfg.joint_retag = true;
                        continue;
                    }
                    if (arg == argc) throw invalid_argument("missing audit option value");
                    if (cmd == "audit-joint" && option == "--paradigm-model")
                        cfg.paradigm_model = argv[arg++];
                    else if (cmd == "audit-joint" && option == "--selector-model")
                        cfg.selector_model = argv[arg++];
                    else if (option == "--context-model")
                        cfg.context_model = argv[arg++];
                    else if (option == "--fallback-inflections")
                        cfg.fallback_inflections = argv[arg++];
                    else if (option == "--inflections")
                        cfg.inflections = argv[arg++];
                    else
                        throw invalid_argument("unknown joint audit option");
                }
            } else if (cmd == "audit-paradigm") {
                if (cfg.paradigm_model.empty()) throw invalid_argument("missing paradigm model");
                if (argc > arg) {
                    if (string(argv[arg]) != "--paradigm-all") throw invalid_argument("unknown paradigm audit option");
                    cfg.paradigm_all = true;
                }
            } else if (argc > arg)
                cfg.inflections = argv[arg];
            if (prior_retag && !cfg.paradigm_model.empty())
                throw invalid_argument("paradigm audit keeps the joint mode fixed");
            if (prior_retag && cfg.selector_model.empty())
                throw invalid_argument("--prior-retag needs --selector-model");
            if (cmd == "select-examples" || cmd == "audit-inventory")
                select_examples(cfg, gold, cout, cmd == "audit-inventory");
            else
                audit(cfg, gold, nullptr, cout, prior_retag);
        } else if (cmd == "train-lemma" && (argc == 4 || argc == 5)) {
            string mode = argc == 5 ? argv[4] : "";
            if (argc == 5 && mode != "--unpointed" && mode != "--vocalized")
                throw invalid_argument("unknown lemma training option");
            auto input = open_file(argv[3]);
            train_lemma(lang, input, cout,
                        mode == "--unpointed"   ? LemmaMode::Unpointed
                        : mode == "--vocalized" ? LemmaMode::Vocalized
                                                : LemmaMode::Standard);
        } else if (cmd == "audit-lemma" && argc >= 7 && argc <= 9) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.morphology = argv[4];
            cfg.lemma_model = argv[5];
            auto gold = open_file(argv[6]);
            if (argc >= 8) cfg.inflections = argv[7];
            if (argc == 9) cfg.fallback_inflections = argv[8];
            audit(cfg, gold, nullptr, cout);
        } else if (cmd == "evaluate" && argc == 5) {
            auto model = open_file(argv[3]), gold = open_file(argv[4]);
            evaluate(lang, model, gold, cout);
        } else if (cmd == "evaluate-pipeline" && argc == 6) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.morphology = argv[4];
            auto gold = open_file(argv[5]);
            evaluate_pipeline(cfg, gold, cout);
        } else if (cmd == "surfaces" && argc == 4) {
            auto corpus = open_file(argv[3]);
            export_surfaces(corpus, cout);
        } else if (cmd == "audit" && (argc == 6 || argc == 7)) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.morphology = argv[4];
            auto gold = open_file(argv[5]);
            ifstream peer;
            if (argc == 7) peer = open_file(argv[6]);
            audit(cfg, gold, argc == 7 ? &peer : nullptr, cout);
        } else if (cmd == "train-ner" && argc == 4) {
            auto input = open_file(argv[3]);
            train_entities(lang, input, cout);
        } else if (cmd == "evaluate-ner" && argc == 6) {
            Config cfg;
            cfg.runtime.language = lang;
            cfg.runtime.model = argv[3];
            cfg.entity_model = argv[4];
            auto gold = open_file(argv[5]);
            evaluate_entities(cfg, gold, cout);
        } else if (cmd == "analyze") {
            Config cfg;
            auto & o = cfg.runtime;
            o.language = lang;
            string format = "json", text;
            bool lines = false, provided = false;
            auto view = ComponentMode::Native;
            for (int i = 3; i < argc; ++i) {
                string arg = argv[i];
                auto value = [&]() -> string {
                    if (++i >= argc) throw invalid_argument("missing value for " + arg);
                    return argv[i];
                };
                if (arg == "--model")
                    o.model = value();
                else if (arg == "--case-model")
                    cfg.case_model = value();
                else if (arg == "--word-model")
                    cfg.word_model = value();
                else if (arg == "--word-backoff")
                    cfg.word_backoff = true;
                else if (arg == "--clitic-model")
                    cfg.clitic_model = value();
                else if (arg == "--morph")
                    cfg.morphology = value();
                else if (arg == "--selector-model")
                    cfg.selector_model = value();
                else if (arg == "--joint-retag")
                    cfg.joint_retag = true;
                else if (arg == "--joint-model")
                    cfg.joint_model = value();
                else if (arg == "--paradigm-model")
                    cfg.paradigm_model = value();
                else if (arg == "--paradigm-all")
                    cfg.paradigm_all = true;
                else if (arg == "--context-model")
                    cfg.context_model = value();
                else if (arg == "--pos-model")
                    cfg.pos_model = value();
                else if (arg == "--lemma-model")
                    cfg.lemma_model = value();
                else if (arg == "--fallback-inflections")
                    cfg.fallback_inflections = value();
                else if (arg == "--inflections")
                    cfg.inflections = value();
                else if (arg == "--entities")
                    cfg.entities = value();
                else if (arg == "--entity-model")
                    cfg.entity_model = value();
                else if (arg == "--diacritizer")
                    o.diacritizer = value();
                else if (arg == "--manifest")
                    o.manifest = value();
                else if (arg == "--sha256")
                    o.sha256 = value();
                else if (arg == "--format")
                    format = value();
                else if (arg == "--news-pos" || arg == "--news-pos=embedded") {
                    if (cfg.embedded_news_pos || !cfg.news_pos_model.empty())
                        throw invalid_argument("multiple news POS sources");
                    if (arg == "--news-pos=embedded") cfg.embedded_news_pos = true;
                    else cfg.news_pos_model = value();
                    view = view | ComponentMode::ArabicNewsPos;
                } else if (arg == "--component-pos")
                    cfg.component_pos_model = value();
                else if (arg == "--news-splits")
                    view = view | ComponentMode::ArabicNewsSplits;
                else if (arg == "--learned-splits")
                    view = view | ComponentMode::LearnedSplits;
                else if (arg == "--name-model")
                    cfg.name_model = value();
                else if (arg == "--resolve-names=per-loc-org")
                    view = view | ComponentMode::ArabicNamesWithOrganizations;
                else if (arg == "--resolve-names")
                    view = view | ComponentMode::ArabicNames;
                else if (arg == "--nominal-context")
                    view = view | ComponentMode::ArabicNominalContext;
                else if (arg == "--pud-tags=context")
                    view = view | ComponentMode::ArabicPudContext;
                else if (arg == "--pud-tags")
                    view = view | ComponentMode::ArabicPudTags;
                else if (arg == "--nominal-adverbs")
                    view = view | ComponentMode::ArabicNominalAdverbs;
                else if (arg == "--split-articles")
                    view = view | ComponentMode::ArabicArticles;
                else if (arg == "--lines")
                    lines = true;
                else if (arg == "--threads") {
                    auto n = value();
                    auto r = from_chars(n.data(), n.data() + n.size(), o.threads);
                    if (r.ec != errc{} || r.ptr != n.data() + n.size()) throw invalid_argument("bad thread count");
                } else if (!provided && (arg == "--" || arg.rfind("--", 0) != 0)) {
                    text = arg == "--" ? value() : arg;
                    provided = true;
                } else
                    throw invalid_argument("unexpected argument " + arg);
            }
            if (format != "native" && format != "json" && format != "components" &&
                format != "conllu" && format != "expanded")
                throw invalid_argument("unknown format");
            if (cfg.joint_retag && cfg.joint_model.empty())
                throw invalid_argument("--joint-retag requires --joint-model");
            const auto enabled = [view](ComponentMode flag) { return (view | flag) == view; };
            if (!cfg.name_model.empty() && !enabled(ComponentMode::ArabicNames))
                throw invalid_argument("--name-model requires --resolve-names");
            if (enabled(ComponentMode::ArabicNewsSplits) &&
                (enabled(ComponentMode::LearnedSplits) || enabled(ComponentMode::ArabicArticles)))
                throw invalid_argument("--news-splits conflicts with --learned-splits and --split-articles");
            if (enabled(ComponentMode::ArabicNewsPos) &&
                ((!cfg.embedded_news_pos && cfg.news_pos_model.empty()) || lang != "ar" || format != "components"))
                throw invalid_argument("--news-pos requires Arabic, a model and --format components");
            if (!cfg.component_pos_model.empty() && !enabled(ComponentMode::LearnedSplits))
                throw invalid_argument("--component-pos requires --learned-splits");
            if (enabled(ComponentMode::LearnedSplits) &&
                (format != "components" || cfg.clitic_model.empty() || (lang != "ar" && lang != "he")))
                throw invalid_argument("--learned-splits requires Arabic or Hebrew, --format components and --clitic-model");
            if (lang != "ar" || format != "components") {
                if (enabled(ComponentMode::ArabicArticles))
                    throw invalid_argument("--split-articles requires Arabic and --format components");
                if (enabled(ComponentMode::ArabicNominalAdverbs))
                    throw invalid_argument("--nominal-adverbs requires Arabic and --format components");
                if (enabled(ComponentMode::ArabicPudTags)) {
                    if (lang != "ar" || (format != "json" && format != "conllu"))
                        throw invalid_argument("--pud-tags requires Arabic and json, conllu or components");
                    cfg.pud_tags = true;
                }
                if (enabled(ComponentMode::ArabicNominalContext)) {
                    if (lang != "ar" || (format != "json" && format != "conllu"))
                        throw invalid_argument("--nominal-context requires Arabic and json, conllu or components");
                    cfg.nominal_context = true;
                }
                if (enabled(ComponentMode::ArabicNames)) {
                    if (lang != "ar" || (format != "json" && format != "conllu"))
                        throw invalid_argument("--resolve-names requires Arabic and json, conllu or components");
                    cfg.resolve_names = true;
                    cfg.include_organizations = enabled(ComponentMode::ArabicNamesWithOrganizations);
                }
            }
            if (provided && lines) throw invalid_argument("--lines reads stdin only");
            Analyzer analyzer(cfg);
            auto emit = [&]() {
                if (format == "components") {
                    cout << analyzer.components_json(text, view) << '\n';
                    return;
                }
                auto doc = analyzer.process(text);
                if (format == "expanded")
                    cout << doc.expanded_conllu();
                else if (format == "conllu")
                    cout << doc.conllu();
                else
                    cout << (format == "native" ? doc.native.json() : doc.json()) << '\n';
            };
            if (lines) {
                while (getline(cin, text)) emit();
            } else {
                if (!provided) text.assign(istreambuf_iterator<char>(cin), {});
                emit();
            }
            if (cin.bad()) throw runtime_error("stdin read failed");
        } else
            throw invalid_argument("invalid command, see --help");
        cout.flush();
        if (!cout) throw runtime_error("write failed");
    } catch (const exception & e) {
        cerr << "crispnlp: " << e.what() << '\n';
        return 1;
    }
}

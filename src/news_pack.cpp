#include "news_pos.h"
#include "internal.h"
#include "gguf.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace crispnlp {
using namespace std;
namespace {
constexpr const char * news_key = "crispnlp.ar.news_pos";
constexpr size_t limit = 16 * 1024 * 1024;
using Meta = unique_ptr<gguf_context, decltype(&gguf_free)>;

Meta metadata(const string & path) {
    Meta meta(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!meta || gguf_get_n_tensors(meta.get()) == 0) throw invalid_argument("missing news POS base model");
    auto value = [&](const char * name) -> string {
        auto i = gguf_find_key(meta.get(), name);
        if (i < 0 || gguf_get_kv_type(meta.get(), i) != GGUF_TYPE_STRING)
            throw invalid_argument("missing NLP metadata");
        return gguf_get_val_str(meta.get(), i);
    };
    if (value("general.architecture") != "crisp_nlp_v3" || value("crisp_nlp_v3.language") != "ar")
        throw invalid_argument("news POS requires Arabic NLP v3");
    return meta;
}
} // namespace

void NewsPos::load_gguf(const string & path) {
    auto meta = metadata(path);
    auto i = gguf_find_key(meta.get(), news_key);
    if (i < 0 || gguf_get_kv_type(meta.get(), i) != GGUF_TYPE_STRING)
        throw invalid_argument("missing embedded Arabic news POS");
    const char * data = gguf_get_val_str(meta.get(), i);
    auto n = strlen(data);
    if (!n || n > limit) throw invalid_argument("bad embedded news POS length");
    istringstream stream(string(data, n));
    load(stream);
}

void pack_news_pos(const string & base, const string & model, const string & destination) {
    auto meta = metadata(base);
    if (gguf_find_key(meta.get(), news_key) >= 0) throw invalid_argument("news POS already embedded");
    auto input = open_file(model);
    input.seekg(0, ios::end);
    auto length = input.tellg();
    if (length <= 0 || length > streamoff(limit)) throw invalid_argument("bad news POS length");
    input.seekg(0);
    string bytes(size_t(length), '\0');
    if (!input.read(bytes.data(), streamsize(length))) throw runtime_error("cannot read news POS");
    if (bytes.find('\0') != string::npos) throw invalid_argument("non-text news POS");
    istringstream check(bytes);
    NewsPos().load(check);
    const auto offset = gguf_get_data_offset(meta.get());
    auto source = open_file(base);
    source.seekg(0, ios::end);
    auto end = source.tellg();
    if (end < streamoff(offset)) throw invalid_argument("truncated Arabic GGUF");
    const auto payload = size_t(end)-offset;
    for (int64_t i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
        const auto start = gguf_get_tensor_offset(meta.get(), i);
        if (start > payload || gguf_get_tensor_size(meta.get(), i) > payload-start)
            throw invalid_argument("truncated Arabic tensor");
    }
    source.seekg(streamoff(offset));
    gguf_set_val_str(meta.get(), news_key, bytes.c_str());
    vector<char> header(gguf_get_meta_size(meta.get()));
    gguf_get_meta_data(meta.get(), header.data());
    // Copy the original data section verbatim, including inter-tensor padding.
    // Exclusive create protects both inputs and any previous export.
    vector<char> buffer(65536);
    FILE * out = fopen(destination.c_str(), "wbx");
    if (!out) throw runtime_error("cannot create new news GGUF");
    bool ok = fwrite(header.data(), 1, header.size(), out) == header.size();
    size_t copied = 0;
    while (ok && copied < payload) {
        auto n = min(payload-copied, buffer.size());
        ok = source.read(buffer.data(), streamsize(n)) && fwrite(buffer.data(), 1, n, out) == n;
        copied += n;
    }
    if (fclose(out) || !ok) {
        std::remove(destination.c_str());
        throw runtime_error("cannot write news GGUF");
    }
}
} // namespace crispnlp

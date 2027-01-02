#pragma once
#include "ggml.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace std;
using Row = vector<float>;
using Matrix = vector<Row>;
void check(bool valid, const string &what) {
    if (!valid) throw runtime_error(what);
}
void softmax(Row &x) {
    float peak = *max_element(x.begin(), x.end()), sum = 0;
    for (auto &v : x) sum += (v = exp(v - peak));
    for (auto &v : x) v /= sum;
}
struct Affine {
    int in, out;
    const float *weight, *bias;
    Row operator()(const Row &x) const {
        check(int(x.size()) == in, "input width");
        Row y(out);
        for (int i = 0; i < out; ++i)
            y[i] = inner_product(x.begin(), x.end(), weight + in * i, bias[i]);
        return y;
    }
};

struct Encoder {
    unique_ptr<gguf_context, decltype(&gguf_free)> meta{nullptr, gguf_free};
    unique_ptr<ggml_context, decltype(&ggml_free)> ctx{nullptr, ggml_free};
    int width;
    mutable map<string, Row> expanded;

    int key(const string &name, gguf_type type) const {
        auto k = gguf_find_key(meta.get(), name.c_str());
        check(k >= 0 && gguf_get_kv_type(meta.get(), k) == type, name);
        return int(k);
    }
    const float *tensor(string name, int in, int out = 1) const {
        auto *p = ggml_get_tensor(ctx.get(), name.c_str());
        check(p && p->data && p->ne[0] == in && p->ne[1] == out &&
              p->ne[2] == 1 && p->ne[3] == 1 && ggml_is_contiguous(p), name);
        if (p->type == GGML_TYPE_F32) return static_cast<const float *>(p->data);
        check(p->type == GGML_TYPE_F16 || p->type == GGML_TYPE_Q8_0, name);
        auto &values = expanded[name];
        if (values.empty()) {
            auto decode = ggml_get_type_traits(p->type)->to_float;
            check(decode != nullptr, "unsupported conversion");
            values.resize(size_t(in) * out);
            decode(p->data, values.data(), values.size());
        }
        return values.data();
    }
    Affine linear(const string &name, int in, int out, string suffix = "") const {
        return {in, out, tensor(name + ".weight" + suffix, in, out), tensor(name + ".bias" + suffix, out)};
    }
    Encoder(const char *file, const string &arch) {
        ggml_context *raw = nullptr;
        meta.reset(gguf_init_from_file(file, {false, &raw}));
        ctx.reset(raw);
        check(meta && ctx, "cannot load model");
        check(string(gguf_get_val_str(meta.get(), key("general.architecture", GGUF_TYPE_STRING))) ==
              arch, "wrong architecture");
        auto *p = ggml_get_tensor(ctx.get(), "encoder.embed.weight");
        check(p && p->ne[0] >= 4 && p->ne[0] <= 1024 && p->ne[0] % 4 == 0, "width");
        width = int(p->ne[0]);
    }

    Matrix encode(Matrix x, int n, int layers) const {
        int w = width, window = int(x.size());
        check(n > 0 && n <= window && layers >= 1 && layers <= 8, "encoder dimensions");
        for (int layer = 0; layer < layers; ++layer) {
            Matrix next(window, Row(2*w));
            for (int reverse : {0, 1}) {
                string tail = "_l" + to_string(layer) + (reverse ? "_reverse" : "");
                auto input = linear("encoder.gru", layer ? 2*w : w, 3*w, "_ih" + tail);
                auto recurrent = linear("encoder.gru", w, 3*w, "_hh" + tail);
                Row h(w);
                for (int i = 0; i < window; ++i) {
                    int t = reverse ? window-1-i : i;
                    auto a = input(x[t]), b = recurrent(h);
                    auto gate = [&](int j) { return 1.f / (1.f + exp(-(a[j] + b[j]))); };
                    for (int j = 0; j < w; ++j) {
                        float r = gate(j), z = gate(w+j);
                        float proposal = tanh(a[2*w+j] + r*b[2*w+j]);
                        next[t][reverse*w+j] = h[j] = z*h[j] + (1-z)*proposal;
                    }
                }
            }
            x.swap(next);
        }
        x.resize(n);
        for (auto &v : x) {
            for (int j = 0; j < w; ++j) v[j] += v[w+j];
            v.resize(w);
        }
        for (int layer = 0; layer < 2; ++layer) {
            string p = "encoder.context." + to_string(layer);
            if (!ggml_get_tensor(ctx.get(), (p + ".qkv.weight").c_str())) break;
            auto qkv = linear(p + ".qkv", w, 3*w), mix = linear(p + ".mix", w, w);
            auto scale = tensor(p + ".norm.weight", w), bias = tensor(p + ".norm.bias", w);
            Matrix q;
            for (auto &v : x) q.push_back(qkv(v));
            for (int t = 0; t < n; ++t) {
                Row merged(w);
                int d = w / 4;
                for (int j = 0; j < w; j += d) {
                    Row prob(n);
                    for (int a = 0; a < n; ++a)
                        prob[a] = inner_product(q[t].begin()+j, q[t].begin()+j+d,
                                                q[a].begin()+w+j, 0.f) / sqrt(float(d));
                    softmax(prob);
                    for (int a = 0; a < n; ++a)
                        for (int k = j; k < j+d; ++k) merged[k] += prob[a] * q[a][2*w+k];
                }
                Row residual = mix(merged);
                for (int j = 0; j < w; ++j) x[t][j] += residual[j];
                float mean = accumulate(x[t].begin(), x[t].end(), 0.f) / w, var = 0;
                for (float v : x[t]) var += (v-mean)*(v-mean);
                for (int j = 0; j < w; ++j)
                    x[t][j] = (x[t][j]-mean) / sqrt(var/w + 1e-5f) * scale[j] + bias[j];
            }
        }
        auto gate = linear("encoder.gate", w, 4), experts = linear("encoder.experts", w, 4*w);
        for (int t = 0; t < n; ++t) {
            auto g = gate(x[t]), y = experts(x[t]);
            softmax(g);
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < w; ++j) x[t][j] += g[k] * tanh(y[k*w+j]);
        }
        return x;
    }

};
} // namespace

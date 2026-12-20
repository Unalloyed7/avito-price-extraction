#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

constexpr unsigned capacity = 1u << 21;
struct Candidate {
    unsigned good, off, end;
};
struct Chat {
    unsigned off, end, positive;
};
std::vector<unsigned> features;
std::vector<Chat> chats;
std::vector<Candidate> candidates;
unsigned ntrain;
std::vector<unsigned> folds;

unsigned read1(FILE* file) {
    unsigned result;
    if (fread(&result, sizeof(result), 1, file) != 1) std::exit(2);
    return result;
}
unsigned load_split(FILE* file) {
    unsigned n = read1(file);
    for (unsigned r = 0; r < n; ++r) {
        folds.push_back(read1(file));
        auto count = read1(file), positive = read1(file);
        unsigned begin = candidates.size();
        for (unsigned k = 0; k < count; ++k) {
            unsigned good = read1(file), cnt = read1(file), start = features.size();
            features.resize(start + cnt);
            if (fread(features.data() + start, sizeof(unsigned), cnt, file) != cnt) std::exit(2);
            candidates.push_back({good, start, start + cnt});
        }
        chats.push_back({begin, (unsigned)candidates.size(), positive});
    }
    return n;
}
struct SGD {
    static constexpr int passes = 12;
    static constexpr float lr = .035f, reg = .018f;
    std::vector<float> weights, squares;
    std::mt19937 prng;
    std::vector<float> scores, exps;

    explicit SGD(unsigned fold) : weights(capacity, 0.f), squares(capacity, .1f), prng(274 + 137 * fold) {}

    float score(unsigned c) {
        auto [good, start, end] = candidates[c];
        float result = 0;
        for (unsigned i = start; i < end; ++i) result += weights[features[i]];
        return result;
    }
    void update(unsigned c, float delta) {
        auto [good, start, end] = candidates[c];
        for (unsigned i = start; i < end; ++i) {
            unsigned k = features[i];
            float gradient = delta - reg * weights[k];
            squares[k] += gradient * gradient;
            weights[k] += lr * gradient / std::sqrt(squares[k]);
        }
    }
    void fit(unsigned fold, std::vector<float>& save_early, std::vector<float>& save_late) {
        std::vector<unsigned> order(ntrain);
        std::iota(order.begin(), order.end(), 0);
        order.erase(
            std::remove_if(order.begin(), order.end(), [fold](unsigned i) { return folds[i] == fold; }),
            order.end());
        for (unsigned epoch = 0; epoch < passes; ++epoch) {
            for (unsigned j = (unsigned)order.size(); j > 1; --j) std::swap(order[j - 1], order[prng() % j]);
            for (unsigned index : order) {
                auto [start, end, positive] = chats[index];
                if (start == end) continue;
                unsigned n = end - start;
                scores.resize(n);
                exps.resize(n);
                float best = 0;
                bool any_good = false;
                for (unsigned i = 0; i < n; ++i) {
                    scores[i] = score(start + i);
                    best = std::max(best, scores[i]);
                    any_good |= candidates[start + i].good;
                }
                if (positive && !any_good) continue;
                float total = std::exp(-best);
                float sum_good = positive ? 0.f : total;
                for (unsigned i = 0; i < n; ++i) {
                    auto e = std::exp(scores[i] - best);
                    exps[i] = e;
                    total += e;
                    if (candidates[start + i].good) sum_good += e;
                }
                if (sum_good <= 1e-30f) sum_good = 1e-30f;
                for (unsigned i = 0; i < n; ++i) {
                    float delta = -exps[i] / total;
                    if (candidates[start + i].good) delta += exps[i] / sum_good;
                    if (std::abs(delta) > 1e-5f) update(start + i, delta);
                }
            }
            for (unsigned index = 0; index < chats.size(); ++index) {
                if (folds[index] != fold) continue;
                for (unsigned i = chats[index].off; i < chats[index].end; ++i) {
                    const auto s = score(i);
                    if (epoch < 3) save_early[i] += s / 3.f;
                    if (epoch >= 3) save_late[i] += s / float(passes - 3);
                }
            }
        }
    }
};

int main() {
    auto* input = std::fopen("features.bin", "rb");
    if (!input) return 1;
    ntrain = load_split(input);
    load_split(input);
    std::fclose(input);
    std::vector<float> early(candidates.size()), late(candidates.size());
    for (unsigned fold = 0; fold <= 5; ++fold) {
        SGD model(fold);
        model.fit(fold, early, late);
    }
    for (const auto& [data, name] : {std::pair{&early, "early.bin"}, std::pair{&late, "late.bin"}}) {
        auto* file = std::fopen(name, "wb");
        if (!file || std::fwrite(data->data(), sizeof(float), data->size(), file) != data->size()) return 3;
        std::fclose(file);
    }
}

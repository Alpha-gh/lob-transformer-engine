#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;

class FastLOBExtractor {
public:
    static constexpr std::size_t NUM_LEVELS = 10;
    static constexpr std::size_t NUM_FEATURES = 57;
    static constexpr std::size_t WINDOW = 500;

    FastLOBExtractor() { reset(); }

    void reset() {
        tick_idx_ = 0;
        head_ = 0;
        prev_ts_ = 0.0;
        sum_.fill(0.0);
        sum_sq_.fill(0.0);
        prev_ask_p_.fill(0.0);
        prev_ask_v_.fill(0.0);
        prev_bid_p_.fill(0.0);
        prev_bid_v_.fill(0.0);
        for (auto& slot : ring_) {
            slot.fill(0.0);
        }
    }

    py::array_t<float> process_tick(
        double timestamp,
        py::array_t<double, py::array::c_style | py::array::forcecast> ask_p,
        py::array_t<double, py::array::c_style | py::array::forcecast> ask_v,
        py::array_t<double, py::array::c_style | py::array::forcecast> bid_p,
        py::array_t<double, py::array::c_style | py::array::forcecast> bid_v
    ) {
        if (ask_p.size() != NUM_LEVELS || ask_v.size() != NUM_LEVELS ||
            bid_p.size() != NUM_LEVELS || bid_v.size() != NUM_LEVELS) {
            throw std::invalid_argument("Expected 10-element arrays for ask_p, ask_v, bid_p, bid_v.");
        }

        const double* ap = ask_p.data();
        const double* av = ask_v.data();
        const double* bp = bid_p.data();
        const double* bv = bid_v.data();

        std::array<double, NUM_FEATURES> raw{};

        // 1. Mid-price, relative spread, micro-price diff
        const double mid = 0.5 * (ap[0] + bp[0]);
        raw[0] = (ap[0] - bp[0]) / mid;
        const double micro = (bv[0] * ap[0] + av[0] * bp[0]) / (bv[0] + av[0] + 1e-8);
        raw[1] = (micro - mid) / mid;

        // 2. Relative price levels (ask 2..11, bid 12..21)
        for (std::size_t i = 0; i < NUM_LEVELS; ++i) {
            raw[2 + i] = (ap[i] - mid) / mid;
            raw[12 + i] = (mid - bp[i]) / mid;
        }

        // 3. Multi-level OBI at k = 1, 3, 5, 10 (indices 22..25)
        constexpr std::array<std::size_t, 4> depths = {1, 3, 5, 10};
        for (std::size_t d_idx = 0; d_idx < depths.size(); ++d_idx) {
            double b_sum = 0.0;
            double a_sum = 0.0;
            for (std::size_t i = 0; i < depths[d_idx]; ++i) {
                b_sum += bv[i];
                a_sum += av[i];
            }
            raw[22 + d_idx] = (b_sum - a_sum) / (b_sum + a_sum + 1e-8);
        }

        // 4. Multi-level Cont OFI (indices 26..35)
        if (tick_idx_ == 0) {
            for (std::size_t i = 0; i < NUM_LEVELS; ++i) {
                raw[26 + i] = 0.0;
            }
        } else {
            for (std::size_t i = 0; i < NUM_LEVELS; ++i) {
                double e_bid = 0.0;
                if (bp[i] > prev_bid_p_[i]) {
                    e_bid = bv[i];
                } else if (bp[i] == prev_bid_p_[i]) {
                    e_bid = bv[i] - prev_bid_v_[i];
                } else {
                    e_bid = -prev_bid_v_[i];
                }

                double e_ask = 0.0;
                if (ap[i] < prev_ask_p_[i]) {
                    e_ask = av[i];
                } else if (ap[i] == prev_ask_p_[i]) {
                    e_ask = av[i] - prev_ask_v_[i];
                } else {
                    e_ask = -prev_ask_v_[i];
                }

                raw[26 + i] = e_bid - e_ask;
            }
        }

        // 5. Log inter-arrival time delta (index 36)
        const double dt = (tick_idx_ == 0) ? 0.0 : (timestamp - prev_ts_);
        raw[36] = std::log(std::max(dt, 0.0) + 1e-6);

        // 6. Log-scaled volumes (ask 37..46, bid 47..56)
        for (std::size_t i = 0; i < NUM_LEVELS; ++i) {
            raw[37 + i] = std::log1p(av[i]);
            raw[47 + i] = std::log1p(bv[i]);
        }

        // Update previous tick state
        prev_ts_ = timestamp;
        for (std::size_t i = 0; i < NUM_LEVELS; ++i) {
            prev_ask_p_[i] = ap[i];
            prev_ask_v_[i] = av[i];
            prev_bid_p_[i] = bp[i];
            prev_bid_v_[i] = bv[i];
        }

        // 7. O(1) Causal trailing rolling Z-score
        py::array_t<float> out(NUM_FEATURES);
        float* out_ptr = out.mutable_data();

        if (tick_idx_ == 0) {
            for (std::size_t d = 0; d < NUM_FEATURES; ++d) {
                out_ptr[d] = 0.0f;
                ring_[0][d] = raw[d];
                sum_[d] = raw[d];
                sum_sq_[d] = raw[d] * raw[d];
            }
            head_ = 1;
            tick_idx_ = 1;
            return out;
        }

        const double count = static_cast<double>(std::min<std::size_t>(tick_idx_, WINDOW));
        const bool evict = (tick_idx_ >= WINDOW);

        for (std::size_t d = 0; d < NUM_FEATURES; ++d) {
            const double mean = sum_[d] / count;
            const double var = std::max((sum_sq_[d] / count) - (mean * mean), 1e-8);
            const double z = (raw[d] - mean) / std::sqrt(var);
            out_ptr[d] = static_cast<float>(std::clamp(z, -10.0, 10.0));

            if (evict) {
                const double old_v = ring_[head_][d];
                sum_[d] -= old_v;
                sum_sq_[d] -= old_v * old_v;
            }
            ring_[head_][d] = raw[d];
            sum_[d] += raw[d];
            sum_sq_[d] += raw[d] * raw[d];
        }

        head_ = (head_ + 1) % WINDOW;
        ++tick_idx_;
        return out;
    }

private:
    std::size_t tick_idx_{0};
    std::size_t head_{0};
    double prev_ts_{0.0};

    std::array<std::array<double, NUM_FEATURES>, WINDOW> ring_{};
    std::array<double, NUM_FEATURES> sum_{};
    std::array<double, NUM_FEATURES> sum_sq_{};

    std::array<double, NUM_LEVELS> prev_ask_p_{};
    std::array<double, NUM_LEVELS> prev_ask_v_{};
    std::array<double, NUM_LEVELS> prev_bid_p_{};
    std::array<double, NUM_LEVELS> prev_bid_v_{};
};

PYBIND11_MODULE(fast_lob_cpp, m) {
    m.doc() = "C++17 O(1) incremental LOB microstructure feature extractor";
    py::class_<FastLOBExtractor>(m, "FastLOBExtractor")
        .def(py::init<>())
        .def("reset", &FastLOBExtractor::reset)
        .def("process_tick", &FastLOBExtractor::process_tick,
             py::arg("timestamp"), py::arg("ask_p"), py::arg("ask_v"), py::arg("bid_p"), py::arg("bid_v"));
}

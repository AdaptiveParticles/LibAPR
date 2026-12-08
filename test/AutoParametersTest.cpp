//
// Tests of the automatic parameter tuning (AutoParameters.hpp)
//

#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <iostream>
#include <streambuf>
#include "data_structures/Mesh/PixelData.hpp"
#include "algorithm/APRParameters.hpp"
#include "algorithm/AutoParameters.hpp"

namespace {
    /**
     * Fills a 1D image of n pixels, all above Ip_th, with gradient and local intensity scale values.
     * Pixels with brightStart <= i < brightEnd get high values, all others low values.
     * Values are pseudo-random (fixed seed), so the results are reproducible.
     */
    void fillSignal(PixelData<uint16_t> &image, PixelData<float> &lis, PixelData<float> &grad,
                    size_t n, size_t brightStart, size_t brightEnd) {
        image.initWithValue(n, 1, 1, 200);
        lis.initWithValue(n, 1, 1, 0);
        grad.initWithValue(n, 1, 1, 0);
        uint64_t state = 12345;
        for (size_t i = 0; i < n; ++i) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const float u = (float) (state >> 40) / (float) (1ULL << 24);  // in [0, 1)
            const bool bright = (i >= brightStart && i < brightEnd);
            grad.mesh[i] = bright ? 400 + 600 * u : 5 + 30 * u;
            lis.mesh[i] = bright ? 900 + 500 * u : 20 + 60 * u;
        }
    }

    APRParameters computeThresholds(const PixelData<uint16_t> &image, const PixelData<float> &lis,
                                    const PixelData<float> &grad, int sampling) {
        APRParameters par;
        par.Ip_th = 100;
        par.auto_parameters_sampling = sampling;
        autoParametersLiEntropy(par, image, lis, grad, 0.0f);
        return par;
    }

    float relDiff(float a, float b) { return std::abs(a - b) / std::abs(b); }
}

class AutoParametersTest : public ::testing::Test {
protected:
    // std::cerr is redirected to cerr_content during each test, so that warnings can be checked
    std::streambuf* original_cerr;
    std::stringstream cerr_content;

    void SetUp() override {
        original_cerr = std::cerr.rdbuf();
        std::cerr.rdbuf(cerr_content.rdbuf());
    }

    void TearDown() override {
        std::cerr.rdbuf(original_cerr);
    }
};

TEST_F(AutoParametersTest, NoPixelsAboveIntensityThreshold) {
    // all pixels at or below Ip_th: no division by zero, thresholds set to 0 and a warning printed
    PixelData<uint16_t> image(64, 64, 8, 0);
    PixelData<float> lis(64, 64, 8, 10);
    PixelData<float> grad(64, 64, 8, 5);

    for (int sampling = 0; sampling <= 1; ++sampling) {
        cerr_content.str("");
        const APRParameters par = computeThresholds(image, lis, grad, sampling);

        EXPECT_EQ(par.grad_th, 0);
        EXPECT_EQ(par.sigma_th, 0);
        EXPECT_NE(cerr_content.str().find("no pixels above the intensity threshold"), std::string::npos);
    }
}

TEST_F(AutoParametersTest, InvalidSamplingThrows) {
    PixelData<uint16_t> image(16, 16, 4, 200);
    PixelData<float> lis(16, 16, 4, 10);
    PixelData<float> grad(16, 16, 4, 5);

    EXPECT_THROW(computeThresholds(image, lis, grad, 2), std::invalid_argument);
    EXPECT_THROW(computeThresholds(image, lis, grad, -1), std::invalid_argument);
}

TEST_F(AutoParametersTest, SampleIndices) {
    const size_t m = AUTO_PARAMETERS_NUM_SAMPLES;

    // not more values than samples: both samplings take every value
    for (size_t n : {(size_t) 1, (size_t) 1000, m}) {
        const size_t s = std::min(m, n);
        for (size_t idx : {(size_t) 0, s / 2, s - 1}) {
            EXPECT_EQ(autoParametersSampleIndex(idx, n, s, 0), idx);
            EXPECT_EQ(autoParametersSampleIndex(idx, n, s, 1), idx);
        }
    }

    // more values than samples
    for (size_t n : {m + 1, m + m / 2, 2 * m - 1, 2 * m, 3 * m + 17, (size_t) 1 << 40}) {
        // uniform: starts at 0, strictly increasing, steps of at most ceil(n / m), so it reaches the last step
        const size_t maxStep = (n + m - 1) / m;
        EXPECT_EQ(autoParametersSampleIndex(0, n, m, 1), 0);
        EXPECT_GE(autoParametersSampleIndex(m - 1, n, m, 1), n - maxStep);
        EXPECT_LT(autoParametersSampleIndex(m - 1, n, m, 1), n);
        size_t previous = 0;
        for (size_t idx = 1; idx < m; idx += 4093) {   // a sample of positions
            const size_t i = autoParametersSampleIndex(idx, n, m, 1);
            const size_t iPrevious = autoParametersSampleIndex(idx - 1, n, m, 1);
            EXPECT_GT(i, iPrevious);
            EXPECT_LE(i - iPrevious, maxStep);
            EXPECT_GT(i, previous);
            previous = i;
        }

        // legacy: constant step n / m from the start
        EXPECT_EQ(autoParametersSampleIndex(m - 1, n, m, 0), (m - 1) * (n / m));
    }

    // legacy never reaches the last third of the values when there are 1.5 times as many values as samples
    EXPECT_LT(autoParametersSampleIndex(m - 1, m + m / 2, m, 0), m);
}

TEST_F(AutoParametersTest, BothSamplingsAgreeBelowSampleSize) {
    // with fewer values than AUTO_PARAMETERS_NUM_SAMPLES both samplings use all of them (results compared to float
    // precision only, since the parallel float sums in compute_means may be added up in a different order each call)
    PixelData<uint16_t> image;
    PixelData<float> lis, grad;
    const size_t n = 100000;
    fillSignal(image, lis, grad, n, n / 2, n / 2 + n / 10);

    const APRParameters legacy = computeThresholds(image, lis, grad, 0);
    const APRParameters uniform = computeThresholds(image, lis, grad, 1);

    EXPECT_LT(relDiff(uniform.grad_th, legacy.grad_th), 1e-5);
    EXPECT_LT(relDiff(uniform.sigma_th, legacy.sigma_th), 1e-5);
}

TEST_F(AutoParametersTest, UniformSamplingSeesTheEndOfTheImage) {
    // 1.5 times more values than AUTO_PARAMETERS_NUM_SAMPLES, with all bright values at the end of the image:
    // legacy sampling reads only the first AUTO_PARAMETERS_NUM_SAMPLES values and never sees them, uniform sampling
    // does. Turning the image around (bright values at the start) must not change the uniform result.
    const size_t n = AUTO_PARAMETERS_NUM_SAMPLES + AUTO_PARAMETERS_NUM_SAMPLES / 2;
    const size_t numBright = n / 5;

    PixelData<uint16_t> image;
    PixelData<float> lis, grad;

    fillSignal(image, lis, grad, n, n - numBright, n);
    const APRParameters legacyEnd = computeThresholds(image, lis, grad, 0);
    const APRParameters uniformEnd = computeThresholds(image, lis, grad, 1);

    fillSignal(image, lis, grad, n, 0, numBright);
    const APRParameters legacyStart = computeThresholds(image, lis, grad, 0);
    const APRParameters uniformStart = computeThresholds(image, lis, grad, 1);

    // bright region moved from the end to the start: uniform gives nearly the same thresholds
    EXPECT_LT(relDiff(uniformEnd.grad_th, uniformStart.grad_th), 1e-3);
    EXPECT_LT(relDiff(uniformEnd.sigma_th, uniformStart.sigma_th), 1e-3);

    // legacy sees the bright values only when they are at the start
    EXPECT_GT(relDiff(legacyEnd.grad_th, legacyStart.grad_th), 0.1);
    EXPECT_GT(relDiff(legacyEnd.sigma_th, legacyStart.sigma_th), 0.1);
}

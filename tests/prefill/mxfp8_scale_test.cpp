// tests/prefill/mxfp8_scale_test.cpp - the UE8M0 scale of a block_mxfp8 block applied to a raw MMA dot (host only):
// the byte as a power of two, and a scaled add that never materializes the product of two scales.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>

namespace mx = basalt::prefill::mxfp8;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("mxfp8 scale %-58s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
/// The same scaled add the kernels used before: the two scales multiplied into one float, then onto the dot.
float old_scale_acc(float acc, float d, int ea, int eb) {
    return acc + d * (std::ldexp(1.0f, ea) * std::ldexp(1.0f, eb));
}
/// The value in double precision, where both ends of the exponent range are representable.
double ref(double d, int ea, int eb) { return d * std::ldexp(1.0, ea + eb); }
bool close(float got, double want) {
    return std::isfinite(got) && std::fabs((double) got - want) <= std::fabs(want) * 1e-6;
}
}  // namespace

int main() {
    check(mx::ue8m0_pow2(0u) == -127, "the zero scale byte is 2^-127");
    check(mx::ue8m0_pow2(127u) == 0, "the byte 127 is 2^0");
    check(mx::ue8m0_pow2(191u) == 64, "the byte 191 is 2^64");
    check(mx::ue8m0_pow2(254u) == 127, "the byte 254 is 2^127");
    check(mx::ue8m0_pow2(255u) == mx::kScaleNone, "the byte 255 names no scale");
    check(mx::ue8m0_pow2(0x17Fu) == 0, "only the low byte is a scale");

    // 31 values of 2^-18, the largest code sum of one 32-value block, under scales 191 and 191: the product of the
    // scales is 2^128, past fp32, while the scaled dot is about 4.024e34.
    const float dot = std::ldexp(31.0f, -18);
    const float both = mx::scale_acc(0.0f, dot, 64, 64);
    check(close(both, ref(dot, 64, 64)), "scales 2^64 and 2^64 on a dot of 2^-13 stay finite");
    check(!std::isfinite(old_scale_acc(0.0f, dot, 64, 64)), "the scales multiplied first give no number here");

    // The other end: scales 0 and 14 are 2^-127 and 2^-113, whose product flushes to zero, while a large dot scaled
    // by both lands in the subnormal range, where it is still representable and still worth adding.
    const float big = std::ldexp(1.0f, 100);
    const float tiny = mx::scale_acc(0.0f, big, -127, -113);
    check(tiny > 0.0f && tiny < std::ldexp(1.0f, -126), "a subnormal scaled result is kept");
    check(tiny == std::ldexp(1.0f, -140), "it is the exact power of two the exponents give");
    check(old_scale_acc(0.0f, big, -127, -113) == 0.0f, "the scales multiplied first lose it");

    // A zero dot under scales whose product overflows is zero, not a NaN; and 255 on either side adds nothing.
    check(mx::scale_acc(1.5f, 0.0f, 127, 127) == 1.5f, "a zero dot adds nothing at the top of the range");
    check(mx::scale_acc(2.0f, dot, mx::kScaleNone, 64) == 2.0f, "an unset A scale adds nothing");
    check(mx::scale_acc(2.0f, dot, 64, mx::kScaleNone) == 2.0f, "an unset B scale adds nothing");

    // Every scale pair of the format on one dot over one accumulator: the answer is the double reference rounded to
    // float, never a NaN, and infinite exactly where the reference itself is past fp32.
    int bad = 0, differs = 0, out_of_range = 0, overflowed = 0;
    for (int ea = 0; ea <= 254; ++ea) {
        for (int eb = 0; eb <= 254; ++eb) {
            const int e = (ea - 127) + (eb - 127);
            const double want = 1.0 + ref(dot, e, 0);
            const float got = mx::scale_acc(1.0f, dot, ea - 127, eb - 127);
            if (std::isnan(got)) ++bad;
            else if (want > 3.403e38) { if (!std::isinf(got)) ++bad; ++out_of_range; }
            else if (!close(got, want)) ++bad;
            if (std::isinf(got)) ++overflowed;
            if (got != old_scale_acc(1.0f, dot, ea - 127, eb - 127)) ++differs;
        }
    }
    check(bad == 0, "all 64,756 scale pairs land on the reference value");
    check(out_of_range == overflowed && out_of_range > 0, "the only infinities are the sums past fp32");
    check(differs > 0, "the sweep does move where the scales multiplied first went out of range");
    return failures;
}

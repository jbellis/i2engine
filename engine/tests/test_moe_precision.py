"""Host-only exhaustive exact-widening check; no CUDA device required."""
import math
import struct


def fp8(bits):
    sign = -1 if bits & 128 else 1
    exponent, mantissa = (bits >> 3) & 15, bits & 7
    return sign * math.ldexp(mantissa / 8, -6) if exponent == 0 else sign * math.ldexp(1 + mantissa / 8, exponent - 7)


def bf16(value):
    bits = struct.unpack('<I', struct.pack('<f', value))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def test_exact_widening():
    values = [fp8(i) for i in range(256) if i not in (127, 255)]
    assert len(values) == 254
    assert all(bf16(value) == value for value in values)
    # The sign of E2M1 does not change representability.
    magnitudes = (0, .5, 1, 1.5, 2, 3, 4, 6)
    assert len(values) * len(magnitudes) == 2032
    for value in values:
        for magnitude in magnitudes:
            product = value * magnitude
            half = struct.unpack('<e', struct.pack('<e', product))[0]
            assert half == product
            assert bf16(half) == product

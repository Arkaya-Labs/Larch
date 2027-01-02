# Prints the known-answer table of quant_known_answers() in cpu_reference.cpp. Per quant type: 2 rows of 512
# elements from the test's LCG (f16 scale fields masked to [0, 1)), decoded by gguf-py, llama.cpp's Python
# decoder; FNV-1a 64 of the f32 output and of its f16 rounding, then two spot values.
# Run: pip install gguf numpy && python3 quant_answers.py (NVFP4 needs gguf-py from llama.cpp b12723 or later:
# PYTHONPATH=<llama.cpp>/gguf-py)
import numpy as np
from gguf import GGMLQuantizationType as T, quants

TYPES = [("Q2_K", T.Q2_K, 12, 256, 84, (80, 82)), ("Q3_K", T.Q3_K, 11, 256, 110, (108,)), ("Q4_K", T.Q4_K, 4, 256, 144, (0, 2)), ("Q5_K", T.Q5_K, 5, 256, 176, (0, 2)),
         ("Q6_K", T.Q6_K, 6, 256, 210, (208,)), ("Q8_0", T.Q8_0, 7, 32, 34, (0,)),
         ("Q4_0", T.Q4_0, 8, 32, 18, (0,)), ("Q5_0", T.Q5_0, 9, 32, 22, (0,)),
         # NVFP4's four scales are E4M3 bytes, masked to exponents up to 7 instead (below 1).
         ("NVFP4", T.NVFP4, 13, 64, 36, ()),
         ("IQ4_NL", T.IQ4_NL, 19, 32, 18, (0,)), ("IQ4_XS", T.IQ4_XS, 20, 256, 136, (0,)),
         ("IQ3_S", T.IQ3_S, 21, 256, 110, (0,)), ("IQ3_XXS", T.IQ3_XXS, 22, 256, 98, (0,)),
         ("IQ2_S", T.IQ2_S, 23, 256, 82, (0,)), ("IQ2_XXS", T.IQ2_XXS, 24, 256, 66, (0,)),
         ("IQ2_XS", T.IQ2_XS, 25, 256, 74, (0,)), ("IQ1_S", T.IQ1_S, 26, 256, 50, (0,)),
         # IQ1_M's d has a nibble atop each of its four scale words.
         ("IQ1_M", T.IQ1_M, 27, 256, 56, ())]


def fnv(b):
    h = 0xcbf29ce484222325
    for x in b:
        h = ((h ^ x) * 0x100000001b3) % 2**64
    return h


for name, qt, seed, block, nbytes, scales in TYPES:
    s, raw = seed, bytearray()
    for _ in range(2 * 512 // block * nbytes):
        s = (s * 6364136223846793005 + 1442695040888963407) % 2**64
        raw.append(s >> 56)
    for blk in range(0, len(raw), nbytes):
        for o in scales:
            raw[blk + o + 1] &= 0x3b
        for o in range(4 if qt == T.NVFP4 else 0):
            raw[blk + o] &= 0x3f
        if qt == T.IQ1_M:
            raw[blk + 53] &= 0xbf
            raw[blk + 55] &= 0x3f
    y = quants.dequantize(np.frombuffer(bytes(raw), np.uint8).reshape(2, -1), qt).astype("<f4")
    scale_list = ", ".join(map(str, scales))
    print(f"      {{LARCH_{name}, {nbytes}, {{{scale_list}}}, 0x{fnv(y.tobytes()):016x}u, "
          f"0x{fnv(y.astype('<f2').tobytes()):016x}u, {y.flat[0]:.9g}f, {y.flat[777]:.9g}f}},")

# Then the tables the random blocks above only sample, whole (quant_tables() there): each of IQ3_S's 512 grid points
# once, qs counting up through 8 blocks and qh all 0, then all 1.
iq3 = np.zeros((8, 110), np.uint8)
iq3[:, 1] = 0x3c  # d = 1
iq3[:, 2:66] = np.arange(512).reshape(8, 64) & 255
iq3[4:, 66:74] = 255
# IQ3_XXS's 256 points over 4 blocks, IQ2_S's 1024 over 32 (qh = the block's high bits four times) and IQ2_XXS's 256
# over 8, all at d = 1; the two XXS types' sign words count through every 7-bit field value.
xxs3 = np.zeros((4, 98), np.uint8)
xxs3[:, 1] = 0x3c
xxs3[:, 2:66] = np.arange(256).reshape(4, 64)
xxs3[:, 66:] = (np.arange(128) * 37 & 255).reshape(4, 32)
iq2s = np.zeros((32, 82), np.uint8)
iq2s[:, 1] = 0x3c
iq2s[:, 2:34] = np.arange(1024).reshape(32, 32) & 255
iq2s[:, 34:66] = np.arange(1024).reshape(32, 32) * 37 & 255
iq2s[:, 66:74] = (np.arange(32) // 8 * 0x55)[:, None]
iq2s[:, 74:] = np.arange(256).reshape(32, 8)
xxs2 = np.zeros((8, 66), np.uint8)
xxs2[:, 1] = 0x3c
for i in range(64):
    xxs2[i // 8, 2 + i % 8 * 8:6 + i % 8 * 8] = np.arange(4 * i, 4 * i + 4)
    xxs2[i // 8, 6 + i % 8 * 8:10 + i % 8 * 8] = np.arange(4 * i, 4 * i + 4) * 37 & 255
# IQ2_XS's 512 points over 16 blocks, the 7 bits above each index counting too; IQ1_S's 2048 over 64, by index.
xs2 = np.zeros((16, 74), np.uint8)
xs2[:, 1] = 0x3c
q = np.arange(512)
xs2[:, 2:66] = (q | (q * 37 & 127) << 9).astype("<u2").view(np.uint8).reshape(16, 64)
xs2[:, 66:] = (np.arange(128) * 37 & 255).reshape(16, 8)
s1 = np.zeros((64, 50), np.uint8)
s1[:, 1] = 0x3c
s1[:, 2:34] = np.arange(2048).reshape(64, 32) & 255
s1[:, 34:] = (np.arange(512) // 64 * 0x249 | (np.arange(512) & 15) << 12).astype("<u2").view(np.uint8).reshape(64, 16)
for name, qt, blocks in (("IQ3_S", T.IQ3_S, iq3), ("IQ3_XXS", T.IQ3_XXS, xxs3),
                         ("IQ2_S", T.IQ2_S, iq2s), ("IQ2_XXS", T.IQ2_XXS, xxs2),
                         ("IQ2_XS", T.IQ2_XS, xs2), ("IQ1_S", T.IQ1_S, s1)):
    y = quants.dequantize(blocks.reshape(1, -1), qt).astype("<f4")
    print(f"{name} table: 0x{fnv(y.tobytes()):016x}u")

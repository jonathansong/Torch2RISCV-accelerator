#!/usr/bin/env python3
"""hf_generic.argmax_blocks / argmax_combine (docs/device_argmax_design.md §3.1):
the combine of the block maxima equals argmax over the logits (the first
occurrence), with ties inside and across blocks and a padded last block.
    python3 compiler/tests/test_argmax_blocks.py
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend"))
from hf_generic import argmax_blocks, argmax_combine  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    bad = n = 0
    for V in (49152, 49155, 151936, 262144, 100, 16):
        for B in (16, 128, 512):
            for case in range(8):
                x = rng.standard_normal((2, V)).astype(np.float32)
                if case == 1:                      # ties across blocks: the first wins
                    x[:, [V // 3, V // 2, V - 1]] = 9.0
                elif case == 2:                    # a tie inside one block
                    x[:, [V // 2, V // 2 + 1]] = 9.0
                elif case == 3:                    # the maximum in the padded last block
                    x[:, V - 1] = 9.0
                elif case == 4:                    # all equal: index 0
                    x[:] = 1.5
                elif case == 5:                    # -0 and +0 as the maximum: the first
                    x[:] = -1.0
                    x[:, V // 4], x[:, V // 5] = -0.0, 0.0
                elif case == 6:                    # very negative values (below no padding)
                    x[:] = -3e38
                    x[:, V - 2 if V > 1 else 0] = -1e38
                bmax, bidx = argmax_blocks(torch.from_numpy(x), B)
                assert bidx.dtype == torch.int32 and bmax.shape[-1] == -(-V // B)
                got = argmax_combine(bmax.numpy(), bidx.numpy(), B)
                want = np.argmax(x, axis=-1)
                n += 1
                if not np.array_equal(got, want):
                    bad += 1
                    print(f"V {V} B {B} case {case}: {got} vs {want}")
    print(f"argmax_blocks: {n - bad}/{n} cases equal to argmax")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

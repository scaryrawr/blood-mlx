"""Validate the lazy GPU operations against MLX on two streams."""

import unittest

import blood_ops
import mlx.core as mx
import mlx.nn as nn


class StreamOps(unittest.TestCase):
    def test_lazy_graph(self):
        mx.random.seed(86)
        for stream in (mx.default_stream(mx.gpu), mx.new_stream(mx.gpu)):
            for dtype in (mx.float16, mx.bfloat16):
                with self.subTest(stream=stream, dtype=dtype), mx.stream(stream):
                    x = mx.random.normal((257, 1, 2048), dtype=dtype)[1:]
                    order = mx.arange(256, dtype=mx.uint32)[::-1]
                    order = mx.contiguous(order)
                    weights = mx.softmax(mx.random.normal((1, 32, 8)), axis=-1)
                    result = blood_ops.combine(x, order, weights)
                    expected = x[order].reshape(1, 32, 8, 2048).astype(mx.float32)
                    expected = mx.sum(expected * weights[..., None], axis=2)
                    gate = mx.random.normal((1, 32, 2048), dtype=dtype)
                    gated = blood_ops.gate(gate, result)
                    reference = nn.silu(gate) * result
                    del x, order, weights, gate
                    mx.eval(result, expected, gated, reference)
                    self.assertEqual(result.shape, (1, 32, 2048))
                    self.assertLess(
                        float(mx.max(mx.abs(result - expected)).item()), 0.01
                    )
                    self.assertTrue(mx.array_equal(gated, reference).item())

    def test_route_order_and_offset(self):
        x = mx.arange(36, dtype=mx.float16).reshape(9, 1, 4)[1:]
        order = mx.arange(7, -1, -1).astype(mx.uint32)
        weights = mx.array([[0.75, 0, 0, 0, 0, 0, 0, 0.25]], dtype=mx.float32)
        result = blood_ops.combine(x, order, weights)
        self.assertEqual(result.tolist(), [[25, 26, 27, 28]])

    def test_invalid_inputs(self):
        x = mx.ones((8, 1, 256), dtype=mx.float16)
        weights = mx.ones((1, 8))
        with self.assertRaises(ValueError):
            blood_ops.combine(x, mx.arange(8), weights)
        with self.assertRaises(ValueError):
            blood_ops.gate(x, mx.ones((8, 1, 252), dtype=mx.float16))
        with self.assertRaises(ValueError):
            blood_ops.gate(x, x.astype(mx.float32))
        bad = mx.full((8,), 8, dtype=mx.uint32)
        self.assertTrue(mx.all(mx.isnan(blood_ops.combine(x, bad, weights))).item())

    def test_weighted_contributions(self):
        rows = mx.arange(27, dtype=mx.bfloat16)[:, None]
        contributions = mx.contiguous(mx.broadcast_to(rows, (27, 256)))
        order = mx.arange(26, -1, -1).astype(mx.uint32)
        for dtype in (mx.float16, mx.bfloat16):
            residual = mx.full((3, 256), 0.5, dtype=dtype)
            out = blood_ops.reduce9(residual, contributions, order)
            self.assertEqual(out.dtype, dtype)
            self.assertEqual(
                out[:, 0].tolist(),
                [198.0 if dtype == mx.bfloat16 else 198.5, 117.5, 36.5],
            )


if __name__ == "__main__":
    unittest.main()

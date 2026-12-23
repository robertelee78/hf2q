"""Developer CPU checks. No renderer, external code, network or model required."""
from collections import deque
import json
import math
import unittest

import numpy as np
import torch

import adr070_synthetic_oracle as oracle
from adr070_oracle import draft, quant, reference, render, target, vision
from adr070_oracle.common import Weights, bf, compare


torch.set_num_threads(1)


class Numeric(unittest.TestCase):
    def test_all_finite_encodings_and_midpoints(self):
        # Different implementation of E4M3: native PyTorch dtype conversion.
        finite = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        compare(finite.numpy(), quant.E4)
        mid = (finite[:-1] + finite[1:]) / 2
        points = torch.cat([mid, finite, -mid, -finite])
        compare(points.to(torch.float8_e4m3fn).view(torch.uint8).numpy(), quant.nearest(points.numpy(), quant.E4))
        thresholds = np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], dtype='f')
        for sign in [1, -1]:
            codes = quant.nearest(sign * thresholds, quant.E2)
            self.assertEqual(list(codes), [c + (8 if sign < 0 else 0) for c in [0, 2, 2, 4, 4, 6, 6]])
        np.testing.assert_array_equal(quant.nearest(np.nextafter(thresholds, 9), quant.E2), np.arange(1, 8))
        np.testing.assert_array_equal(quant.nearest(np.nextafter(thresholds, 0), quant.E2), np.arange(7))

    def test_selector_not_sequential_or_four_on_tie(self):
        tape = {}
        oracle.edges(tape)
        x = tape['nv/inputs'][-1]
        self.assertEqual(int(tape['nv/error6'][-1, 0].view('I')), 0x3f280000)
        self.assertEqual(int(tape['nv/error4'][-1, 0].view('I')), 0x3f280000)
        self.assertEqual(tape['nv/scales'][-1, 0], 120)  # 256, not 384
        # Brute-force nearest with even codebook entries first, then a deliberately wrong fold.
        book = np.array([0, 1, 2, 4, .5, 1.5, 3, 6], dtype='f')
        error = {}
        for k in [4, 6]:
            nearest = book[np.argmin(abs(abs(x[:, None]) * k - book), axis=1)]
            delta = abs(abs(x) - nearest * np.float32(1536 / k) * np.float32(1 / 1536))
            error[k] = np.add.accumulate(delta)[-1]
        self.assertLess(error[4], error[6])
        self.assertEqual(tape['nv/codes'][0].tobytes(), b'\x80' * 8)  # negative zero high
        self.assertEqual(tape['nv/codes'][1].tobytes(), b'\x56' * 8)  # exact 1, .75 with factor 4
        self.assertEqual(tape['nv/encoder'][0, 0], np.finfo('f').max)
        self.assertEqual(tape['nv/inverse6'][0, 0], np.finfo('f').max)
        self.assertEqual(tape['nv/decoder'][2, 0].view('I'), 0x3e2d5555)
        self.assertEqual(tape['nv/outer'][2, 0].view('I'), 0x3e2d5556)

    def test_independent_multiblock_selector(self):
        # Independent torch oracle: brute-force distances and a binary reduction
        # over a different physical layout; no sharing of A's lookup helpers.
        x = torch.arange(-96, 96).reshape(3, 4, 16).float() / 64
        x[0, 1] = 0
        x[1, 2] *= 2**-24
        amax = x.abs().amax((1, 2))[:, None]
        encoder = torch.tensor(1536.) / amax
        decoder = torch.ones_like(amax) / encoder
        outer = amax * (1 / 1536)
        candidates = []
        for k in (6, 4):
            peak = x.abs().amax(-1)
            scales = (peak * (encoder * (1 / k))).clamp_max(448).to(torch.float8_e4m3fn)
            inv = (torch.ones_like(peak) / (scales.float() * decoder)).clamp_max(torch.finfo(torch.float32).max)
            book = torch.tensor([0., 1., 2., 4., .5, 1.5, 3., 6.])
            # Saturate before subtracting distances: a zero scale makes the
            # inverse F32_MAX and the distances would alias at large exponents.
            scaled = (x.abs().unsqueeze(-1) * inv[:, :, None, None]).clamp_max(6)
            nearest = (scaled - book).abs().argmin(-1)
            code = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])[nearest] + 8 * x.signbit()
            packed = (code[..., ::2] + 16 * code[..., 1::2]).byte()
            delta = (book[nearest] * scales.float()[..., None] * outer[..., None] - x.abs()).abs()
            while delta.size(-1) > 1:
                delta = delta.reshape(3, 4, -1, 2).sum(-1)
            candidates.append((scales.view(torch.uint8), packed, delta[..., 0]))
        six, four = candidates
        choice = four[2] < six[2]
        result = quant.activation(x.flatten(1).numpy(), True)
        compare(choice.numpy(), result['choose4'])
        compare(torch.where(choice, four[0], six[0]).numpy(), result['scales'])
        compare(torch.where(choice[:, :, None], four[1], six[1]).flatten(1).numpy(), result['codes'])
        for k, candidate in zip((6, 4), candidates):
            compare(candidate[2].numpy(), result[f'error{k}'])

    def test_mx_scale_power_and_subnormal(self):
        tape = {}
        oracle.edges(tape)
        self.assertEqual(tape['mx/scales'].flatten().tolist(), [0, 0, 127, 128])
        self.assertEqual(tape['mx/codes'][:, 0].tolist(), [0, 56, 126, 118])
        self.assertTrue(np.signbit(tape['mx/values'][:, 1]).all())
        tiny = np.zeros(32, dtype='f')
        tiny[0] = 2**-136
        self.assertEqual(quant.activation(tiny, False)['codes'][0], 1)
        for nv in (True, False):
            for bad in (np.nan, np.inf):
                with self.assertRaises(ValueError):
                    quant.activation(np.full(32, bad, dtype='f'), nv)

    def test_wire40_permutation_and_companion_order(self):
        packed = np.tile(np.arange(16, 256, 34, dtype='u1'), 4)
        scales = np.array([56, 0, 1, 126], dtype='u1')
        wire = quant.wire40(packed, scales)
        self.assertEqual(wire.tobytes(), scales.tobytes() + bytes.fromhex('8091a2b3c4d5e6f7') * 4)
        other = np.full_like(packed, 0xBA)
        rows = np.array([[packed, other], [other, packed]]).reshape(2, -1)
        factors = np.array([[scales, scales[::-1]], [scales[::-1], scales]]).reshape(2, -1)
        first = wire.tobytes()
        second = scales[::-1].tobytes() + bytes.fromhex('aabb') * 16
        self.assertEqual(quant.wire40(rows, factors).tobytes(), first + second + second + first)
        x = quant.decode(packed, scales, amax=5., denominator=1536.)
        self.assertEqual(x[2].view('I'), 0x3b555555)
        self.assertEqual(x[8].view('I'), 0x80000000)
        adapted = np.float32(5) * np.float32(2688 / 1536) * np.float32(1 / 2688)
        self.assertEqual(adapted.view('I'), 0x3b555556)
        for bad in (127, 128, 255):
            with self.assertRaises(ValueError):
                quant.decode(packed, np.full(4, bad, 'u1'), amax=1., denominator=1.)
        for a, d in ((1., 0.), (-1., 1.), (np.inf, 1.), (1., None)):
            with self.assertRaises(ValueError):
                quant.decode(packed, scales, amax=a, denominator=d)
        for code, scale in ((127, 0), (255, 0), (1, 255), (126, 254)):
            with self.assertRaises((ValueError, FloatingPointError)):
                quant.decode(np.full(32, code, 'u1'), np.array([scale], 'u1'))

    def test_header_conflict_is_not_general_permission(self):
        groups, entries = [], {}
        for kind, indices in [('nvfp4', range(20)), ('mxfp8', range(20, 24))]:
            nv = kind == 'nvfp4'
            group = dict(compute_dtype=kind, weight_block_shape=[1, 16] if nv else [32, 32],
                         tensors=[], required_activation_quantization={})
            groups.append(group)
            for p in indices:
                for matrix, cols in [('w13', 2304), ('w2', 1152)]:
                    name = f'model.llm.layers.{p}.mlp.experts.{matrix}_weight'
                    group['tensors'].append(name)
                    entries[name] = dict(dtype='U8' if nv else 'F8_E4M3', shape=[128, 2304, cols // 2 if nv else cols])
                    entries[name + '_scale'] = dict(dtype='F8_E4M3' if nv else 'U8', shape=[128, 2304, cols // (16 if nv else 32)])
                    if nv:
                        entries[name + '_amax'] = dict(dtype='F32', shape=[128])
                        entries[name + '_outer_scale_denominator'] = dict(dtype='F32', shape=[1])
        config = dict(model=dict(parameter_groups=groups))
        reference.geometry(entries, config, reference.REV)
        with self.assertRaises(ValueError):
            reference.geometry(entries, config, 'another revision')
        entries[name + '_scale']['shape'][1] = 72
        with self.assertRaisesRegex(ValueError, 'geometry'):
            reference.geometry(entries, config, reference.REV)


class Target(unittest.TestCase):
    def test_routing_bias_selection_not_weight_and_raw_gate(self):
        ids, weights = target.route(torch.zeros(128), torch.zeros(128))
        self.assertEqual(ids.tolist(), list(range(8)))
        torch.testing.assert_close(weights, torch.ones(8))
        logits, bias = torch.zeros(128), torch.zeros(128)
        logits[-1], bias[-1] = -math.log(3), .5
        ids, weights = target.route(logits, bias)
        self.assertEqual(ids.tolist(), [127, *range(7)])
        self.assertAlmostEqual(float(weights[1]), 2 * float(weights[0]))
        x = torch.tensor([9., 32., -2., 3.])
        expected = [4 * math.tanh(g / 4) / (1 + math.exp(-g)) * 25 * math.tanh(u / 25) for g, u in [(9, 32), (-2, 3)]]
        torch.testing.assert_close(target.swiglu(x), bf(torch.tensor(expected)), rtol=0, atol=0)
        y = target.head(torch.ones(1), torch.tensor([[30.], [30.], [1e5]]), 2)
        self.assertEqual(y.argmax().item(), 0)
        self.assertAlmostEqual(float(y[0]), 30 * math.tanh(1), places=5)

    def test_tap_orientation_and_dynamic_carry(self):
        taps = torch.arange(1, 5).float()[:, None]
        history = deque(maxlen=4)
        for i in range(1, 6):
            value = target.convolve(history, torch.tensor([float(i)]), taps)
        self.assertEqual(value.item(), bf(torch.tensor((2 + 6 + 12 + 20 + 5) / math.sqrt(5))).item())
        history.clear()
        for i in range(1, 6):
            value = target.convolve(history, torch.tensor([float(i)]), taps, torch.tensor([[1., 0., 0., 0.]]))
        self.assertEqual(value.item(), bf(torch.tensor((10 + 8 + 9 + 8 + 5) / 3)).item())

    def test_log_floor_bias_reach_and_sink(self):
        self.assertEqual(target.tau(8191), 1.)
        self.assertGreater(target.tau(8192), 1.)
        self.assertAlmostEqual(float(target.tau(16383)), 1 + .1 * math.log(2), places=6)
        profiles = torch.arange(1, 1025).float()[None]
        bias = target.relative_bias(profiles, 1025)
        self.assertEqual(bias[0, [0, 1, -1]].tolist(), [0, 1024, 1])
        tape = {}
        target.attention(Weights('sink'), target.Shape(), [torch.zeros(32)] * 3, target.Cache(False), tape, 'sink')
        self.assertTrue((tape['sink/probability'] == .5).all())
        for global_layer, expected in [(False, 1), (True, 0)]:
            cache = target.Cache(global_layer)
            for i in range(1025):
                cache.append(i, i)
            self.assertEqual(cache.kv[0][0], expected)

    def test_all_passes_depth_restart_taps_and_histories(self):
        tape = {}
        _, taps = target.target(tape, tokens=(4, 8))
        slots = [*range(18), *range(24, 48), *range(18, 24)]
        physical = [*range(6), *list(range(6, 18)) * 3, *range(18, 24)]
        paths = []
        for v, (p, slot) in enumerate(zip(physical, slots)):
            cycle = (v - 6) // 12 + 1 if 6 <= v < 42 else 0
            path = f'target1/visit{v:02}.p{p}.pass{cycle}.slot{slot}'
            paths.append(path)
            self.assertEqual(tape[path + '/cursor'], 2)
            self.assertEqual(tape[path + '/blocks'], (p + 5) // 6)
            for i in range(4):
                suffix = f'/history/{i}'
                prev = path.replace('target1', 'target0') + suffix
                compare(tape[prev][0], tape[path + suffix][0])
        for v in (18, 30):
            compare(tape[paths[6] + '/live'], tape[paths[v] + '/live'])
            compare(tape[paths[v - 6] + '/live'], tape[paths[v] + '/bank'][0])
            compare(tape[paths[v - 1] + '/output'], tape[paths[v] + '/bank'][1])
            self.assertFalse(np.array_equal(tape[paths[v - 1] + '/output'], tape[paths[v] + '/live']))
            self.assertFalse(np.array_equal(tape[paths[v - 12] + '/history/0'], tape[paths[v] + '/history/0']))
        for i, v in enumerate((5, 23, 41)):
            compare(taps[1, i].numpy(), tape[paths[v] + '/live'])
            self.assertFalse(np.array_equal(taps[1, i], tape[paths[v] + '/depth'][0]))
        self.assertFalse(np.array_equal(taps[1, 3], tape[paths[47] + '/output']))

    def test_depth_with_independent_softmax_and_gate(self):
        bank = [torch.tensor([1., 0.]), torch.tensor([0., 1.])]
        q = torch.tensor([[1., 0.], [0., -1.]])
        factor = 1 / math.sqrt(.5 + 1e-6)
        p = 1 / (1 + math.exp(-factor / math.sqrt(2)))
        torch.testing.assert_close(target.depth(q, bank), torch.tensor([[p, 1-p], [p, 1-p]]) * factor)
        w = Weights('message')
        w.tensors.update({'g.down': torch.tensor([[1., 0., 0., 1.]]), 'g.forget': torch.tensor([[.5], [0.]]),
                          'g.gain': torch.tensor([[0.], [-.25]])})
        expected = torch.tensor([1 - math.tanh(factor), math.tanh(-.5 * factor)])
        torch.testing.assert_close(target.message_gate(w, 'g', *bank, 1), expected)


class MediaAndDraft(unittest.TestCase):
    def test_native_alpha_pad_order(self):
        image = torch.zeros(9, 41, 4, dtype=torch.uint8)
        image[8, 8] = torch.tensor([255, 0, 99, 128])
        blocks, grid = vision.pixels(image)
        self.assertEqual(grid, (1, 1, 2))
        values = torch.stack([blocks[0, 0, 0], blocks[0, 0, 8], blocks[0, 8, 8], blocks[1, 0, 1]])
        # Independent integer alpha, including the blue channel's upward rounding.
        self.assertEqual((values * 127.5 + 127.5).round().int().tolist(),
                         [[204] * 3, [153] * 3, [230, 102, 151], [-1] * 3])
        self.assertLess(blocks[1, 0, 1, 0], -1.)

    def test_grid_interpolation_rotary_and_splice(self):
        coords = vision.positions(1, 2)
        self.assertEqual(coords[:5].tolist(), [[0, 0], [0, 1], [1, 0], [1, 1], [0, 2]])
        table = torch.arange(1024).float()[:, None]
        self.assertEqual(vision.interpolate(table, coords, 1, 2)[0].item(), 243.5)
        self.assertEqual(vision.interpolate(table, vision.positions(32, 32), 32, 32)[0].item(), 0.)
        q = torch.tensor([[[1., 0., 1., 0.]]]).repeat(2, 1, 1)
        out = vision.rotate(q, torch.tensor([[0, 0], [2, 1]]))
        self.assertEqual(out[0].tolist(), q[0].tolist())
        self.assertEqual(out[1, 0].tolist(), bf(torch.tensor([math.cos(1), math.sin(1), math.cos(2), math.sin(2)])).tolist())
        ids = [9, 200005, 200054, 200010, 200005, 200054, 200010, 8]
        text = torch.arange(len(ids))[:, None]
        images = [torch.tensor([[9], [10]]), torch.tensor([[11]])]
        expanded, values = vision.splice(ids, text, images)
        self.assertEqual(expanded.count(200054), 3)
        self.assertEqual(values.flatten().tolist(), [0, 1, 9, 10, 3, 4, 11, 6, 7])
        with self.assertRaises(ValueError):
            vision.splice(ids, text, images[::-1][:1])

    def test_draft_local_vs_global_and_rotated_offset(self):
        w = Weights('contexts')
        ctx = w('feature', 1025, 32)
        altered = ctx.clone()
        altered[0] *= -10
        for local in (True, False):
            k, v = draft.context_kv(w, ctx, local, 2, 8)
            k2, v2 = draft.context_kv(w, altered, local, 2, 8)
            self.assertEqual(torch.equal(k, k2), local)
            self.assertEqual(torch.equal(v, v2), local)
            if local:
                raw = w.norm('k_norm_ctx', w.linear('k_ctx', ctx[1:], 16).view(-1, 2, 8))
                self.assertFalse(torch.equal(k, draft.rope(raw, 0)))

    def test_markov_rounding_fold_and_recurrence(self):
        # F32 dot loses the middle term, while the pre-fold F64 dot retains it.
        h = torch.ones(1, 3)
        p = torch.tensor([[2.**25], [1.], [-2.**25]])
        folded, bias = draft.fold(h, p, p[:, 0])
        self.assertEqual((folded.item(), bias.item()), (1., 1.))
        previous = torch.tensor([.75, -.125])
        raw = torch.tensor([.123, -.35, .75, .55, .81, -.002])
        result, latent = draft.recurrence(raw, previous)
        gate, candidate, output = raw.bfloat16().chunk(3)
        gate = gate.sigmoid()
        manual = gate * previous.bfloat16() + (1 - gate) * candidate.tanh()
        self.assertEqual(result.tolist(), manual.float().tolist())
        self.assertEqual(latent.tolist(), output.tanh().float().tolist())
        gate, candidate, _ = raw.chunk(3)
        self.assertFalse(torch.equal(result, bf(gate.sigmoid() * previous + (1-gate.sigmoid()) * candidate.tanh())))


class ServingAndDiagnostics(unittest.TestCase):
    def test_canonical_ids_literals_and_rejections(self):
        history, tools = render.examples()
        result = render.canonicalize(history)
        self.assertEqual([m['name'] for m in result[-2:]], ['stat', 'read'])
        spans = render.spans(result, tools)
        self.assertEqual(spans.count(render.CALL), 2)
        self.assertEqual(spans.count(render.EOS), 1)
        self.assertNotIn(render.PATCH, spans)
        self.assertEqual(render.effort('max'), .99)
        for value in (True, -.1, 1, 'foo', float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                render.effort(value)
        with self.assertRaises(ValueError):
            render.canonicalize(history + [history[-1]])
        with self.assertRaises(ValueError):
            render.canonicalize([{'role': 'x'}])
        for malformed in ['[]', '{', '"{}"', '{"a":1,"a":2}', '{"x":NaN}']:
            history[2]['tool_calls'][0]['function']['arguments'] = malformed
            with self.assertRaises(ValueError):
                render.canonicalize(history)

    def test_diagnostic_localization(self):
        # Exercise the comparison path, not just candidate-side predicates.
        tape = {}
        expected = oracle.compute(tape, False, None)
        frozen = json.loads(oracle.NUMERIC.read_bytes())
        for name, digest in expected['digests'].items():
            compare(frozen['digests'][name], digest, name)
        base = 'target2/visit23.p11.pass2.slot29/'
        for name in [base + 'cursor', base + 'moe/ids', base + 'moe/w13/scales', base + 'messages',
                     'nv/error6', 'image0/position', 'splice/embeddings', 'draft-long/markov/step2/state']:
            changed = tape[name].copy()
            changed.flat[0] += 1
            with self.assertRaisesRegex(ValueError, name.replace('.', r'\.')):
                compare({name: tape[name]}, {name: changed})
        with self.assertRaisesRegex(ValueError, 'bridge'):
            compare({'bridge': [200003]}, {'bridge': [200001]})
        with self.assertRaisesRegex(ValueError, 'parser'):
            compare({'parser': ['read']}, {'parser': ['stat']})


if __name__ == '__main__':
    unittest.main()

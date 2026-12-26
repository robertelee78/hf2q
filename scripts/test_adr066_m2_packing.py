"""CPU-only scalar-ring value simulations; no model weights or layer claims.

The reference writes each token into its scalar ring slot, moving that slot to
its oldest-first traversal's end. It gathers actual cache values, not source
text or the implementation's address arithmetic.
"""
from dataclasses import FrozenInstanceError
import unittest
from unittest.mock import patch

import torch

from adr066_m2_oracle.packing import PackedSlots, pack


def native_row(position, prefix, window, ratio, topk, selected=None):
    """Original start-zero chronological window and sorted compressed selection."""
    start = max(0, position - window + 1)
    ids = [key if key <= position else -1
           for key in range(start, start + min(prefix, window))]
    if ratio:
        width = min(topk, prefix // ratio)
        visible = (position + 1) // ratio
        selected = list(range(min(width, visible))) if selected is None else selected
        ids += [prefix + key if key >= 0 else -1 for key in selected]
        ids += [-1] * (min(prefix // ratio, topk) - len(selected))
    return torch.tensor([[ids]], dtype=torch.int32)


def scalar_cache(prefix_values, position, window):
    """Simulate original one-token writes and oldest-first slot traversal."""
    ring = torch.zeros((1, window, prefix_values.shape[-1]), dtype=prefix_values.dtype)
    order = list(range(window))
    filled = set()
    for token in range(position + 1):
        slot = token % window
        ring[0, slot].copy_(prefix_values[0, token])
        order.remove(slot)
        order.append(slot)
        filled.add(slot)
    if position == 0:
        return ring[:, :1].clone(), [0]
    return ring, [slot if slot in filled else -1 for slot in order]


def gather(cache, row):
    """Materialize precisely ordered values, with zero at each invalid slot."""
    ids = row.reshape(-1).long()
    return cache[:, ids.clamp_min(0)].masked_fill((ids < 0)[None, :, None], 0)


class CanonicalPackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def assert_scalar_values(self, position, prefix, window, ratio, topk, selected=None):
        native = native_row(position, prefix, window, ratio, topk, selected)
        original = native.clone()
        packed = pack(native, query_position=position, prefix_tokens=prefix,
                      window_size=window, compress_ratio=ratio, index_topk=topk)
        # Distinct raw values expose wrong addresses even across ring wraparound.
        values = torch.arange(prefix * 3, dtype=torch.int32).reshape(1, prefix, 3) + 1
        compressed_count = prefix // ratio if ratio else 0
        compressed = -torch.arange(compressed_count * 3, dtype=torch.int32).reshape(1, compressed_count, 3) - 1
        ring, ordered_slots = scalar_cache(values, position, window)
        visible = (position + 1) // ratio if ratio else 0
        scalar_count = min(topk, visible)
        native_window = min(prefix, window)
        compressed_ids = native[0, 0, native_window:native_window + scalar_count].tolist()
        expected_ids = ordered_slots + [len(ordered_slots) + key - prefix if key >= 0 else -1
                                        for key in compressed_ids]
        scalar_ids = torch.tensor([[expected_ids]], dtype=torch.int32)
        scalar_join = torch.cat([ring, compressed[:, :visible]], dim=1)
        whole_join = torch.cat([values, compressed], dim=1)
        expected = gather(scalar_join, scalar_ids)
        actual = gather(whole_join, packed.physical)
        self.assertTrue(torch.equal(packed.canonical, scalar_ids))
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(packed.physical < 0, scalar_ids < 0))
        # Compare each native 64-slot tile, including a zero-padded last tile.
        for start in range(0, actual.shape[1], 64):
            actual_tile = torch.zeros((1, 64, 3), dtype=actual.dtype)
            expected_tile = torch.zeros_like(actual_tile)
            count = min(64, actual.shape[1] - start)
            actual_tile[:, :count] = actual[:, start:start + 64]
            expected_tile[:, :count] = expected[:, start:start + 64]
            self.assertTrue(torch.equal(actual_tile, expected_tile))
        self.assertEqual(packed.window_width, 1 if position == 0 else window)
        self.assertEqual(packed.visible_compressed, visible)
        self.assertTrue(torch.equal(native, original))
        self.assertEqual(packed.physical.dtype, torch.int32)
        self.assertEqual(packed.canonical.dtype, torch.int32)
        self.assertEqual(packed.physical.device.type, 'cpu')
        self.assertEqual(packed.canonical.device.type, 'cpu')
        return packed

    def test_original_scalar_ring_values_at_all_requested_boundaries(self):
        positions = (0, 1, 63, 64, 65, 126, 127, 128, 129, 254, 255, 256, 257)
        for prefix in (67, 129, 259):
            for position in positions:
                if position >= prefix:
                    continue
                for ratio in (0, 1, 2):
                    for topk in (0, 3, 300):
                        with self.subTest(prefix=prefix, p=position, ratio=ratio, topk=topk):
                            self.assert_scalar_values(position, prefix, 128, ratio, topk)

    def test_first_query_compressed_key_immediately_follows_single_window_slot(self):
        packed = self.assert_scalar_values(0, 259, 128, 1, 7)
        self.assertEqual(packed.physical.tolist(), [[[0, 259]]])
        self.assertEqual(packed.canonical.tolist(), [[[0, 1]]])
        packed = self.assert_scalar_values(0, 259, 128, 2, 7)
        self.assertEqual(packed.physical.tolist(), [[[0]]])
        self.assertEqual(packed.canonical.tolist(), [[[0]]])

    def test_short_prefix_still_uses_full_scalar_window_after_first_query(self):
        packed = self.assert_scalar_values(1, 3, 128, 2, 9)
        self.assertEqual(packed.physical[0, 0, :128].tolist(), [-1] * 126 + [0, 1])
        self.assertEqual(packed.canonical[0, 0, -1].item(), 128)
        for position in range(9):
            self.assert_scalar_values(position, 9, 1, 2, 2)
            self.assert_scalar_values(position, 9, 4, 2, 2)

    def test_source_masked_reachable_ids_reenter_topk_without_membership_repair(self):
        # Only key 2 is a candidate. Stable source selection still returns
        # reachable 0, 1, 3 from the masked -inf tie when requesting four keys.
        scores = torch.tensor([-torch.inf, -torch.inf, 5., -torch.inf,
                               -torch.inf, -torch.inf, -torch.inf])
        selected = torch.argsort(scores, descending=True, stable=True)[:4].sort().values.tolist()
        self.assertEqual(selected, [0, 1, 2, 3])
        packed = self.assert_scalar_values(4, 7, 4, 1, 4, selected)
        self.assertEqual(packed.physical[0, 0, 4:].tolist(), [7, 8, 9, 10])

    def test_duplicate_and_invalid_compressed_slots_survive_cutoff_and_tiles(self):
        packed = self.assert_scalar_values(64, 259, 128, 1, 7, [0, 0, 2, -1, -1, -1, -1])
        self.assertEqual(packed.canonical[0, 0, 128:].tolist(), [128, 128, 130, -1, -1, -1, -1])
        self.assert_scalar_values(1, 259, 128, 1, 7, [0, -1])
        self.assert_scalar_values(64, 259, 128, 2, 70, [-1] * 32)

    def test_independent_owned_buffers_and_frozen_metadata(self):
        native = native_row(1, 7, 4, 1, 3)
        packed = pack(native, query_position=1, prefix_tokens=7, window_size=4,
                      compress_ratio=1, index_topk=3)
        self.assertIsInstance(packed, PackedSlots)
        self.assertIsNone(packed.physical._base)
        self.assertIsNone(packed.canonical._base)
        self.assertEqual(len({native.data_ptr(), packed.physical.data_ptr(), packed.canonical.data_ptr()}), 3)
        canonical, source = packed.canonical.clone(), native.clone()
        packed.physical.fill_(99)
        self.assertTrue(torch.equal(packed.canonical, canonical))
        self.assertTrue(torch.equal(native, source))
        native.fill_(-1)
        self.assertTrue(torch.equal(packed.canonical, canonical))
        with self.assertRaises(FrozenInstanceError):
            packed.window_width = 99

    def test_noncontiguous_input_is_read_without_mutation(self):
        native = native_row(129, 259, 128, 2, 7)
        backing = torch.full((1, 1, native.shape[-1] * 2), -99, dtype=torch.int32)
        backing[..., ::2].copy_(native)
        view = backing[..., ::2]
        before = backing.clone()
        packed = pack(view, query_position=129, prefix_tokens=259, window_size=128,
                      compress_ratio=2, index_topk=7)
        expected = pack(native, query_position=129, prefix_tokens=259, window_size=128,
                        compress_ratio=2, index_topk=7)
        self.assertTrue(torch.equal(packed.physical, expected.physical))
        self.assertTrue(torch.equal(packed.canonical, expected.canonical))
        self.assertTrue(torch.equal(backing, before))

    def test_window_order_invalid_ids_and_compressed_bounds_reject_before_output_allocation(self):
        args = dict(query_position=2, prefix_tokens=9, window_size=4, compress_ratio=2, index_topk=4)
        valid = native_row(2, 9, 4, 2, 4)
        cases = []
        for column, value in ((0, 1), (3, 3), (4, -2), (4, 8), (4, 10), (4, 13), (5, 9)):
            row = valid.clone()
            row[0, 0, column] = value
            cases.append(row)
        cases.extend((valid[..., :-1], torch.cat([valid, valid[..., :1]], dim=-1)))
        with patch('adr066_m2_oracle.packing.torch.empty', side_effect=AssertionError('allocated')), \
                patch('adr066_m2_oracle.packing.torch.empty_like', side_effect=AssertionError('allocated')):
            for row in cases:
                with self.subTest(row=row.tolist()), self.assertRaises(ValueError):
                    pack(row, **args)

    def test_compressed_order_and_invalid_suffix_are_source_order_not_a_new_sort(self):
        args = dict(query_position=5, prefix_tokens=9, window_size=4, compress_ratio=1, index_topk=4)
        for selected in ([2, 0, 1, 3], [0, -1, 2, -1]):
            native = native_row(5, 9, 4, 1, 4, selected)
            with self.subTest(selected=selected), self.assertRaisesRegex(ValueError, 'ascending source order'):
                pack(native, **args)

    def test_bad_types_shapes_devices_and_geometry_reject_before_output_allocation(self):
        args = dict(query_position=1, prefix_tokens=7, window_size=4, compress_ratio=1, index_topk=3)
        native = native_row(1, 7, 4, 1, 3)
        cases = [(None, args, TypeError), (native.tolist(), args, TypeError),
                 (native.long(), args, TypeError), (native.bool(), args, TypeError),
                 (native.float(), args, TypeError), (native.to('meta'), args, TypeError)]
        for shape in ((7,), (1, 7), (1, 1, 1, 7), (2, 1, 7), (1, 2, 7)):
            cases.append((torch.zeros(shape, dtype=torch.int32), args, ValueError))
        for name in args:
            for value in (True, False, 1.0, '1', torch.tensor(1)):
                cases.append((native, dict(args, **{name: value}), TypeError))
        for name, value in (('query_position', -1), ('query_position', 7), ('prefix_tokens', 0),
                            ('prefix_tokens', -1), ('window_size', 0), ('window_size', -1),
                            ('compress_ratio', -1), ('index_topk', -1), ('prefix_tokens', 2**31)):
            cases.append((native, dict(args, **{name: value}), ValueError))
        with patch('adr066_m2_oracle.packing.torch.empty', side_effect=AssertionError('allocated')), \
                patch('adr066_m2_oracle.packing.torch.empty_like', side_effect=AssertionError('allocated')):
            for row, parameters, error in cases:
                with self.subTest(parameters=parameters, error=error), self.assertRaises(error):
                    pack(row, **parameters)


if __name__ == '__main__':
    unittest.main()

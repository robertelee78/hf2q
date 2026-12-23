"""Negative controls for ADR-070 image content and request isolation."""
from io import BytesIO
import unittest

from PIL import Image, ImageFont

from adr070_images import FONT, cases, ink, inspect, render


class ImageControls(unittest.TestCase):
    def test_pixel_corruption(self):
        font = ImageFont.truetype(str(FONT), 72, layout_engine=ImageFont.Layout.BASIC)
        glyphs = {ink(str(i), font).tobytes(): str(i) for i in range(10)}

        def read(image):
            stream = BytesIO()
            image.save(stream, 'PNG')
            with Image.open(stream) as png:
                return inspect(png, glyphs)

        original = render('700004', True, font)
        self.assertEqual(read(original), {'image_ocr': '700004', 'spatial': 'blue'})
        for point in [(160, 240), (480, 240), (50, 50)]:
            with self.subTest(point=point):
                damaged = original.copy()
                damaged.putpixel(point, (0, 255, 0))
                with self.assertRaises(ValueError):
                    read(damaged)

    def test_reversed_images_change_answers_not_instructions(self):
        media = {'a': {'answers': {'image_ocr': '700004', 'spatial': 'blue'}},
                 'b': {'answers': {'image_ocr': '299995', 'spatial': 'red'}}}
        forward = list(cases(['a', 'b'], media))
        reverse = list(cases(['b', 'a'], media))
        self.assertEqual([answer for _, _, answer in reverse], [
            '299995 700004', {'first': '299995', 'second': '700004'}, 'red blue'])
        for (_, first, stale), (_, second, expected) in zip(forward, reverse):
            self.assertNotEqual(stale, expected)
            parts = second['messages'][0]['content']
            self.assertEqual(parts[0], first['messages'][0]['content'][0])
            self.assertEqual([part['sha256'] for part in parts[1:]], ['b', 'a'])
            for number in ('700004', '299995'):
                self.assertNotIn(number, str(second))

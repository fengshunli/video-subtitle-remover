from backend.inpaint.caption_auto.caption_texture import outlined_ink, restore_plate_grain
from backend.inpaint.caption_auto.caption_reference import restore_visible_background
from backend.inpaint.caption_auto.caption_layout import StableComposite
import unittest
import cv2
import numpy as np
from backend.inpaint.caption_auto.caption_texture import blend_opaque_plate, caption_shadow, clipped_descenders, overlapping_descenders

class TestBoundary(unittest.TestCase):
    def test_plate_grain_needs_clear_matching_texture_and_respects_mask(self):
        rng = np.random.default_rng(17)
        texture = rng.normal(132, 13, (180, 220)).clip(0, 255).astype(np.uint8)
        scene = cv2.cvtColor(texture, cv2.COLOR_GRAY2RGB)
        x, y, w, h = 44, 75, 94, 30
        component = np.full((h, w), 255, np.uint8)
        component[:3, :7] = 0
        hidden = np.zeros(scene.shape[:2], np.uint8)
        hidden[y:y+h, x:x+w] = component
        frame = scene.copy()
        frame[hidden != 0] = 0
        fill = np.full((h, w, 3), 132, np.float32)
        recovered = restore_plate_grain(frame, hidden, (x,y,w,h), component, fill)
        self.assertGreater(recovered[8:-8, 8:-8].std(), 5)
        np.testing.assert_array_equal(recovered[component == 0], fill[component == 0])
        # Other detected captions occupy both potential donors.
        hidden[:y-10] = hidden[y+h+10:] = 255
        np.testing.assert_array_equal(restore_plate_grain(frame, hidden, (x,y,w,h), component, fill), fill)
        hidden[:] = 0
        hidden[y:y+h, x:x+w] = component
        flat = np.full_like(scene, 132)
        np.testing.assert_array_equal(restore_plate_grain(flat, hidden, (x,y,w,h), component, fill), fill)

    def test_opaque_plate_mask_keeps_dim_saturated_letters_next_to_white_letters(self):
        rgb = np.full((110, 410, 3), (135, 102, 85), np.uint8)
        selected = np.zeros(rgb.shape[:2], np.uint8)
        selected[20:90, 6:400] = 255
        text = np.zeros_like(selected)
        for word, x, colour in [('PICAN', 15, (239, 90, 9)), ('Y PSORIASIS', 140, (248, 248, 248))]:
            cv2.putText(rgb, word, (x, 70), cv2.FONT_HERSHEY_DUPLEX, 1., (7, 7, 7), 6)
            cv2.putText(rgb, word, (x, 70), cv2.FONT_HERSHEY_DUPLEX, 1., colour, 3)
            if x == 15:
                cv2.putText(text, word, (x, 70), cv2.FONT_HERSHEY_DUPLEX, 1., 255, 3)
        ink = outlined_ink(rgb, selected, 1280)
        self.assertIsNotNone(ink)
        self.assertTrue(np.all(ink[text != 0] != 0))
        self.assertFalse(ink[selected == 0].any())

    def test_opaque_plate_repairs_flat_mixed_words_only_with_outlined_ink(self):
        rng = np.random.default_rng(48)
        yy, xx = np.indices((180, 350))
        shade = 128 + xx*.12 + rng.normal(0, 3.2, xx.shape)
        clean = np.repeat(shade[:, :, None], 3, axis=2).astype(np.uint8)
        mask = np.zeros(clean.shape[:2], np.uint8)
        mask[59:114, 34:300] = 255
        source = clean.copy()
        for word, pos, color in [('PAIN', 40, (248, 248, 248)), ('AREA', 156, (249, 124, 13))]:
            cv2.putText(source, word, (pos, 99), cv2.FONT_HERSHEY_DUPLEX, 1.3, (8, 8, 8), 7)
            cv2.putText(source, word, (pos, 99), cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 3)
        fallback = clean.copy()
        fallback[mask != 0] = 185
        output = fallback.copy()
        blend_opaque_plate(source, output, mask)
        self.assertLess(cv2.absdiff(clean, output)[mask != 0].mean(),
                        .35 * cv2.absdiff(clean, fallback)[mask != 0].mean())
        np.testing.assert_array_equal(output[mask == 0], fallback[mask == 0])
        # The same words can be split into separate OCR boxes on the next frame.
        separate = mask.copy()
        separate[:, 149:156] = 0
        split_output = fallback.copy()
        blend_opaque_plate(source, split_output, separate)
        self.assertLess(cv2.absdiff(clean, split_output)[separate != 0].mean(),
                        .35 * cv2.absdiff(clean, fallback)[separate != 0].mean())
        np.testing.assert_array_equal(split_output[separate == 0], fallback[separate == 0])
        # Keep an already textured reconstruction, even with the same caption.
        output[:] = clean
        self.assertFalse(blend_opaque_plate(source, output, mask))
        np.testing.assert_array_equal(output, clean)
        # Colourful objects lacking the two black-outlined glyph colours are ineligible.
        source[np.max(source, axis=2) < 73] = 130
        output[:] = fallback
        self.assertFalse(blend_opaque_plate(source, output, mask))
        np.testing.assert_array_equal(output, fallback)

    def test_opaque_plate_preserves_texture_across_rows_without_copying_ink(self):
        yy, xx = np.indices((160, 240))
        field = 142 + 6*np.sin(xx/4) + 3*np.sin(yy/3) + 2*np.cos((xx+yy)/3)
        clean = np.repeat(field[:, :, None], 3, axis=2).astype(np.uint8)
        mask = np.zeros(clean.shape[:2], np.uint8)
        mask[48:108, 53:184] = 255
        source = clean.copy()
        source[mask != 0] = 9
        cv2.putText(source, "AREA", (62, 93), cv2.FONT_HERSHEY_DUPLEX, 1.35, (245, 245, 245), 3)
        output = source.copy()
        output[mask != 0] = 142
        blend_opaque_plate(source, output, mask)
        interior = np.s_[66:94, 75:161]
        vertical = np.abs(np.diff(output[interior].astype(np.float32), axis=0)).mean()
        self.assertGreater(vertical, .32)
        self.assertLess(np.abs(output[interior].astype(int) - 142).max(), 16)
        np.testing.assert_array_equal(output[mask == 0], source[mask == 0])

    def test_opaque_plate_requests_context_only_on_softly_shaded_surfaces(self):
        mask = np.zeros((110, 210), np.uint8)
        mask[37:71, 49:157] = 255
        yy, xx = np.indices(mask.shape)
        for texture, expected in ((False, [(49, 37, 108, 34)]), (True, [])):
            field = np.where((xx//2 + yy//2) % 2, 70, 185) if texture else 90 + xx//4
            source = np.repeat(field[:, :, None], 3, axis=2).astype(np.uint8)
            source[mask != 0] = 10
            cv2.putText(source, "AREA", (57, 62), cv2.FONT_HERSHEY_DUPLEX, .8, (250, 250, 250), 2)
            result = source.copy()
            self.assertEqual(blend_opaque_plate(source, result, mask), expected)
            np.testing.assert_array_equal(source[mask == 0], result[mask == 0])

    def test_clipped_descenders_recover_only_attached_caption_letters(self):
        rgb = np.full((1024, 220, 3), (170, 124, 98), np.uint8)
        for thickness, colour in [(6, (15, 15, 15)), (2, (244, 244, 244))]:
            cv2.putText(rgb, "payday", (22, 51), cv2.FONT_HERSHEY_DUPLEX, 1.3, colour, thickness)
            cv2.putText(rgb, "p", (190, 53), cv2.FONT_HERSHEY_DUPLEX, 1.3, colour, thickness)
        ink = np.zeros(rgb.shape[:2], np.uint8)
        ink[17:57, 15:168] = 255
        tips = clipped_descenders(rgb, ink, 1024)
        self.assertIsNotNone(tips)
        self.assertTrue(tips[57:65, 22:160].any())
        self.assertFalse(tips[:, 188:].any())
        self.assertIsNone(clipped_descenders(rgb, np.zeros_like(ink), 1024))
        # A rejected sticker box starts inside the valid OCR box. Only the
        # ends of attached letters in their intersection can cross this edge.
        accepted = np.zeros_like(ink)
        accepted[17:69, 15:168] = 255
        accepted[:, 80:90] = 0
        sticker = np.zeros_like(ink)
        sticker[57:, :] = 255
        shared = overlapping_descenders(rgb, accepted, sticker)
        self.assertIsNotNone(shared)
        self.assertTrue(shared[57:65, 22:80].any())
        self.assertFalse(np.any(shared & ~(accepted & sticker)))

    def test_drop_shadow_requires_a_fade_below_the_outline(self):
        mask = np.zeros((75, 160), np.uint8)
        mask[26:44, 30:128] = 255
        rgb = np.full((*mask.shape, 3), 160, np.uint8)
        rgb[mask != 0] = 25
        self.assertIsNone(caption_shadow(mask, rgb, 720))
        rgb[44:49, 30:128] = np.arange(80, 160, 16, dtype=np.uint8)[:, None, None]
        shadow = caption_shadow(mask, rgb, 720)
        self.assertIsNotNone(shadow)
        self.assertTrue(shadow[47, 70])
        self.assertFalse(shadow[54:, :].any())
        self.assertFalse(shadow[:, :20].any())

    def test_opaque_plate_joins_the_background_inside_its_mask(self):
        mask = np.zeros((95, 190), np.uint8)
        mask[34:58, 25:160] = 255
        mask[37:45, 90:95] = 0
        source = np.full((*mask.shape, 3), 170, np.uint8)
        source[mask != 0] = 18
        cv2.putText(source, "TEXT", (37, 53), cv2.FONT_HERSHEY_DUPLEX, .64, (245, 245, 245), 2)
        result = source.copy()
        result[mask != 0] = 100
        blend_opaque_plate(source, result, mask)
        self.assertGreater(int(result[35, 50, 0]), 150)
        np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
        plain = np.full_like(source, 140)
        original_result = result.copy()
        blend_opaque_plate(plain, result, mask)
        np.testing.assert_array_equal(result, original_result)

    def test_opaque_plate_continues_a_slanted_surface(self):
        y, x = np.indices((100, 200))
        clean = np.where(x > 62 + y // 3, 210, 100).astype(np.uint8)
        clean = np.repeat(clean[:, :, None], 3, axis=2)
        mask = np.zeros_like(y, dtype=np.uint8)
        mask[35:68, 24:175] = 255
        source = clean.copy()
        source[mask != 0] = 12
        cv2.putText(source, "CAPTION", (30, 59), cv2.FONT_HERSHEY_DUPLEX, .8, (248, 248, 248), 2)
        result = source.copy()
        result[mask != 0] = 150
        before = cv2.absdiff(clean, result)[mask != 0].mean()
        blend_opaque_plate(source, result, mask)
        self.assertLess(cv2.absdiff(clean, result)[mask != 0].mean(), .35 * before)
        np.testing.assert_array_equal(result[mask == 0], source[mask == 0])

    def test_opaque_plate_follows_surrounding_exposure_and_releases_as_a_unit(self):
        cache = StableComposite()
        mask = np.zeros((100, 180), np.uint8)
        mask[35:60, 40:135] = 255
        plates = [(40, 35, 95, 25)]
        for light, fill, expected in ((110, 110, 110), (111, 115, 110),
                                      (112, 116, 110), (113, 113, 113)):
            source = np.full((*mask.shape, 3), light, np.uint8)
            source[mask != 0] = 10
            result = source.copy()
            result[mask != 0] = fill
            cache.apply(source, result, mask, plates)
            np.testing.assert_array_equal(result[mask == 0], source[mask == 0])
            self.assertTrue(np.all(result[mask != 0] == expected))
        result[mask != 0] = 125
        cache.apply(source, result, mask, [])
        self.assertTrue(np.all(result[mask != 0] == 125))

    def test_reference_can_recover_one_word_when_its_neighbour_remains(self):
        scene = np.random.default_rng(34).integers(88, 150, (160, 250, 3), dtype=np.uint8)
        caption = scene.copy()
        cv2.putText(caption, 'PAIN AREA', (32, 88), cv2.FONT_HERSHEY_DUPLEX,
                    .9, (8, 8, 8), 5)
        cv2.putText(caption, 'PAIN AREA', (32, 88), cv2.FONT_HERSHEY_DUPLEX,
                    .9, (245, 245, 245), 2)
        mask = np.zeros(scene.shape[:2], np.uint8)
        mask[60:96, 26:190] = 255
        excluded = np.zeros_like(mask)
        excluded[57:99, 23:107] = 255
        donor = scene.copy()
        donor[excluded != 0] = caption[excluded != 0]
        fallback = scene.copy()
        fallback[mask != 0] = 95
        roi = np.s_[64:91, 122:178]
        output = fallback.copy()
        restore_visible_background(caption, output, mask, [(1., donor, excluded, excluded, True)], 1.05)
        # The existing fill supplies the tone; only verifiable detail is recovered.
        donor_lowpass = cv2.GaussianBlur(scene.astype(np.float32), (15, 15), 3)
        base = cv2.GaussianBlur(fallback.astype(np.float32), (15, 15), 3)
        expected = base[roi] + scene[roi].astype(np.float32) - donor_lowpass[roi]
        np.testing.assert_allclose(output[roi], expected, atol=2)
        np.testing.assert_array_equal(output[excluded != 0], fallback[excluded != 0])
        # A faint copy in the apparently clear half must still disqualify it.
        donor = cv2.addWeighted(donor, .65, caption, .35, 0)
        output = fallback.copy()
        restore_visible_background(caption, output, mask, [(1., donor, excluded, excluded, True)], 1.05)
        np.testing.assert_array_equal(output, fallback)

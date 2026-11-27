import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from backend.main import SubtitleRemover
from backend.inpaint.caption_auto.sttn_worker import TemporalInpainter


class TestCaptionRouting(unittest.TestCase):
    def test_full_cli_area_as_list_or_tuple(self):
        for area in ([0, 1280, 0, 720], (0, 1280, 0, 720)):
            job = SimpleNamespace(gui_mode=False, ab_sections=None,
                                  frame_width=720, frame_height=1280, sub_areas=[area],
                                  append_output=Mock())
            with patch('backend.inpaint.caption_auto.render_captions') as render:
                SubtitleRemover.sttn_auto_mode(job, 'progress')
                render.assert_called_once_with(job, 'progress')

    def test_partial_area_uses_selected_region(self):
        job = SimpleNamespace(gui_mode=False, ab_sections=None, frame_width=720, frame_height=1280,
                              sub_areas=[[930, 1035, 40, 650]], mask_size=(1280,720),
                              append_output=Mock(), hardware_accelerator=SimpleNamespace(device='cpu'),
                              model_config=SimpleNamespace(STTN_AUTO_MODEL_PATH='test.pth'), video_path='test.mp4')
        with patch('backend.main.STTNAutoInpaint') as model, patch('backend.inpaint.caption_auto.render_captions') as full:
            SubtitleRemover.sttn_auto_mode(job, 'progress')
            full.assert_not_called()
            mask = model.return_value.call_args.kwargs['input_mask']
            self.assertTrue(mask[980,300])
            self.assertFalse(mask[160,300])

    def test_composite_separated_rows_leaves_background_intact(self):
        model = TemporalInpainter.__new__(TemporalInpainter)
        model.previous_bands = {}
        model.refiner_factory = None
        model.refined_frames = 0
        model.predict = lambda imgs: [np.full_like(im, 160) for im in imgs]
        frame = np.full((200,100,3),20,np.uint8)
        mask = np.zeros(frame.shape[:2],np.uint8)
        mask[12:21,35:60] = mask[160:174,25:55] = 255
        model.apply([frame], [mask], full_width=True)
        self.assertTrue((frame[mask==0]==20).all())
        self.assertTrue((frame[mask!=0]==160).all())

if __name__ == '__main__':
    unittest.main()


from itertools import chain
import os

import av
import cv2
import numpy as np
import torch
from rapidocr_onnxruntime.ch_ppocr_det import TextDetector
from rapidocr_onnxruntime.main import DEFAULT_CFG_PATH, read_yaml, update_model_path

from .pipeline import rotated_rgb, processed_frames, text_mask
from .caption_layout import CaptionLayout
from .caption_reference import nearby_frames
from .sttn_worker import TemporalInpainter


def render_captions(remover, progress):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    cv2.setNumThreads(2)
    settings = update_model_path(read_yaml(DEFAULT_CFG_PATH))["Det"]
    detector = TextDetector({**settings, "limit_type": "max",
                             "intra_op_num_threads": 2, "inter_op_num_threads": 1})
    model = TemporalInpainter(remover.model_config.STTN_AUTO_MODEL_PATH,
                              remover.hardware_accelerator.device)
    regions = [{"type": "remove", "region": [[0, 0], [1, 0], [1, 1], [0, 1]]}]

    def detect_lines(rgb,padding=0,boxes_out=None):
        allowed = np.full(rgb.shape[:2], 255, np.uint8)
        return text_mask(rgb, allowed, detector, padding=padding, boxes_out=boxes_out,
                         auto_captions=True)

    def detect_reference(rgb):
        return detect_lines(rgb,max(5,round(min(rgb.shape[:2])/80)))

    count = 0
    changed = 0
    with av.open(remover.video_path) as source, av.open(remover.video_path) as reference:
        stream = source.streams.video[0]
        decoded = source.decode(stream)
        first = next(decoded, None)
        if first is None:
            raise ValueError("No decodable video frames")
        rotation = int(first.rotation) % 360
        duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                    else float(source.duration / av.time_base) if source.duration is not None
                    else remover.frame_count / remover.fps)
        layout = CaptionLayout(remover.video_path, duration, rotation, rotated_rgb, detect_lines, collect_boxes=True)
        references = nearby_frames(reference.decode(video=0), lambda f: rotated_rgb(f, rotation),
                                   detect_reference)
        remover.append_output(f"Full-frame caption detection, STTN on {model.device}")
        for _, rgb, edited, _ in processed_frames(chain((first,), decoded), regions, rotation, duration,
                                                 model, detector, True, regions, references, layout):
            if (rgb.shape[1], rgb.shape[0]) != remover.size:
                raise ValueError("Decoded video orientation differs from output dimensions")
            remover.video_writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            count += 1
            changed += int(edited)
            remover.update_progress(progress, 1)
    remover.append_output(f"Processed {count} frames, detected captions in {changed} frames")


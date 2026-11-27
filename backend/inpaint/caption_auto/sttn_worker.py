"""Bounded temporal inference using VSR's STTN-AUTO generator and original netG weights."""

import cv2
import numpy as np
import torch

from backend.inpaint.sttn.auto_sttn import InpaintGenerator


def cuda_failure(error):
    return isinstance(error, torch.OutOfMemoryError) or any(
        term in str(error).lower() for term in ("cuda", "cudnn", "cublas"))


def glyph_mask(original, prediction, allowed):
    """Infer changed stroke clusters at source resolution, including outlines and shadows."""
    delta = np.max(cv2.absdiff(original, prediction), axis=2)
    seeds = ((delta > 48) & (allowed != 0)).astype(np.uint8) * 255
    scale = max(.5, min(3, original.shape[1] / 720))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, round(13 * scale)), max(1, round(3 * scale))))
    linked = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked)
    mask = np.zeros_like(allowed)
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if w < 14 * scale or not 5 * scale <= h <= 80 * scale or w < .9 * h or area < 60 * scale ** 2:
            continue
        sl = np.s_[y:y + h, x:x + w]
        mask[sl] |= np.where(labels[sl] == i, seeds[sl], 0).astype(np.uint8)
    if mask.any():
        radius = max(2, round(12 * scale))
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
    return cv2.bitwise_and(mask, allowed)


def shadow_contrast(prediction, mask):
    """Estimate whether the former strokes remain darker than their surroundings."""
    height, width = mask.shape
    small = (max(1, width // 4), max(1, height // 4))
    small_mask = cv2.resize(mask, small, interpolation=cv2.INTER_AREA)
    if not small_mask.any() or small_mask.all():
        return 0., 0.
    gray = cv2.cvtColor(prediction, cv2.COLOR_RGB2GRAY)
    # Interpolate background brightness only for scoring, never for output.
    field = cv2.inpaint(cv2.resize(gray, small, interpolation=cv2.INTER_AREA),
                        small_mask, 4, cv2.INPAINT_NS)
    expected = cv2.mean(cv2.resize(field, (width, height)), mask=mask)[0]
    return expected, expected - cv2.mean(gray, mask=mask)[0]


def mask_outlined_titles(image, allowed):
    """Suppress heavy outlined text before the single STTN pass."""
    h, w = allowed.shape
    scale = min(1., 720 / w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    active = cv2.resize(allowed, size, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    unit = max(.5, size[0] / 720)
    radius = max(2, round(4 * unit))
    floor = cv2.erode(gray, np.ones((2 * radius + 1,) * 2, np.uint8))
    seeds = ((gray > 110) & (cv2.subtract(gray, floor) > 72) & (active != 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
    letters = []
    for idx, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if (12 * unit <= height <= 65 * unit and .09 * height <= width <= 1.55 * height
                and area > max(25 * unit ** 2, .17 * height * width)):
            letters.append((int(x), int(y + height), int(height), idx))
    if len(letters) < 3:
        return image
    # Require several glyphs of comparable height on a common baseline.
    letters.sort()
    selected = np.zeros(count, np.uint8)
    for i, (x, bottom, height, idx) in enumerate(letters):
        aligned = [idx]
        for j in range(i + 1, len(letters)):
            nx, nb, nh, nid = letters[j]
            if nx - x > 4.5 * height:
                break
            if .65 * height <= nh <= 1.4 * height and abs(nb - bottom) <= max(3 * unit, .18 * height):
                aligned.append(nid)
        if len(aligned) >= 3:
            selected[aligned] = 255
    if not selected.any():
        return image
    core = selected[labels]
    # Ordinary outlined captions are already handled by STTN. Only suppress the
    # input when the margin beyond the outline is darker than nearby background.
    distance = cv2.distanceTransform(255 - core, cv2.DIST_L2, 3)
    near = ((distance > 5 * unit) & (distance <= 11 * unit) & (active != 0)).astype(np.uint8)
    far = ((distance > 16 * unit) & (distance <= 24 * unit) & (active != 0)).astype(np.uint8)
    if not near.any() or not far.any():
        return image
    darkness = cv2.mean(gray, mask=far)[0] - cv2.mean(gray, mask=near)[0]
    if darkness <= 2:
        return image
    outline = (2 * round(13 * unit) + 1, 2 * round(18 * unit) + 1)
    mask = cv2.bitwise_and(cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, outline)), active)
    half = (max(1, size[0] // 2), max(1, size[1] // 2))
    holes = cv2.resize(mask, half, interpolation=cv2.INTER_AREA)
    if not holes.any() or holes.all():
        return image
    fill = cv2.inpaint(cv2.resize(small, half, interpolation=cv2.INTER_AREA), holes, 4, cv2.INPAINT_TELEA)
    mask = cv2.bitwise_and(cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST), allowed)
    weight = min(1., (darkness - 2) / 7)
    seed = cv2.addWeighted(cv2.resize(fill, (w, h)), weight, image, 1 - weight, 0)
    return np.where(mask[:, :, None] != 0, seed, image)


def static_band(previous, patch, allowed):
    """Compare to the original anchor, so slow movement cannot accumulate unnoticed."""
    if previous is None or not np.array_equal(previous[1], allowed):
        return False
    delta = cv2.absdiff(previous[0], patch)
    if max(cv2.mean(delta)[:3]) > 1.1:
        return False
    h, w = allowed.shape
    tiles = cv2.resize(delta, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    return tiles.max() <= 9


class TemporalInpainter:
    def __init__(self, model_path, device):
        self.refiner_factory = None
        self.refiner = None
        self.refined_frames = 0
        self.previous_bands = {}
        self.model = InpaintGenerator(init_weights=False).eval()
        self.model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True)["netG"])
        self.device = str(device)
        self.has_cuda = torch.device(device).type == "cuda"
        self.group_size = 4
        try:
            self.model.to(device)
        except RuntimeError as error:
            if not self.has_cuda or not cuda_failure(error):
                raise
            self.device = "cpu"
            self.model.to("cpu")
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def infer(self, images):
        batch = np.stack([cv2.resize(img, (640, 120)) for img in images])
        inputs = torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous().to(self.device, torch.float32)
        inputs.div_(127.5).sub_(1)
        # Consecutive frames act as each other's temporal references.
        output = self.model(inputs.unsqueeze(0))
        return output.add_(1).mul_(127.5).clamp_(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()

    def predict(self, images):
        try:
            return list(self.infer(images))
        except RuntimeError as error:
            if torch.device(self.device).type != "cuda" or not cuda_failure(error):
                raise
            shrink = isinstance(error, torch.OutOfMemoryError)
        # Leave the exception scope before retrying so failed CUDA tensors are released.
        torch.cuda.empty_cache()
        if shrink and len(images) > 1:
            step = self.group_size = max(1, len(images) // 2)
            return [out for i in range(0, len(images), step)
                    for out in self.predict(images[i:i + step])]
        self.model.to("cpu")
        self.device = "cpu"
        torch.cuda.empty_cache()
        return list(self.infer(images))

    def apply(self, images, masks, full_width=False):
        combined = masks[0].copy()
        for mask in masks[1:]:
            cv2.bitwise_or(combined, mask, dst=combined)
        # Treat separated subtitle bands independently to retain stroke resolution.
        edges = np.diff(np.pad(combined.any(axis=1).astype(np.int8), 1))
        refined = set()
        previous_bands, self.previous_bands = self.previous_bands, {}
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            x, _, w, _ = cv2.boundingRect(combined[start:stop])
            height, width = combined.shape
            left, right = max(0, x - 16), min(width, x + w + 16)
            if full_width:
                left, right = 0, width
            band = min(height, max(stop - start + 12, round((right - left) * 3 / 16)))
            top = max(0, min(height - band, (start + stop - band) // 2))
            crop = np.s_[top:top + band, left:right]
            patches = [image[crop] for image in images]
            selections = []
            for mask in masks:
                allowed = np.zeros((band, right - left), np.uint8)
                allowed[start-top:stop-top] = mask[start:stop, left:right]
                selections.append(allowed)
            inputs = patches if self.refiner_factory else [
                mask_outlined_titles(patch, allowed) for patch, allowed in zip(patches, selections, strict=True)]
            key = (top, band, left, right, start, stop)
            previous = previous_bands.get(key)
            for index, (patch, allowed, output) in enumerate(zip(patches, selections, self.predict(inputs), strict=True)):
                if not allowed.any():
                    previous = None
                    continue
                result = cv2.resize(output, (right - left, band))
                if not self.refiner_factory:
                    if static_band(previous, patch, allowed):
                        result = previous[2]
                    else:
                        previous = (patch.copy(), allowed, result)
                strokes = glyph_mask(patch, result, allowed) if self.refiner_factory else None
                expected, contrast = shadow_contrast(result, strokes) if strokes is not None and strokes.any() else (0., 0.)
                if contrast > 6:
                    if self.refiner is None:
                        self.refiner = self.refiner_factory()
                    detail = patch.copy()
                    self.refiner.apply(detail, strokes)
                    remaining = abs(expected - cv2.mean(cv2.cvtColor(detail, cv2.COLOR_RGB2GRAY), mask=strokes)[0])
                    # Ramp the blend near the thresholds to avoid switching patches abruptly.
                    weight = min(1., (contrast - 6) / 10, max(0., (contrast - remaining - 2) / 8))
                    if weight > 0:
                        blend = cv2.addWeighted(detail, weight, result, 1. - weight, 0)
                        np.copyto(result, blend, where=strokes[:, :, None] != 0)
                        refined.add(index)
                np.copyto(patch, result, where=allowed[:, :, None] != 0)
            if previous is not None:
                self.previous_bands[key] = previous
        self.refined_frames += len(refined)

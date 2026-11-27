from itertools import islice
import math
import cv2
import numpy as np

from .caption_reference import restore_visible_background
from .caption_layout import CaptionContinuity, StableComposite, printed_rows, restore_fixed_lines, restore_flat_caption_panels
from .caption_texture import blend_opaque_plate, caption_shadow, clipped_descenders, overlapping_descenders, colour_strokes, outlined_ink, restore_outlined_texture, stabilize_outlined_line


def region_active(region, seconds, duration):
    end = region.get("end", duration - region["toEnd"] if "toEnd" in region else math.inf)
    return region.get("start", 0) <= seconds < end


def allowed_pixels(shape, regions, seconds, duration):
    h, w = shape
    has_remove = any(region["type"] != "keep" for region in regions)
    allowed = np.full((h, w), 0 if has_remove else 255, np.uint8)
    for region in sorted(regions, key=lambda r: r["type"] == "keep"):
        if not region_active(region, seconds, duration):
            continue
        points = np.asarray(region["region"], dtype=float)
        if points.shape != (4, 2) or not np.isfinite(points).all():
            raise ValueError("擦除区域坐标无效")
        polygon = np.rint(np.clip(points, 0, 1) * [w - 1, h - 1]).astype(np.int32)
        cv2.fillPoly(allowed, [polygon], 0 if region["type"] == "keep" else 255)
    return allowed


def text_mask(rgb, allowed, detector, padding=0, auto_captions=False, boxes_out=None, accept_box=None,
              protected_boxes=None):
    h, w = allowed.shape
    x, y, width, height = cv2.boundingRect(allowed)
    mask = np.zeros_like(allowed)
    if not width or not height:
        return mask
    crop = rgb[y:y + height, x:x + width]
    if auto_captions and max(width, height) > 640:
        scale = 640 / max(width, height)
        crop = cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    dh, dw = crop.shape[:2]
    # The detector expects dimensions rounded to multiples of 32. Pad thin user selections.
    detection = cv2.copyMakeBorder(crop, 0, max(0, 32 - dh), 0, max(0, 32 - dw), cv2.BORDER_REPLICATE)
    boxes, _ = detector(cv2.cvtColor(detection, cv2.COLOR_RGB2BGR))
    if boxes is not None:
        for box in boxes:
            points = np.asarray(box) * [width / dw, height / dh]
            if auto_captions:
                # Scene text on bottles and packaging is often rotated or vertical.
                top = points[1] - points[0]
                bottom = points[2] - points[3]
                if (np.ptp(points[:, 0]) < np.ptp(points[:, 1])
                        or abs(top[1] + bottom[1]) > .36 * abs(top[0] + bottom[0])):
                    continue
            points = np.rint(points).astype(np.int32) + [x, y]
            polygon = points.astype(np.int32)
            box = cv2.boundingRect(polygon)
            if boxes_out is not None:
                boxes_out.append(box)
            if accept_box is None or accept_box(box, allowed.shape):
                cv2.fillPoly(mask, [polygon], 255)
            elif protected_boxes is not None:
                protected_boxes.append(polygon)
        margin = max(3, round(min(h, w) / 230) * 2 + 1, padding * 2 + 1)
        mask = cv2.dilate(mask, np.ones((margin, margin), np.uint8))
    return cv2.bitwise_and(mask, allowed)


def suppress_detected_captions(rgb, mask, confirmed=None, writable=None):
    # STTN-auto has no mask input and can copy conspicuous lettering from its
    # temporal references. Seed only detected text from its surrounding pixels.
    unit = max(1, round(min(rgb.shape[:2]) / 360))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    extensions = []
    for contour in contours:
        suppress_caption_patch(rgb, mask, cv2.boundingRect(contour), unit, confirmed, writable, extensions)
    for crop, extra in extensions:
        mask[crop] |= extra


def suppress_caption_patch(rgb, mask, box, unit, confirmed=None, writable=None, extensions=None):
    x, y, w, h = box
    if not w:
        return
    margin = max(24, round(.018 * rgb.shape[0]))
    crop = np.s_[max(0, y-margin):y+h+margin, max(0, x-margin):x+w+margin]
    patch = rgb[crop]
    # Work on one OCR box at a time. Distant subtitles otherwise make the
    # CPU filter the entire gap between the title and the lower caption.
    selected = mask[y:y+h, x:x+w]
    active = np.zeros(patch.shape[:2], np.uint8)
    ix, iy = x - crop[1].start, y - crop[0].start
    active[iy:iy+h, ix:ix+w] = selected
    ink = outlined_ink(patch, active, rgb.shape[0])
    # Restrict the reconstruction to stroke-sized changes in brightness or
    # colour. A solid OCR rectangle also reconstructs lips and skin between letters.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (8 * unit + 1, 8 * unit + 1))
    light = cv2.morphologyEx(patch, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(patch, cv2.MORPH_BLACKHAT, kernel)
    strokes = (np.max(np.maximum(light, dark), axis=2) >= 32).astype(np.uint8) * 255
    strokes = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*unit+1, 2*unit+1)))
    # Include a coloured glow just outside high-contrast strokes. A luminance
    # threshold alone leaves a cyan rim around neon titles.
    saturation = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)[:, :, 1]
    saturated = (saturation > 64) & (cv2.subtract(saturation, cv2.blur(saturation,(41,41))) > 20)
    halo = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6*unit+1, 6*unit+1)))
    strokes[saturated] = halo[saturated]
    if ink is None:
        cv2.bitwise_and(active, strokes, dst=active)
    else:
        active = ink
    if confirmed is not None:
        active[iy:iy+h, ix:ix+w] |= confirmed[y:y+h,x:x+w] & selected
    selected[:] = active[iy:iy+h, ix:ix+w]
    if writable is not None and extensions is not None:
        tips = clipped_descenders(patch, active, rgb.shape[0])
        if tips is not None:
            tips &= writable[crop]
            active |= tips
            extensions.append((crop, tips))
        shadow = caption_shadow(active, patch, rgb.shape[0])
        if shadow is not None:
            shadow &= writable[crop]
            extensions.append((crop, shadow))
            active |= shadow
    size = (max(1, patch.shape[1] // 2), max(1, patch.shape[0] // 2))
    holes = cv2.resize(active, size, interpolation=cv2.INTER_AREA)
    if holes.all() or not holes.any():
        return
    seed = cv2.inpaint(cv2.resize(patch, size, interpolation=cv2.INTER_AREA), holes, 3, cv2.INPAINT_TELEA)
    np.copyto(patch, cv2.resize(seed, (patch.shape[1], patch.shape[0])), where=active[:, :, None] != 0)


def rotated_rgb(frame, rotation):
    matrix = {1: "ITU709", 4: "FCC", 5: "ITU601", 6: "ITU601", 7: "SMPTE240M"}.get(frame.colorspace)
    rgb = frame.reformat(format="rgb24", src_colorspace=matrix, src_color_range=frame.color_range,
                         dst_color_range=2).to_ndarray()
    return np.ascontiguousarray(np.rot90(rgb, rotation // 90))


def processed_frames(decoded, regions, rotation, duration, model, detector, temporal=False, full_regions=(), references=None, layout=None):
    initial_time = None
    stability = None
    outlined_anchor = None
    continuity = CaptionContinuity() if layout else None
    while frames := list(islice(decoded, model.group_size if temporal else 1)):
        images, masks, times, originals, native_edits = [], [], [], [], []
        fixed_details = []
        for frame in frames:
            if frame.pts is None:
                raise ValueError("源视频缺少帧时间戳")
            if initial_time is None:
                initial_time = frame.time
            times.append(frame.time - initial_time)
            rgb = rotated_rgb(frame, rotation)
            allowed = allowed_pixels(rgb.shape[:2], regions, times[-1], duration)
            original = None
            native_edit = False
            fixed_detail = None
            next_anchor = None
            if temporal and any(region_active(r, times[-1], duration) for r in full_regions):
                # Detect at source resolution before cropping for the 640x120 STTN network.
                # Limit compositing to the detected captions, including their outlines and shadows.
                pad = max(4, round(min(allowed.shape) / 90))
                protected_boxes = []
                boxes = []
                confirmed = None
                detected = text_mask(rgb, allowed, detector, padding=0 if layout else pad, auto_captions=True,
                                     accept_box=getattr(layout, "accept_box", None), protected_boxes=protected_boxes,
                                     boxes_out=boxes)
                if layout:
                    # Fixed templates can span an adjacent sticker or product
                    # label. Preserve a rejected detection through every later
                    # reconstruction, unless it duplicates an accepted box.
                    blocked = np.zeros_like(allowed)
                    for polygon in protected_boxes:
                        x,y,bw,bh = cv2.boundingRect(polygon)
                        y,x = max(0,y),max(0,x)
                        overlap = detected[y:y+bh,x:x+bw]
                        if overlap.size and cv2.countNonZero(overlap) < .35*overlap.size:
                            cv2.fillPoly(blocked,[polygon],255)
                    recovered, strokes = continuity.recover(rgb,detected,blocked,allowed,times[-1])
                    if cv2.countNonZero(strokes & blocked):
                        recovered |= strokes
                    if protected_boxes:
                        tips = overlapping_descenders(rgb, detected, blocked)
                        if tips is not None:
                            recovered |= tips
                    if recovered.any():
                        # A scene label behind the subtitle can overlap its
                        # OCR rectangle. Actual coloured glyphs take precedence
                        # within the user's selection.
                        confirmed = recovered
                        blocked[recovered!=0] = 0
                        detected |= recovered
                    allowed[blocked!=0] = 0
                    for x,y,bw,bh in printed_rows(rgb, boxes, layout.accept_box):
                        cv2.rectangle(allowed,(x,y),(x+bw-1,y+bh-1),0,-1)
                    cv2.bitwise_and(detected,allowed,dst=detected)
                    detected, fixed = layout.selections(rgb, detected, allowed)
                    margin = max(1, pad // 2)
                    detected = cv2.bitwise_and(cv2.dilate(detected, np.ones((2*margin+1,)*2, np.uint8)), allowed)
                    if detected.any():
                        original = rgb.copy()
                        panel = restore_flat_caption_panels(original, rgb, detected, allowed)
                        if panel.any():
                            detected[panel != 0] = 0
                            fixed[panel != 0] = 0
                            native_edit = True
                    if cv2.countNonZero(fixed & allowed):
                        if original is None:
                            original = rgb.copy()
                        fixed_detail = restore_fixed_lines(original, rgb, fixed, allowed)
                        detected[fixed!=0] = 0
                        native_edit = True
                if detected.any():
                    if original is None:
                        original = rgb.copy()
                    if layout is not None and layout.outlined_style is not None:
                        remaining = restore_outlined_texture(original, rgb, detected, layout.outlined_style)
                        if remaining is not None:
                            next_anchor = stabilize_outlined_line(outlined_anchor, original, rgb,
                                                                 detected & ~remaining, layout.outlined_style)
                            detected = remaining
                            native_edit = True
                masks.append(detected)
                if detected.any():
                    writable = None
                    if layout is not None:
                        writable = allowed & ~fixed
                        if panel.any():
                            writable[panel != 0] = 0
                    suppress_detected_captions(rgb, detected, confirmed, writable)
            else:
                masks.append(allowed if temporal else text_mask(rgb, allowed, detector))
            images.append(rgb)
            originals.append(original)
            native_edits.append(native_edit)
            fixed_details.append(fixed_detail)
            outlined_anchor = next_anchor
        if temporal:
            if full_regions:
                model.apply(images, masks, full_width=True)
            else:
                model.apply(images, masks)
        elif masks[0].any():
            model.apply(images[0], masks[0])
        for frame, rgb, mask, seconds, original, native_edit, fixed_detail in zip(
                frames, images, masks, times, originals, native_edits, fixed_details):
            plates = ()
            if layout is not None and original is not None and mask.any():
                plates = blend_opaque_plate(original, rgb, mask)
            if original is not None and references is not None and (mask.any() or fixed_detail is not None):
                repair = mask if fixed_detail is None else (mask | fixed_detail)
                restore_visible_background(original, rgb, repair, references(frame.time), frame.time)
            if original is not None and mask.any():
                x, y, w, h = cv2.boundingRect(mask)
                crop = np.s_[y:y+h, x:x+w]
                padded = cv2.copyMakeBorder(mask[crop], 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
                distance = cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]
                # Feather only the outer edge. Blending through the glyph itself
                # would bring the original black outline back into the result.
                alpha = np.minimum(distance / 2, 1)[:, :, None]
                blended = np.rint(original[crop] * (1-alpha) + rgb[crop] * alpha).astype(np.uint8)
                np.copyto(rgb[crop], blended, where=mask[crop][:,:,None]!=0)
                if stability is None:
                    stability = StableComposite()
                stability.apply(original, rgb, mask, plates)
            else:
                stability = None
            yield frame, rgb, native_edit or bool(mask.any()), seconds

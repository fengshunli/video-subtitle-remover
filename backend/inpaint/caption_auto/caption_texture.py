"""Preserve local detail around small, consistently outlined caption text."""
import cv2
import numpy as np


def disk(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)


def opaque_plate(rgb, mask):
    selected = mask != 0
    count = np.count_nonzero(selected)
    if count < .75 * mask.size or not count:
        return False
    dark = (rgb.max(axis=2) < 65) & (np.ptp(rgb, axis=2) < 23)
    # A bare line on a dark object can have the same background luminance.
    # Require light or vivid printed glyphs surrounded by the dark plate.
    bright = (rgb.max(axis=2) > 170) & selected
    return np.count_nonzero(dark & selected) >= .42 * count and np.count_nonzero(bright) >= .045 * count


def clipped_descenders(image, ink, frame_height):
    """Complete white, dark-outlined letters that cross the bottom of an OCR polygon."""
    radius = max(2, round(.003 * frame_height))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    light = (image.min(axis=2) > 146) & (np.ptp(image, axis=2) < 48)
    core = (light & (cv2.erode(gray, disk(radius)) < 78)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core)
    letters = []
    candidates = []
    for label in range(1, count):
        x, y, width, height, pixels = stats[label]
        if not (.008 * frame_height <= height <= .055 * frame_height and
                .08 * height <= width <= 2.1 * height and pixels >= 8):
            continue
        area = np.s_[y:y+height, x:x+width]
        glyph = labels[area] == label
        inside = glyph & (ink[area] != 0)
        covered = np.count_nonzero(inside)
        if covered < .3 * pixels:
            continue
        letters.append((label, x, y, height))
        if covered == pixels:
            continue
        known_y = np.nonzero(inside)[0]
        tip_y = np.nonzero(glyph & ~inside)[0]
        depth = tip_y.max() - known_y.max()
        if 0 < depth <= max(4, .4 * height) and np.median(tip_y) >= .6 * height:
            candidates.append((label, x, y, width, height))
    if not candidates:
        return None
    tips = np.zeros_like(ink)
    for label, x, y, width, height in candidates:
        if any(other != label and abs(cx - x) < 5 * height and abs(cy - y) < .55 * height and
               .6 * height <= ch <= 1.6 * height for other, cx, cy, ch in letters):
            area = np.s_[y:y+height, x:x+width]
            tips[area][labels[area] == label] = 255
    if not tips.any():
        return None
    border = (cv2.dilate(tips, disk(radius)) != 0) & (gray < 100)
    return cv2.dilate(tips | (border.astype(np.uint8) * 255), disk(2))


def overlapping_descenders(image, accepted, protected):
    """Resolve glyphs shared by a subtitle box and a rejected sticker box."""
    overlap = cv2.bitwise_and(accepted, protected)
    if not cv2.countNonZero(overlap):
        return None
    result = np.zeros_like(overlap)
    pad = max(18, round(.065 * len(overlap)))
    for contour in cv2.findContours(overlap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        crop = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
        tips = clipped_descenders(image[crop], accepted[crop] & ~protected[crop], len(overlap))
        if tips is not None:
            result[crop] |= tips & overlap[crop]
    return result if cv2.countNonZero(result) else None


def caption_shadow(ink, image, frame_height):
    """Measure the fade below a detected line before including its soft shadow."""
    x, y, width, height = cv2.boundingRect(ink)
    reach = min(round(.29 * height), round(.014 * frame_height))
    if width < max(20, 1.5 * height) or reach < 4:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if np.mean(gray[ink != 0] < 70) < .16:
        return None
    bottom = len(ink) - 1 - np.argmax(ink[::-1] != 0, axis=0)
    columns = np.flatnonzero(ink.any(axis=0) & (bottom + reach < len(ink)))
    if len(columns) < max(20, width // 3):
        return None
    rows = bottom[columns]
    near = gray[rows + 1, columns].astype(np.int16)
    mid = gray[rows + reach // 2, columns].astype(np.int16)
    far = gray[rows + reach, columns].astype(np.int16)
    if np.median(mid - near) < 5 or np.median(far - near) < 10:
        box = np.s_[y:y+height, x:x+width]
        if opaque_plate(image[box], ink[box]):
            return cv2.dilate(ink, disk(max(2, round(.0025 * frame_height))))
        return None
    # Follow the glyph silhouette even for counters and staggered baselines.
    # Blurred shadows also spread sideways, beyond the binary dark outline.
    radius = max(2, reach // 2)
    shadow = cv2.dilate(ink, disk(radius))
    offset = reach - radius
    shadow[offset:] |= shadow[:-offset].copy()
    return shadow


def plate_profiles(rgb, mask, excluded, fallback, plate_height):
    """Align the visible colour transitions above and below an opaque caption."""
    h, w = mask.shape
    cols = np.arange(w)
    occupied = mask.any(axis=0)
    upper = np.argmax(mask != 0, axis=0)
    lower = h - 1 - np.argmax(mask[::-1] != 0, axis=0)
    top = np.interp(cols, cols[occupied], upper[occupied]).astype(np.int32)
    bottom = np.interp(cols, cols[occupied], lower[occupied]).astype(np.int32)
    available = (top >= 8) & (bottom < h-8)
    for step in range(2, 9):
        available &= (excluded[(top-step).clip(0, h-1), cols] == 0)
        available &= (excluded[(bottom+step).clip(0, h-1), cols] == 0)
    if not np.any(available & occupied):
        return fallback
    smooth = cv2.GaussianBlur(rgb, (7, 7), 1.5).astype(np.float32)
    def profile(boundary, sign):
        samples = [smooth[np.clip(boundary + sign * step, 0, h-1), cols] for step in (3, 5, 7)]
        return np.median(samples, axis=0)
    above, below = profile(top, -1), profile(bottom, 1)
    # Match neighbourhoods, since a constant colour alone has no identifiable position.
    radius = min(80, round(.7 * plate_height))
    window = (2 * max(5, round(.30 * plate_height)) + 1, 1)
    best = np.full(w, np.inf, np.float32)
    flow = np.zeros(w, np.float32)
    for shift in range(-radius, radius+1, 2):
        delta = np.abs(above - below[(cols+shift).clip(0, w-1)]).mean(axis=1)
        cost = cv2.blur(delta[None, :], window)[0] + .12 * abs(shift)
        closer = cost < best
        flow[closer] = shift
        best = np.minimum(best, cost)
    flow = cv2.GaussianBlur(flow[None, :], (0, 0), max(2, plate_height*.18))[0]
    yy, xx = np.indices(mask.shape, dtype=np.float32)
    fraction = np.clip((yy-top) / np.maximum(1, bottom-top), 0, 1).astype(np.float32)
    position = xx - fraction * flow
    zero = np.zeros_like(xx)
    def sample(line, at):
        return cv2.remap(line[None, :, :], at, zero, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a, b = sample(above, position), sample(below, position+flow)
    confidence = np.clip((64 - np.abs(a-b).max(axis=2)) / 42, 0, 1)
    # At a word's sides the visible horizontal neighbours also constrain the fill.
    left, right = cols[occupied][[0, -1]]
    side = np.clip(np.minimum(xx-left, right-xx) / max(3, plate_height*.22), 0, 1)
    valid = available[np.rint(position).astype(np.int32).clip(0, w-1)]
    valid &= available[np.rint(position+flow).astype(np.int32).clip(0, w-1)]
    weight = (confidence * side * valid)[:, :, None]
    return fallback + weight * (a + fraction[:, :, None] * (b-a) - fallback)


def soften_profile_streaks(source, mask, crop, component, surface, height):
    """Replace directional streaks in a soft fill with nearby luminance detail."""
    if height < 24:
        return surface
    rgb, excluded = source[crop], mask[crop]
    distance = cv2.distanceTransform(component, cv2.DIST_L2, 3)
    core = distance > max(6, height * .10)
    # The donor's entire filter footprint must lie on visible source pixels.
    safe = cv2.erode((excluded == 0).astype(np.uint8), np.ones((17, 17), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
    visible = safe != 0
    if not core.any() or not visible.any():
        return surface
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    surface = surface.astype(np.float32, copy=False)
    prediction = cv2.cvtColor(surface, cv2.COLOR_RGB2GRAY)

    def gradients(image, selection):
        return [np.median(np.abs(cv2.Sobel(image, -1, dx, 1-dx, ksize=3)[selection])) / 8
                for dx in (1, 0)]

    rim_x, rim_y = gradients(gray, visible)
    inner_x, inner_y = gradients(prediction, core)
    # A genuine vertical gradient also occurs on the visible surface. Only
    # intervene when the fill loses variation across rows relative to that surface.
    ratio = (inner_y + .04) * (rim_x + .04) / ((inner_x + .04) * (rim_y + .04))
    strength = np.clip((.65 - ratio) / .35, 0, 1)
    if strength == 0 or rim_y < .25:
        return surface

    # Use a wider collar for detail than for fitting the boundary colours.
    # This keeps a donor patch at native scale without tiling a narrow strip.
    extra = height + 12
    top, left = max(0, crop[0].start-extra), max(0, crop[1].start-extra)
    wide = np.s_[top:crop[0].stop+extra, left:crop[1].stop+extra]
    rgb = source[wide]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    safe = cv2.erode((mask[wide] == 0).astype(np.uint8), np.ones((19, 19), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    residual = gray - cv2.GaussianBlur(gray, (17, 17), 4.5)
    magnitude = cv2.blur(np.abs(residual), (9, 9))
    donor_confidence = safe * np.clip((5 - magnitude) / 3, 0, 1)
    donor_rgb = cv2.GaussianBlur(rgb.astype(np.float32), (11, 11), 2.5)
    samples = np.dstack((donor_rgb, np.clip(residual, -8, 8)))
    x, y, w, h = cv2.boundingRect(component)
    yy, xx = np.indices(component.shape, dtype=np.float32)
    offset_x, offset_y = crop[1].start-left, crop[0].start-top
    total = np.zeros(component.shape, np.float32)
    energy = np.zeros_like(total)
    for vertical, edge, sign in ((True, y, -1), (True, y+h-1, 1),
                                 (False, x, -1), (False, x+w-1, 1)):
        depth = np.maximum(0, (edge - (yy if vertical else xx)) * sign)
        coordinate = edge + sign * (10 + depth)
        mx, my = (xx, coordinate) if vertical else (coordinate, yy)
        mx, my = mx + offset_x, my + offset_y
        donor = cv2.remap(samples, mx, my, cv2.INTER_LINEAR)
        confidence = cv2.remap(donor_confidence, mx, my, cv2.INTER_LINEAR)
        valid = cv2.remap(safe, mx, my, cv2.INTER_LINEAR) >= .999
        difference = np.abs(donor[:, :, :3] - surface).max(axis=2)
        weight = confidence * valid * np.clip((55-difference)/32, 0, 1) / (12 + depth)
        total += donor[:, :, 3] * weight
        energy += weight * weight
    detail = total / np.maximum(np.sqrt(energy), .001)
    # Blending several donors can suppress fine contrast. Match the surviving
    # variation to the visible surface without amplifying a near-constant donor.
    recovered_y = gradients(detail, core)[1]
    detail *= np.clip(rim_y / max(recovered_y, .25), 1, 2)
    broad = cv2.GaussianBlur(surface, (0, 0), max(2, height*.10))
    tone = np.clip(broad - surface, -8, 8) * np.minimum(distance/(height*.30), 1)[:, :, None]
    return surface + strength * (tone + (detail * np.minimum(distance/6, 1))[:, :, None])


def restore_plate_grain(source, excluded, bounds, component, fill):
    """Continue fine grain on both sides of a textured surface under an opaque plate."""
    x, y, w, h = bounds
    if h < 20:
        return fill
    band = min(24, max(16, h // 4))
    # Quantize the displacement so a one-pixel OCR box wobble does not move the weave.
    step = ((h + band + 15) // 16) * 16
    margin = band + 8  # Include the filter footprint of the comparison rim.
    top, left = max(0, y-step-margin), max(0, x-margin)
    crop = np.s_[top:y+h+step+margin, left:x+w+margin]
    image = source[crop]
    x, y = x-left, y-top
    # Every pixel in the high-pass filter must be outside all detected captions.
    clear = cv2.erode((excluded[crop] == 0).astype(np.uint8), np.ones((17, 17), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grain = gray - cv2.GaussianBlur(gray, (17, 17), 3)
    tone = cv2.GaussianBlur(image, (17, 17), 3).astype(np.float32)
    rim = np.zeros(clear.shape, bool)
    rim[max(0,y-band):y+h+band, max(0,x-band):x+w+band] = True
    rim &= clear
    if np.count_nonzero(rim) < w:
        return fill
    strength = np.median(np.abs(grain[rim]))
    if strength < 4:
        return fill
    ry, rx = np.nonzero(rim)
    selected = component != 0
    best_cost, best_detail = 38., None
    for offset in (-step, step):
        donor_y = y + offset
        if donor_y < 0 or donor_y+h > len(image):
            continue
        donor = np.s_[donor_y:donor_y+h, x:x+w]
        if not clear[donor][selected].all():
            continue
        aligned = (ry+offset >= 0) & (ry+offset < len(image))
        rows, cols = ry[aligned], rx[aligned]
        valid = clear[rows+offset, cols]
        rows, cols = rows[valid], cols[valid]
        if len(rows) < .6 * len(ry):
            continue
        detail = grain[donor]
        energy = np.median(np.abs(detail[selected]))
        if not .55*strength <= energy <= 1.8*strength:
            continue
        error = np.abs(tone[rows, cols] - tone[rows+offset, cols]).max(axis=1)
        cost = np.median(error) + .5*np.percentile(error, 85) + abs(energy-strength)
        if cost < best_cost:
            best_cost, best_detail = cost, detail
    if best_detail is None:
        return fill
    limit = np.percentile(np.abs(grain[rim]), 90)
    residual = np.clip(best_detail, -limit, limit)
    base = cv2.GaussianBlur(fill, (0, 0), max(3, h*.09))
    # Keep the low-frequency colour of the reconstruction. Inject only luminance
    # variation and join it gradually at the true write boundary.
    distance = cv2.distanceTransform(np.pad(component, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    alpha = np.minimum(distance / 8, 1)[:, :, None]
    return fill + alpha * (base + .8*residual[:, :, None] - fill)


def blend_opaque_plate(source, output, mask):
    """Join a dense black subtitle plate to its exposed background at native resolution."""
    plates = []
    outlined = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if height < 10 or cv2.contourArea(contour) < .75 * width * height:
            continue
        if width < 1.65 * height:
            if width >= .5*height:
                outlined.append(contour)
            continue
        box = np.s_[y:y+height, x:x+width]
        if not opaque_plate(source[box], mask[box]):
            outlined.append(contour)
            continue
        pad = max(16, height // 2)
        crop = np.s_[max(0, y-pad):y+height+pad, max(0, x-pad):x+width+pad]
        active = mask[crop]
        size = (max(1, active.shape[1] // 3), max(1, active.shape[0] // 3))
        # Exclude other nearby lettering and compression fringes from donor colours.
        excluded = cv2.resize(cv2.dilate(active, disk(3)), size, interpolation=cv2.INTER_AREA)
        if excluded.all():
            continue
        small = cv2.resize(source[crop], size, interpolation=cv2.INTER_AREA)
        fill = cv2.resize(cv2.inpaint(small, excluded, 3, cv2.INPAINT_NS),
                          (active.shape[1], active.shape[0]), interpolation=cv2.INTER_CUBIC)
        component = cv2.drawContours(np.zeros((height, width), np.uint8),
                                     [contour - [x, y]], 0, 255, -1) & mask[box]
        bordered = cv2.copyMakeBorder(component, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        distance = cv2.distanceTransform(bordered, cv2.DIST_L2, 3)[1:-1, 1:-1]
        alpha = np.clip(1 - distance / max(7, height * .55), 0, 1)[:, :, None]
        iy, ix = y - crop[0].start, x - crop[1].start
        dest = output[box]
        surface = fill.astype(np.float32)
        surface[iy:iy+height, ix:ix+width] = dest + (fill[iy:iy+height, ix:ix+width] - dest.astype(np.float32)) * alpha
        local_mask = np.zeros_like(active)
        local_mask[iy:iy+height, ix:ix+width] = component
        surface = plate_profiles(source[crop], local_mask, active, surface, height)
        # On softly shaded surfaces an old fill shows up as a solid patch.
        # Textured backgrounds retain the existing pixel-wise stabilization.
        gray = cv2.cvtColor(source[crop], cv2.COLOR_RGB2GRAY).astype(np.float32)
        detail = cv2.absdiff(gray, cv2.GaussianBlur(gray, (0, 0), 1.65))
        visible = cv2.erode((active == 0).astype(np.uint8), disk(5)) != 0
        if visible.any() and np.mean(detail[visible] < 3) >= .65:
            plates.append((x, y, width, height))
            surface = soften_profile_streaks(source, mask, crop, local_mask, surface, height)
        elif visible.any() and np.median(detail[visible]) >= 4:
            area = np.s_[iy:iy+height, ix:ix+width]
            surface[area] = restore_plate_grain(source, mask, (x, y, width, height),
                                                 component, surface[area])
        pixels = np.rint(surface[iy:iy+height, ix:ix+width]).clip(0, 255).astype(np.uint8)
        np.copyto(dest, pixels, where=component[:, :, None] != 0)
    if outlined:
        words = cv2.drawContours(np.zeros_like(mask), outlined, -1, 255, -1) & mask
        # OCR can join a whole caption or separate its highlighted word on the
        # very next frame. Classify the line consistently in both cases.
        gap = max(7, round(min(mask.shape)*.05))
        lines = cv2.dilate(words, np.ones((1, gap), np.uint8))
        for line in cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            gx, gy, gw, gh = cv2.boundingRect(line)
            sl = np.s_[gy:gy+gh, gx:gx+gw]
            group = cv2.drawContours(np.zeros((gh, gw), np.uint8),
                                     [line - [gx, gy]], 0, 255, -1) & words[sl]
            dx, dy, w, h = cv2.boundingRect(group)
            if w >= 3*h and h > 0:
                restore_highlighted_line(source, output, mask, (gx+dx, gy+dy, w, h),
                                         group[dy:dy+h, dx:dx+w])
    return plates


def restore_highlighted_line(source, output, mask, bounds, member):
    """Repair a flattened fill behind a line of light and highlighted outlined words."""
    x, y, width, height = bounds
    box = np.s_[y:y+height, x:x+width]
    active = member != 0
    rgb = source[box]
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    dark = high < 73
    light = (low > 185) & (high-low < 40)
    highlight = (high > 175) & (high-low > 100)
    for ink in (light & active, highlight & active):
        if ink.sum() < .04 * active.sum():
            return False
        outline = (cv2.dilate(ink.astype(np.uint8), disk(2)) != 0) & ~ink
        if not outline.any() or np.mean(dark[outline]) < .36:
            return False

    pad = 2 * height
    crop = np.s_[max(0, y-pad):y+height+pad, max(0, x-pad):x+width+pad]
    holes = mask[crop]
    iy, ix = y-crop[0].start, x-crop[1].start
    local = np.zeros_like(holes)
    local[iy:iy+height, ix:ix+width] = member
    core = cv2.erode(local, disk(5)) != 0
    rim = (cv2.dilate(local, disk(max(8, height//4))) != 0) & (cv2.dilate(holes, disk(5)) == 0)
    if not core.any() or not rim.any():
        return False

    def contrast(image, region):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.percentile(np.abs(gray-cv2.GaussianBlur(gray, (0, 0), 2))[region], 75)

    # A single high-contrast crease or a remnant of the caption can make a
    # damaged guess look detailed. Keep it only when visible gaps agree too.
    ink = (light | highlight | dark) & active
    gaps = active & (cv2.dilate(ink.astype(np.uint8), disk(max(4, height//10))) == 0)
    difference = cv2.absdiff(output[box], rgb).max(axis=2)
    highlight_remains = np.mean(difference[highlight & active] < 18) > .08
    if (not highlight_remains and gaps.sum() > .06*active.sum() and np.mean(difference[gaps] <= 2) > .90
            and contrast(output[crop], core) >= .65*contrast(source[crop], rim)):
        return False
    repaired = sample_texture(source[crop], holes, max(6, round(height*.55)), follow_edges=False)
    np.copyto(output[crop], repaired, where=local[:, :, None] != 0)
    return True


def colour_strokes(image, selection, allowed, cores=None):
    """Complete a caption colour clipped by an adjacent scene-text detection."""
    height, width = selection.shape
    margin = max(3, round(min(height, width) * .016))
    border = max(2, round(height * .004))
    found = np.zeros_like(selection)
    for contour in cv2.findContours(selection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < .09 * width or bw < 1.25 * bh:
            continue
        area = np.s_[max(0,y-margin):min(height,y+bh+margin), max(0,x-margin):min(width,x+bw+margin)]
        rgb, mask = image[area], selection[area]
        hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        floor = cv2.erode(gray, disk(border))
        vivid = (saturation > 77) & (value > 166) & (gray > 75) & (floor < 75)
        seed = vivid & (mask != 0)
        count = np.count_nonzero(seed)
        if count < max(22, .018 * cv2.countNonZero(mask)):
            continue
        bins = np.bincount(hue[seed] // 5, minlength=36)
        dominant = int(np.argmax(bins)) * 5 + 2
        delta = np.abs(hue.astype(np.int16) - dominant)
        same = np.minimum(delta, 180-delta) < 9
        columns = np.nonzero(seed & same)[1]
        if len(columns) < max(16, .44*count) or np.ptp(columns) < .25*bw:
            continue
        # Include antialiasing around each glyph; saturation misses the outline.
        ink = (vivid & same).astype(np.uint8) * 255
        if cores is not None:
            cores[area] |= ink & allowed[area]
        found[area] |= cv2.dilate(ink, disk(border+1))
    return found & allowed


def outlined_ink(patch, selection, frame_height):
    """Isolate light glyphs and their connected dark border inside an OCR line."""
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    radius = max(3,round(frame_height*.005))
    dark = (gray < 75).astype(np.uint8)
    near_dark = cv2.dilate(dark,disk(radius))
    # A saturated highlighted word can be bright in one channel but darker
    # than the neutral letters in luminance. Keep it subject to the same
    # glyph-size, connected dark outline and line-span checks as white ink.
    peak = patch.max(axis=2)
    chroma = np.ptp(patch, axis=2)
    bright = (gray > 152) & (peak > 195)
    white_ink = bright & (chroma < 40) & (near_dark != 0) & (selection != 0)
    if white_ink.sum() >= max(20, .025*np.count_nonzero(selection)):
        bright |= (chroma > 105) & (gray > 75) & (peak > 195)
    bright = bright.astype(np.uint8)
    cores = bright & near_dark & (selection!=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cores)
    seeds = np.zeros_like(gray)
    spans = []
    padded_dark = cv2.copyMakeBorder(dark,2,2,2,2,cv2.BORDER_CONSTANT)
    for label in range(1,count):
        x,y,w,h,pixels = stats[label]
        if not (.004*frame_height <= h <= .060*frame_height and pixels >= 5 and
                w < .18*frame_height and w <= 8*h):
            continue
        area = np.s_[y:y+h,x:x+w]
        component = (labels[area]==label).astype(np.uint8)
        border = cv2.dilate(cv2.copyMakeBorder(component,2,2,2,2,cv2.BORDER_CONSTANT),disk(2))
        border[2:2+h,2:2+w] -= component
        nearby = padded_dark[y:y+h+4,x:x+w+4]
        if cv2.mean(nearby,mask=border)[0] < .28:
            continue
        seeds[area] |= component
        spans.append((x,x+w))
    if len(spans)<2:
        return None
    x,y,w,h = cv2.boundingRect(selection)
    left,right = min(s[0] for s in spans),max(s[1] for s in spans)
    if right-left < .55*w or np.count_nonzero(seeds)<.014*np.count_nonzero(selection):
        return None
    # Capture counters, thick outlines and drop shadows touching the letters.
    # The distance cap prevents a dark object behind a letter becoming part
    # of the caption mask.
    reach = cv2.dilate(seeds,disk(radius))
    # A dark backing plate is itself part of the subtitle. Accept its entire
    # silhouette only when it is bounded in the image and contains glyphs.
    # Dark clothing touching the text should keep its visible pixels.
    # A black backplate can touch dark brown hair or skin. Luminance alone
    # then joins the plate to the edge of the crop, losing its silhouette.
    neutral = ((patch.max(axis=2)<50) & (np.ptp(patch,axis=2)<25)).astype(np.uint8)
    plates = [contour for plane in (neutral,dark) for contour in
              cv2.findContours(plane,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]]
    for contour in plates:
        bx,by,bw,bh = cv2.boundingRect(contour)
        if bx<=0 or by<=0 or bx+bw>=dark.shape[1] or by+bh>=dark.shape[0]:
            continue
        if not .28*h<=bh<=h or bw<bh or bw>w or cv2.contourArea(contour)<.65*bw*bh:
            continue
        area = np.s_[by:by+bh,bx:bx+bw]
        local = (contour-[bx,by]).astype(np.int32)
        outer = cv2.drawContours(np.zeros((bh,bw),np.uint8),[local],0,1,-1)
        if np.count_nonzero(seeds[area] & outer) >= .05*bw*bh:
            reach[area] |= outer
    pieces = (dark & reach & (selection!=0)) | seeds
    count, labels = cv2.connectedComponents(pieces)
    attached = np.zeros(count,np.uint8)
    attached[labels[seeds!=0]] = 255
    ink = attached[labels]
    for edge in cv2.findContours(ink,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        cv2.drawContours(ink,[edge],0,255,-1)
    return cv2.dilate(ink,disk(max(2,radius//2))) & selection


def outlined_words(image, frame_height):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    outlines, _ = cv2.findContours((gray < 64).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    words = []
    for contour in outlines:
        x, y, w, h = cv2.boundingRect(contour)
        if not max(4, .006*frame_height) <= h <= .03*frame_height or w < .4*h:
            continue
        crop = np.s_[y:y+h, x:x+w]
        outer = cv2.drawContours(np.zeros((h,w),np.uint8), [(contour-[x,y]).astype(np.int32)], 0, 255, -1)
        inner = (gray[crop] > 135) & (np.ptp(image[crop],axis=2)<45) & (outer!=0)
        if np.count_nonzero(inner) < max(4, .055*cv2.countNonZero(outer)):
            continue
        luminance = gray[crop][inner]
        level = float(np.median(luminance))
        if np.median(np.abs(luminance-level)) <= 12:
            words.append((x,y,outer,level))
    return words


def style_samples(image, ocr):
    h, w = image.shape[:2]
    rows, cols = ocr.shape
    boxes, _ = cv2.findContours(ocr,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in boxes:
        x,y,bw,bh = cv2.boundingRect(contour)
        if bw < .2*cols or bw < 2*bh:
            continue
        top, bottom = round(y*h/rows), round((y+bh)*h/rows)
        patch = image[top:bottom, round(x*w/cols):round((x+bw)*w/cols)]
        words = outlined_words(patch,h)
        if len(words) >= 3:
            levels = np.array([level for _,_,_,level in words])
            level = np.median(levels)
            matching = [(a,b,m) for a,b,m,v in words if abs(v-level)<=9]
            if len(matching) >= max(3,.75*len(words)):
                centers = [top+b+m.shape[0]/2 for _,b,m in matching]
                yield np.array([np.median(centers)/h, np.median([m.shape[0] for _,_,m in matching])/h, level])


def recurrent_style(samples):
    if not samples:
        return None
    frames, profiles = zip(*samples)
    profiles = np.stack(profiles)
    best, support = None, 0
    for row, height, brightness in profiles:
        match = ((abs(profiles[:,0]-row)<.038) & (abs(profiles[:,1]-height)<.35*height)
                 & (abs(profiles[:,2]-brightness)<9))
        count = len(set(np.array(frames)[match]))
        if count >= 5 and count > support:
            best, support = np.median(profiles[match],axis=0), count
    return best


def stabilize_outlined_line(previous, source, output, writable, style):
    """Reuse a restoration as a whole only while the source line stays still."""
    h = len(writable)
    center, half = round(style[0]*h), max(4,round(3*style[1]*h))
    band = np.s_[max(0,center-half):center+half+1]
    current, result, mask = source[band],output[band],writable[band]
    if previous is not None and previous[0].shape==current.shape:
        delta = cv2.absdiff(previous[0],current)
        if max(cv2.mean(delta)[:3])<1.8:
            rows,cols = mask.shape
            tiles = cv2.resize(delta,(max(1,cols//12),max(1,rows//12)),interpolation=cv2.INTER_AREA)
            if tiles.max()<=10:
                np.copyto(result,previous[1],where=((mask & previous[2])!=0)[:,:,None])
                return previous
    return current.copy(),result.copy(),mask.copy()


def sample_texture(image, holes, height, follow_edges=True):
    """Continue smooth edges and reconstruct local grain from exposed pixels."""
    visible = cv2.erode((holes == 0).astype(np.float32), disk(max(3,round(height*.2))))
    rgb = image.astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    window = (3*height+1,)*2
    support = cv2.blur(visible, window)
    local_mean = cv2.GaussianBlur(gray*visible,(0,0),2.3)/np.maximum(
        .001,cv2.GaussianBlur(visible,(0,0),2.3))
    grain = np.abs(gray-local_mean)
    contrast = cv2.blur(grain*visible,window)/np.maximum(.01,support)

    # Estimate background colour from increasingly local unoccluded samples.
    # A narrow glyph gap must not contribute the grey of the letters themselves.
    small_size = (max(1,image.shape[1]//4),max(1,image.shape[0]//4))
    small = cv2.resize(image,small_size,interpolation=cv2.INTER_AREA)
    hidden = cv2.resize(holes,small_size,interpolation=cv2.INTER_AREA)
    colour = cv2.resize(cv2.inpaint(small,hidden,2,cv2.INPAINT_TELEA),
                        (image.shape[1],image.shape[0])).astype(np.float32)
    pixels = rgb*visible[:,:,None]
    for side in (4*height+1, 2*height+1, height+1, max(3,height//2)):
        fraction = cv2.blur(visible,(side,side))
        average = cv2.blur(pixels,(side,side))/np.maximum(.001,fraction[:,:,None])
        weight = np.clip((fraction-.05)/.25,0,1)[:,:,None]
        colour += (average-colour)*weight

    # Follow the observed inclination of a silhouette across the missing rows.
    smooth_gray = cv2.GaussianBlur(gray,(7,7),1.5)
    gx = cv2.Sobel(smooth_gray,cv2.CV_32F,1,0)/8
    gy = cv2.Sobel(smooth_gray,cv2.CV_32F,0,1)/8
    cross = cv2.blur(visible*gx*gy,window)
    horizontal = cv2.blur(visible*gx*gx,window)
    vertical = cv2.blur(visible*gy*gy,window)
    slope = np.clip(-cross/(horizontal+.05),-.85,.85)
    coherence = np.sqrt((horizontal-vertical)**2+4*cross**2)/(horizontal+vertical+.05)
    yy,xx = np.indices(holes.shape,dtype=np.float32)
    rows = len(yy)
    above = np.maximum.accumulate(np.where(visible!=0,yy,-1),axis=0)
    below = np.minimum.accumulate(np.where(visible!=0,yy,rows)[::-1],axis=0)[::-1]
    paired = (above>=0) & (below<rows)
    above,below = np.clip(above,0,rows-1),np.clip(below,0,rows-1)
    smooth = cv2.GaussianBlur(image,(5,5),1)
    def boundary(row):
        column = xx+(row-yy)*slope
        safe = cv2.remap(visible,column,row,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        return cv2.remap(smooth,np.where(safe>.98,column,xx),row,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    alpha = ((yy-above)/np.maximum(below-above,1))[:,:,None]
    bridge = boundary(above)*(1-alpha)+boundary(below)*alpha
    bridge = cv2.bilateralFilter(bridge,9,9,5)
    texture_weight = 1-paired*np.clip((3.9-contrast)/2.3,0,1)
    # A single strong vertical boundary has contrast, but no repeating grain.
    edge = paired*np.clip((coherence-.75)/.22,0,1)*(horizontal>vertical)
    if follow_edges:
        texture_weight *= 1-edge
    else:
        # A soft skin gradient is not a silhouette. Still continue a strong
        # object boundary if the visible pixels on both sides support it.
        texture_weight = 1-edge*np.clip((np.sqrt(horizontal)-6)/6, 0, 1)
    # Compare the exposed strips by their local colour and grain. Matching the
    # texture scale keeps a fine weave visible without copying shapes onto skin.
    detail = rgb-cv2.GaussianBlur(rgb,(0,0),3)
    texture = np.zeros_like(rgb)
    target = (holes!=0) & (texture_weight>0)
    best = np.full(holes.shape,np.inf,np.float32)
    donor_colour = cv2.blur(rgb*visible[:,:,None],(height+1,)*2)
    local_support = cv2.blur(visible,(height+1,)*2)
    donor_colour /= np.maximum(.01,local_support[:,:,None])
    energy = cv2.blur(grain*visible,(height+1,)*2)/np.maximum(.01,local_support)
    limit = (3*contrast)[:,:,None]
    for offset in (2*height,-2*height,3*height,-3*height):
        if not target.any():
            break
        safe = np.roll((visible!=0)&(local_support>.35),offset,axis=0)
        if offset>0:
            safe[:offset] = False
        else:
            safe[offset:] = False
        donor_energy = np.roll(energy,offset,axis=0)
        cost = np.abs(np.roll(donor_colour,offset,axis=0)-colour).mean(axis=2)+2*np.abs(donor_energy-contrast)
        cost = cv2.blur(cost,(height+1,)*2)
        take = target & safe & (cost<best)
        gain = np.clip(contrast[take]/np.maximum(1,donor_energy[take]),.65,1.4)
        texture[take] = np.clip(np.roll(detail,offset,axis=0)[take]*gain[:,None],-limit[take],limit[take])
        best[take] = cost[take]
    weight = texture_weight[:,:,None]
    filled = (colour+texture)*weight+bridge*(1-weight)
    result = image.copy()
    np.copyto(result,np.clip(filled,0,255).astype(np.uint8),where=holes[:,:,None]!=0)
    return result


def restore_outlined_texture(source, output, mask, style):
    h = mask.shape[0]
    center, relative_height, level = style
    height = max(4,round(relative_height*h))
    top, bottom = max(0,round(center*h)-5*height), min(h,round(center*h)+5*height)
    active = mask[top:bottom]
    if not active.any():
        return
    patch = source[top:bottom]
    words = [(x,y,m) for x,y,m,v in outlined_words(patch,h) if abs(v-level)<12
             and .55*height <= m.shape[0] <= 1.65*height
             and abs(top+y+m.shape[0]/2-center*h)<2*height
             and np.count_nonzero(active[y:y+m.shape[0],x:x+m.shape[1]] & m) > .55*cv2.countNonZero(m)]
    if len(words)<2:
        return
    gray = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    near_dark = cv2.erode(gray,disk(max(1,round(height/6)))) < 65
    core = (np.abs(gray.astype(np.float32)-level)<26) & (np.ptp(patch,axis=2)<45) & near_dark
    holes = np.zeros_like(active)
    rows = np.zeros((len(active),1),np.uint8)
    for x,y,word in words:
        bh,bw = word.shape
        holes[y:y+bh,x:x+bw] |= word
        rows[max(0,y-height//3):y+bh+height//3+1] = 255
    missing = ((holes==0) & core & (rows!=0)).astype(np.uint8)*255
    extra = max(1,round(.09*height))
    missing = cv2.dilate(missing,disk(extra))
    missing[extra:] |= missing[:-extra].copy()
    holes = cv2.dilate(holes | missing,disk(max(1,round(.07*height))))
    shadow = max(1,round(.1*height))
    holes[shadow:] |= holes[:-shadow].copy()
    # Claim a complete detected line, including the OCR margin. Sending the
    # margin through STTN a second time creates a seam along the repaired text.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(active)
    selected = np.zeros_like(active,dtype=bool)
    for label in range(1,count):
        x,y,bw,bh,_ = stats[label]
        rect = np.s_[y:y+bh,x:x+bw]
        member = labels[rect]==label
        evidence = (holes[rect]!=0) & member
        if not evidence.any():
            continue
        left,upper,width,depth = cv2.boundingRect(evidence.astype(np.uint8))
        bright = (gray[rect]>140) & near_dark[rect] & member
        vicinity = cv2.dilate(evidence.astype(np.uint8),disk(max(2,height//3)))
        if max(left,bw-left-width)>height or max(upper,bh-upper-depth)>height*.85:
            if width<bw*.4 or np.count_nonzero(bright & (vicinity==0))>.08*np.count_nonzero(bright):
                continue
        # Colour in the space between recognised letters can be the actual skin
        # or fabric. Reject coloured glyphs when they are unexplained by this mask.
        coloured = (np.ptp(patch[rect],axis=2)>65) & bright & (vicinity==0)
        if np.count_nonzero(coloured)>.08*max(1,np.count_nonzero(bright)):
            continue
        selected[rect] |= member
    if not selected.any():
        return
    # Retain the genuine background in counters and the antialiased gaps.
    sh,sw = holes.shape
    size = (max(1,sw//4),max(1,sh//4))
    coarse = cv2.resize(cv2.inpaint(cv2.resize(patch,size,interpolation=cv2.INTER_AREA),
                         cv2.resize(holes,size,interpolation=cv2.INTER_AREA),2,cv2.INPAINT_TELEA),(sw,sh))
    rgb = patch.astype(np.float32)
    chroma = rgb-rgb.mean(axis=2,keepdims=True)
    background = coarse.astype(np.float32)-coarse.mean(axis=2,keepdims=True,dtype=np.float32)
    opaque = (gray<70) | ((np.abs(gray.astype(np.float32)-level)<13) & (np.ptp(patch,axis=2)<14))
    changed = ((chroma*background).sum(axis=2)<.68*np.maximum(10,(background*background).sum(axis=2))
               ) | (cv2.absdiff(patch,coarse).max(axis=2)>18)
    holes &= cv2.dilate(((opaque|changed) & (holes!=0)).astype(np.uint8)*255,disk(1))
    repaired = sample_texture(patch,holes,height)
    np.copyto(output[top:bottom],repaired,where=selected[:,:,None])
    active[selected] = holes[selected]
    remaining = mask.copy()
    remaining[top:bottom][selected] = 0
    return remaining

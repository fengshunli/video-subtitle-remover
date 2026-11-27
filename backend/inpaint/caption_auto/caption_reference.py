"""Recover visible background from nearby frames for full-frame subtitle search."""
from collections import deque

import cv2
import numpy as np


def nearby_frames(frames, rotate, detect):
    """Sample by presentation time, keeping only a bounded window of small references."""
    refs = deque(maxlen=24)
    last_sample = last_frame = -float("inf")
    exhausted = False
    previous_gray = tracked = None

    def around(seconds):
        nonlocal last_sample, last_frame, exhausted, previous_gray, tracked
        while refs and refs[0][0] < seconds - 1.6:
            refs.popleft()
        while not exhausted and last_frame < seconds + 1.6:
            frame = next(frames, None)
            if frame is None:
                exhausted = True
                break
            if frame.time is None:
                continue
            last_frame = frame.time
            if last_frame < seconds - 1.6:
                continue
            rgb = rotate(frame)
            h, w = rgb.shape[:2]
            factor = min(1., 360 / w, 640 / h)
            gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), None, fx=factor, fy=factor,
                              interpolation=cv2.INTER_AREA)
            exposed = np.zeros_like(gray)
            if previous_gray is not None and tracked is not None:
                # A disappearing caption can reveal the scene for exactly one frame.
                # Measure its own strokes before and after the transition.
                rects, _ = cv2.findContours(tracked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in rects:
                    x, y, bw, bh = cv2.boundingRect(contour)
                    sl = np.s_[y:y+bh, x:x+bw]
                    before = previous_gray[sl]
                    after = gray[sl]
                    if bw < 8 or bh < 4 or cv2.absdiff(before,after).mean() < 5:
                        continue
                    before_edges = cv2.morphologyEx(before,cv2.MORPH_GRADIENT,None)
                    after_edges = cv2.morphologyEx(after,cv2.MORPH_GRADIENT,None)
                    strokes = before_edges > 40
                    if strokes.sum() > 20 and after_edges[strokes].mean() < .53*before_edges[strokes].mean():
                        cv2.rectangle(exposed,(max(0,x-bw//2),max(0,y-bh//2)),
                                      (x+bw+bw//2,y+bh+bh//2),255,-1)
            previous_gray = gray
            sample = last_frame-last_sample >= .38
            if not sample and not exposed.any():
                continue
            scale = min(1., 1280 / max(rgb.shape[:2]))
            if scale < 1:
                rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            letters = detect(rgb)
            if exposed.any():
                # Trust the just-uncovered region, provided the current detector also finds it empty.
                eligible = cv2.resize(exposed,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
                refs.append((last_frame,rgb,cv2.bitwise_or(letters,255-eligible),letters,True))
            if sample:
                # Missing a translucent caption on one sampled frame is not evidence
                # that the underlying pixels are visible. Keep the preceding exclusion.
                protected = letters
                if tracked is not None:
                    old = cv2.resize(tracked,(rgb.shape[1],rgb.shape[0]),interpolation=cv2.INTER_NEAREST)
                    protected = cv2.bitwise_or(old,letters)
                # An initial clean frame often precedes a title fade-in.
                refs.append((last_frame,rgb,protected,letters,tracked is None))
                last_sample = last_frame
                tracked = cv2.resize(letters,(gray.shape[1],gray.shape[0]),interpolation=cv2.INTER_NEAREST)
        return sorted((r for r in refs if .015 <= abs(r[0]-seconds) <= 1.6),
                      key=lambda r: abs(r[0]-seconds))
    return around


def restore_visible_background(original, output, mask, references, seconds=None):
    if not references or not mask.any():
        return
    h, w = mask.shape
    rh, rw = references[0][1].shape[:2]
    size = (rw, rh)
    current = cv2.resize(original, size, interpolation=cv2.INTER_AREA) if (w, h) != size else original
    active = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) if (w, h) != size else mask
    # Group neighboring letters so alignment is measured against local scenery.
    boxes, _ = cv2.findContours(cv2.dilate(active, np.ones((13, 25), np.uint8)),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for box in boxes:
        x, y, bw, bh = cv2.boundingRect(box)
        pad = max(40, min(96, bh + 30))
        x0, y0 = max(0, x-pad), max(0, y-pad)
        sl = np.s_[y0:min(rh, y+bh+pad), x0:min(rw, x+bw+pad)]
        patch, holes = current[sl], active[sl]
        # Ignore strong caption edges when estimating motion.
        hidden = cv2.dilate(holes, np.ones((11, 11), np.uint8))
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        corners = cv2.goodFeaturesToTrack(gray, 160, .006, 5, mask=255-hidden)
        if corners is None or len(corners) < 9:
            continue
        total = np.zeros(gray.shape, np.float32)
        color = np.zeros(patch.shape, np.float32)
        ink = gray.astype(np.float32) - cv2.GaussianBlur(gray,(0,0),2.5)
        strokes = (np.abs(ink)>12) & (holes!=0)
        # A caption transition can expose the original scene for only two frames.
        # Prefer uncovered references and use temporally separated alternatives.
        # In a uniform surface there is nothing to recover. A faint word
        # in another reference would otherwise get imprinted on the fill.
        prediction = cv2.resize(output[round(y0*h/rh):round(sl[0].stop*h/rh),
                               round(x0*w/rw):round(sl[1].stop*w/rw)],
                        (gray.shape[1],gray.shape[0]))
        luminance = cv2.cvtColor(prediction,cv2.COLOR_RGB2GRAY).astype(np.float32)
        mean = cv2.blur(luminance,(31,31))
        variance = np.maximum(cv2.blur(luminance*luminance,(31,31))-mean*mean,0)
        texture_weight = np.clip((np.sqrt(variance)-1.5)/3,0,1)
        candidates = sorted(references, key=lambda ref: cv2.countNonZero(cv2.bitwise_and(ref[2][sl], holes)))
        tried = []
        for timestamp, image, excluded, letters, newly_exposed in candidates:
            if any(abs(timestamp-other) < .12 for other in tried):
                continue
            if len(tried) >= 9:
                break
            tried.append(timestamp)
            donor = image[sl]
            donor_gray = cv2.cvtColor(donor, cv2.COLOR_RGB2GRAY)
            # A crossfade can defeat OCR while leaving the same word faintly
            # visible at its screen coordinates. Reject that donor before warping.
            # A replacement caption can retain the first word while revealing
            # the rest. Correlation inside a known exclusion says nothing about
            # the pixels this reference could actually contribute.
            detail_only = False
            if np.count_nonzero(strokes) >= 32:
                detail = donor_gray.astype(np.float32) - cv2.GaussianBlur(donor_gray,(0,0),2.5)
                if matching_strokes(ink[strokes], detail[strokes]):
                    visible = strokes & (excluded[sl] == 0)
                    if visible.sum() < 32 or matching_strokes(ink[visible], detail[visible]):
                        continue
                    detail_only = True
            pts, ok, _ = cv2.calcOpticalFlowPyrLK(gray, donor_gray, corners, None, maxLevel=2)
            back, good, _ = cv2.calcOpticalFlowPyrLK(donor_gray, gray, pts, None, maxLevel=2)
            keep = ok.ravel().astype(bool) & good.ravel().astype(bool) & (np.linalg.norm(back-corners, axis=2).ravel()<1.25)
            if keep.sum() < 9:
                continue
            affine, inliers = cv2.estimateAffinePartial2D(corners[keep], pts[keep], ransacReprojThreshold=1.8)
            if affine is None or inliers.sum() < max(8, keep.sum()*(.42 if newly_exposed else .65)):
                continue
            transform = dict(dsize=(gray.shape[1],gray.shape[0]), flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            warped = cv2.warpAffine(donor, affine, **transform)
            forbidden = cv2.warpAffine(excluded[sl], affine, borderValue=255, **transform)
            # Validate the warp locally on unmodified pixels. Cuts and independently
            # moving objects must not lend colour to an unrelated surface.
            reference_letters = cv2.warpAffine(letters[sl], affine, borderValue=255, **transform)
            known = ((hidden == 0) & (reference_letters == 0)).astype(np.float32)
            # A one-pixel registration error on wrinkles is harmless and must not
            # disqualify the few frames in which the underlying face is visible.
            delta = cv2.absdiff(cv2.GaussianBlur(patch,(7,7),0),
                                cv2.GaussianBlur(warped,(7,7),0)).max(axis=2)
            if known.sum()<50 or cv2.mean(delta, mask=known.astype(np.uint8))[0]>24:
                continue
            window = max(65, min(151, bh*2+1))
            near = cv2.boxFilter(known, -1, (window,window))
            err = cv2.boxFilter(delta*known, -1, (window,window))/np.maximum(near,.001)
            # A stationary camera can film a changing surface (e.g. cream disappearing
            # from skin). Matching motion elsewhere does not establish a clean donor.
            inconsistent = cv2.boxFilter(known*(delta>12), -1, (window,window))/np.maximum(near,.001)
            confidence = np.clip((14-err)/5,0,1)*np.clip((.38-inconsistent)/.15,0,1)*np.clip(near/.18,0,1)
            weight = confidence*(forbidden==0)
            # Feather availability at a reference caption boundary. It is not
            # a real edge of the scene (e.g. across a moving mouth).
            clearance = cv2.distanceTransform((forbidden==0).astype(np.uint8),cv2.DIST_L2,3)
            weight *= np.minimum(clearance/12,1)
            if newly_exposed:
                # A verified disappearing subtitle provides the genuine surface.
                # Its missing texture in the STTN estimate must not lower confidence.
                trusted = confidence*(forbidden == 0)*np.minimum(clearance/8, 1)
                # A short subtitle transition can expose a moving mouth for a
                # single frame. The lips deform locally despite a valid warp.
                # Allow this evidence only across a few frames on a matching shot.
                if seconds is not None and abs(timestamp-seconds) <= .16:
                    rim = (cv2.dilate(holes, np.ones((41,41),np.uint8)) != 0) & (known != 0)
                    if rim.sum() >= 50 and np.mean(delta[rim] <= 16) >= .5:
                        trusted = (forbidden == 0)*np.minimum(clearance/8, 1)
                weight = np.maximum(weight, trusted)
            else:
                weight *= texture_weight
            weight *= holes != 0
            if detail_only:
                # Only the uncovered strokes disproved the fade. Use their fine
                # texture without borrowing a moving surface's lighting or tone.
                # A 15-pixel filter must not touch a remaining caption or border.
                safe = cv2.erode((forbidden == 0).astype(np.uint8), np.ones((15,15), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=0)
                weight *= safe
                donor_rgb = warped.astype(np.float32)
                smooth = cv2.GaussianBlur(donor_rgb, (15,15), 3)
                base = cv2.GaussianBlur(prediction.astype(np.float32), (15,15), 3)
                warped = np.rint(np.clip(base + donor_rgb - smooth, 0, 255))
            color += weight[:,:,None]*warped
            total += weight
            if np.mean(total[holes!=0] >= 2) > .99:
                break
        if not total.any():
            continue
        # Boundaries and uncertain matches blend into the STTN prediction.
        weight = np.minimum(total, 1.)
        recovered = color / np.maximum(total,.0001)[:,:,None]
        sx, sy = w/rw, h/rh
        dst = np.s_[round(y0*sy):round(sl[0].stop*sy), round(x0*sx):round(sl[1].stop*sx)]
        dest = output[dst]
        native = (dest.shape[1], dest.shape[0])
        alpha = cv2.resize(weight, native) * (mask[dst]!=0)
        adjusted = cv2.resize(recovered*weight[:,:,None], native)
        np.copyto(dest,np.clip(dest*(1-alpha[:,:,None])+adjusted,0,255).astype(np.uint8),
                  where=alpha[:,:,None]>0)


def matching_strokes(original, donor):
    overlap = float(np.sum(original * donor))
    energy = np.sum(original * original)
    return overlap > .08 * energy and overlap > .34 * np.sqrt(energy * np.sum(donor * donor))

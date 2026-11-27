"""Screen-fixed caption evidence shared across frames of one video."""
import av
import cv2
import numpy as np
from .caption_texture import colour_strokes, disk, recurrent_style, style_samples


def contours(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def line_geometry(box, shape):
    x, y, width, height = box
    h, w = shape
    return (x + width / 2) / w, (y + height / 2) / h, width / w, height / h


def caption_tracks(masks, raw_boxes=None):
    """Find recurring screen-aligned lines, keeping independent subtitle layers."""
    samples = []
    for i, mask in enumerate(masks):
        boxes = raw_boxes[i] if raw_boxes is not None else [cv2.boundingRect(c) for c in contours(mask)]
        samples.append([line_geometry(b, mask.shape) for b in boxes if b[2] >= 1.15*b[3]])
    tracks = []
    for lines in samples:
        for cx, cy, width, height in lines:
            if abs(cx-.5) > .12 or width < .09 or not .008 <= height <= .17:
                continue
            if any(abs(cy-y) < .28*height and abs(cx-x) < .028 for x,y,_,_,_ in tracks):
                continue
            support = []
            for frame in samples:
                matches = [b for b in frame if abs(b[0]-cx) < .065 and
                           abs(b[1]-cy) < max(.007,.38*height) and .5*height < b[3] < 1.8*height]
                if matches:
                    support.append(min(matches, key=lambda b: abs(b[1]-cy)+abs(b[0]-cx)))
            if len(support) < max(3, int(np.ceil(len(samples)*.12))):
                continue
            xs, ys, widths, heights = np.array(support).T
            if np.median(np.abs(xs-np.median(xs))) > .025:
                continue
            if np.quantile(widths,.8) < .22 or (
                    abs(np.median(xs)-.5)>.045 and np.median(widths)<.45):
                continue
            # Compact, unchanging footer logos (and full-width shopping UI)
            # are also screen-fixed. A changing caption has varying line lengths.
            crowded_footer = cy > .94 and sum(
                any(abs(b[0]-cx)>.22 and abs(b[1]-cy)<.04 for b in frame) for frame in samples
            ) >= .5*len(support)
            if cy > .9 and (crowded_footer or np.ptp(np.quantile(widths,[.15,.85]))<.14):
                continue
            if cy < .045 and np.median(widths)<.5 and np.ptp(np.quantile(widths,[.15,.85]))<.12:
                continue
            tracks.append((float(np.median(xs)),float(np.median(ys)),
                           float(np.median(widths)),float(np.median(heights)),0))
    # Off-centre, left/right aligned subtitles can change width while the
    # anchored edge stays put. A static comment card lacks that variation.
    for lines in samples:
        for cx,cy,width,height in lines:
            if abs(cx-.5)<.1 or not .012<=height<=.09 or width<.18:
                continue
            for side in (-1,1):
                edge = cx+side*width/2
                if any(s==side and abs(edge-x)<.025 and abs(cy-y)<height*.5 for x,y,_,_,s in tracks):
                    continue
                widths = []
                for frame in samples:
                    matches = [bw for x,y,bw,bh in frame if abs(x+side*bw/2-edge)<.02
                               and abs(y-cy)<.35*height and .7*height<bh<1.35*height]
                    if matches:
                        widths.append(max(matches))
                if len(widths)>=max(5,.45*len(samples)) and np.ptp(np.quantile(widths,[.15,.85]))>.20:
                    tracks.append((edge,cy,float(np.median(widths)),height,side))
    return tracks


def on_track(box, shape, tracks):
    cx, cy, width, height = line_geometry(box, shape)
    return any(abs(cx+side*width/2-x) <= (.04 if side else .08) and abs(cy-y) <= max(.009,.50*bh)
               and .35*bh <= height <= 2.2*bh and width >= min(.075,.45*bw)
               for x,y,bw,bh,side in tracks)


def printed_rows(image, boxes, accept):
    """Find rows of a printed label that cross a learned subtitle baseline."""
    if len(boxes) < 4 or accept is None:
        return []
    shape = image.shape[:2]
    aligned = [(box, accept(box, shape)) for box in boxes]
    protect = []
    for (x,y,w,h), accepted in aligned:
        if not accepted or w < 2*h:
            continue
        cy = y + h/2
        # Nearby rows with a common margin and similar type size indicate
        # a block of print. It must continue beyond the subtitle tracks.
        neighbours = [(b,ok) for b,ok in aligned if abs(b[0]-x) < .67*h
                      and abs(b[1]+b[3]/2-cy) < 3.9*h and .55*h < b[3] < 1.65*h
                      and .54*w < b[2] < 1.85*w]
        rows = sorted(b[1]+b[3]/2 for b,_ in neighbours)
        if len(rows)<4 or np.count_nonzero(np.diff(rows)>.33*h)<3 or rows[-1]-rows[0]<2.05*h or all(ok for _,ok in neighbours):
            continue
        crop = image[max(0,y):y+h,max(0,x):x+w]
        if not crop.size:
            continue
        gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
        level = np.median(gray)
        if level < 110 or np.mean(gray < level-40) < .075:
            continue
        _,saturation,value = cv2.split(cv2.cvtColor(crop,cv2.COLOR_RGB2HSV))
        vivid = (saturation>85) & (value>175) & (gray>100)
        if vivid.mean() < .065:
            protect.append((x,y,w,h))
    return protect


def restore_flat_caption_panels(source, output, selection, allowed):
    """Recover letters enclosed by a locally uniform rectangular title card."""
    restored = np.zeros_like(selection)
    h, w = selection.shape
    for contour in contours(selection):
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 2*bh or bw < .12*w:
            continue
        margin = max(6, round(bh*.55))
        left, top = max(0,x-margin), max(0,y-margin)
        area = np.s_[top:min(h,y+bh+margin), left:min(w,x+bw+margin)]
        crop = source[area]
        # The flat background can occupy very little of a row through bold
        # glyphs. Its outer contour still encloses the counters and shadows.
        sample = source[y:y+bh:3,x:x+bw:3].astype(np.int32)
        bins = sample//16
        indices = bins[:,:,0]*256 + bins[:,:,1]*16 + bins[:,:,2]
        hist = np.bincount(indices.ravel(),minlength=4096)
        mode = hist.argmax()
        if hist[mode] < .15*indices.size:
            continue
        colour = np.median(sample[indices==mode],axis=0).astype(np.int16)
        near = np.max(np.abs(crop.astype(np.int16)-colour),axis=2)<=19
        for outer in contours(near.astype(np.uint8)):
            bx,by,ww,hh = cv2.boundingRect(outer)
            if ww < bw*.84 or hh < bh*.55 or cv2.contourArea(outer)<.92*(ww-1)*(hh-1):
                continue
            # An adjacent solid object must not qualify as a subtitle panel.
            if not (bx <= x+bw/2-left < bx+ww and by <= y+bh/2-top < by+hh):
                continue
            inside = cv2.drawContours(np.zeros(near.shape,np.uint8),[outer],0,255,-1)
            if np.count_nonzero(near & (inside!=0)) < .40*cv2.countNonZero(inside):
                continue
            writable = (inside!=0) & (allowed[area]!=0) & (selection[area]!=0)
            if np.count_nonzero(writable & ~near) < .025*bw*bh:
                continue
            # Repaint antialiased pixels as well. They can be almost the same
            # colour as the card but retain a faint, readable letter outline.
            np.copyto(output[area],colour.astype(np.uint8),where=writable[:,:,None])
            restored[area][writable] = 255
    return restored



def learn_lines(images, detections):
    if len(images) < 6:
        return []
    samples = np.stack(images)
    ordered = np.sort(samples, axis=0)
    n, h, w = samples.shape
    spread = cv2.subtract(ordered[-1-n//6], ordered[n//6])
    median = ordered[n//2]
    contrast = cv2.absdiff(median, cv2.GaussianBlur(median, (0, 0), 2))
    votes = np.count_nonzero(detections, axis=0)
    core = ((spread < 32) & (contrast > 18) & (votes >= .58*n)).astype(np.uint8)
    grouped = cv2.dilate(core, np.ones((3, max(7, w//24)), np.uint8))
    lines = []
    for contour in contours(grouped):
        x, y, width, height = cv2.boundingRect(contour)
        if width < max(w*.16, height*3) or height > h*.13:
            continue
        area = np.s_[y:y+height, x:x+width]
        context = spread[max(0,y-height):min(h,y+height*2), x:x+width]
        if np.median(context) < 38 or core[area].sum() < width*.6:
            continue
        lines.append((x, y, median[area].copy(), core[area].copy()))
    return lines


class CaptionLayout:
    tracks = None

    def __init__(self, source, duration, rotation, convert, detect, collect_boxes=False):
        images, detections, raw_boxes = [], [], []
        self.lines = []
        self.outlined_style = None
        styles = []
        self.size = None
        # Bounded in duration and resolution, independent of video frame rate.
        with av.open(source) as reader:
            stream = reader.streams.video[0]
            start = (stream.start_time or 0) * float(stream.time_base)
            for t in np.linspace(0, max(0, duration-.2), 17):
                target = start+t
                try:
                    reader.seek(int(target / stream.time_base), stream=stream)
                except av.FFmpegError:
                    # Some playable containers have no seek index. Sequential
                    # detection and inpainting still work on those files.
                    return
                frame = next((f for f in reader.decode(stream) if f.time is not None and f.time >= target-.001), None)
                if frame is None:
                    continue
                image = convert(frame, rotation)
                h, w = image.shape[:2]
                scale = min(1, 640/max(h,w))
                size = (max(1, round(w*scale)), max(1, round(h*scale)))
                if self.size and self.size != size:
                    return
                self.size = size
                small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                images.append(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
                boxes = []
                detections.append(detect(small, boxes_out=boxes) if collect_boxes else detect(small))
                raw_boxes.append(boxes)
                styles.extend((len(images), style) for style in style_samples(image, detections[-1]))
        self.lines = learn_lines(images, detections)
        self.outlined_style = recurrent_style(styles)
        if len(images) >= 6 and duration >= .45:
            self.tracks = caption_tracks(detections, raw_boxes if collect_boxes else None)

    def accept_box(self, box, shape):
        return self.tracks is None or on_track(box,shape,self.tracks)

    def select(self, image, detected, allowed):
        dynamic, fixed = self.selections(image, detected, allowed)
        return dynamic | (fixed & allowed)

    def selections(self, image, detected, allowed):
        h, w = detected.shape
        boxes = [cv2.boundingRect(c) for c in contours(detected)]
        fixed = np.zeros_like(detected)
        bands = []
        if self.lines:
            gray = cv2.cvtColor(cv2.resize(image, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
            sx, sy = w/self.size[0], h/self.size[1]
            for x, y, template, core in self.lines:
                rows, cols = core.shape
                if self.tracks is not None and not on_track((x,y,cols,rows), gray.shape, self.tracks):
                    continue
                patch = gray[y:y+rows, x:x+cols]
                if np.mean(cv2.absdiff(template, patch)[core != 0] < 40) < .72:
                    continue
                left, top = round(x*sx), round(y*sy)
                right, bottom = round((x+cols)*sx), round((y+rows)*sy)
                dst = fixed[top:bottom, left:right]
                if dst.size:
                    dst[:] |= cv2.resize(core*255, (dst.shape[1], dst.shape[0]), interpolation=cv2.INTER_NEAREST)
                    bands.append((left, top, right, bottom))
        # Include antialiasing and outlines beyond the stable glyph interiors.
        radius = max(2, round(min(w,h)/180))
        fixed = cv2.dilate(fixed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2))
        dynamic = np.zeros_like(detected)
        dense = len(boxes) >= 5 and np.ptp([b[1] for b in boxes]) > h*.24
        for x, y, bw, bh in boxes:
            if self.tracks is not None:
                # Each OCR polygon has already been checked, before dilation
                # can join a real caption to unrelated package lettering.
                area = np.s_[y:y+bh,x:x+bw]
                dynamic[area] |= detected[area]
                # A few strokes of a changing word can coincidentally match
                # the persistent-title template. Excluding those islands
                # from STTN also lets their old ink bleed into the fill.
                part = fixed[area]
                if part.any():
                    _,_,sw,sh = cv2.boundingRect(part)
                    if sw < .78*bw or sh < .55*bh or cv2.countNonZero(part)<.13*bw*bh:
                        part[:] = 0
                    else:
                        # A short clip may contain only a few phrases. The
                        # learned template can span both lines yet cover only
                        # fragments of the current letters. Verify the actual
                        # bright strokes against their dark outlines.
                        patch = image[area]
                        gray = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
                        radius = max(2,round(h*.004))
                        floor = cv2.erode(gray,cv2.getStructuringElement(
                            cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
                        strokes = (gray>148) & (floor<75) & (patch.max(axis=2)>186) & (detected[area]!=0)
                        if np.count_nonzero(strokes & (part==0)) > max(8,.035*np.count_nonzero(strokes)):
                            part[:] = 0
                continue
            if any(y < b and y+bh > t and min(x+bw,r)-max(x,l) > .5*min(bw,r-l)
                   for l,t,r,b in bands):
                continue
            area = np.s_[y:y+bh,x:x+bw]
            if dense:
                # In a cluster of packaging print, accept separate overlay lines
                # only with strong outlined glyphs, common in dynamic captions.
                patch = image[area]
                gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
                side = 2*max(1, round(min(w,h)/230))+1
                floor = cv2.erode(gray, np.ones((side, side), np.uint8))
                bright = (gray > 185) | ((patch.max(axis=2) > 185) & (gray > 110))
                outlined = bright & (floor < 65)
                if bw < 2.5*bh or outlined.mean() < .115:
                    continue
            dynamic[area] |= detected[area]
        return cv2.bitwise_and(dynamic, allowed), fixed


def restore_fixed_lines(source, output, fixed, allowed):
    # A persistent title can cover the same image coordinates throughout a shot.
    # Propagate nearby visible colours from coarse to fine; borrowing a different
    # frame can paste product print or facial features into the title.
    recoverable = None
    changes = np.diff(np.pad(fixed.any(axis=1).astype(np.int8),1))
    for top,bottom in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1)):
        left,_,width,_ = cv2.boundingRect(fixed[top:bottom])
        margin = max(16, 2*(bottom-top))
        area = np.s_[max(0,top-margin):bottom+margin, max(0,left-margin):left+width+margin]
        hidden = fixed[area]
        writable = (hidden!=0) & (allowed[area]!=0)
        if not writable.any():
            continue
        weights = [(hidden==0).astype(np.float32)]
        colours = [source[area].astype(np.float32)*weights[0][:,:,None]]
        while min(weights[-1].shape)>6:
            weights.append(cv2.pyrDown(weights[-1]))
            colours.append(cv2.pyrDown(colours[-1]))
        if not weights[-1].any():
            continue
        filled = colours[-1]/np.maximum(weights[-1][:,:,None],.0001)
        for colour,weight in reversed(list(zip(colours[:-1],weights[:-1]))):
            filled = cv2.pyrUp(filled,dstsize=(colour.shape[1],colour.shape[0]))
            known = np.minimum(weight*1.2,1)[:,:,None]
            boundary = colour/np.maximum(weight[:,:,None],.001)*known
            filled = filled*(1-known)+boundary
            for _ in range(4):
                filled = cv2.blur(filled,(3,3))*(1-known)+boundary
        # A pyramid alone smears two sides of a real object edge into a
        # horizontal stripe. Use the visible edge neighbourhood to decide
        # where to continue gradients and look for a clean temporal donor.
        visible = weights[0]
        gray = cv2.cvtColor(source[area],cv2.COLOR_RGB2GRAY).astype(np.float32)
        side = max(9, bottom-top+1)
        support = np.maximum(cv2.blur(visible,(side,side)),.001)
        mean = cv2.blur(visible*gray,(side,side))/support
        energy = cv2.blur(visible*gray*gray,(side,side))/support - mean*mean
        textured = np.clip((np.sqrt(np.maximum(energy,0))-15)/25,0,1)
        if np.any(writable & (textured>.15)):
            detail = cv2.inpaint(source[area],hidden,3,cv2.INPAINT_TELEA)
            filled += (detail-filled)*textured[:,:,None]
            if recoverable is None:
                recoverable = np.zeros_like(fixed)
            recoverable[area][writable & (textured>.15)] = 255
        np.copyto(output[area],np.clip(filled,0,255).astype(np.uint8),where=writable[:,:,None])
    return recoverable


class CaptionContinuity:
    """Recover a one-frame OCR dropout only where the same coloured ink is still visible."""

    def __init__(self):
        self.previous = []
        self.time = None

    def recover(self, image, detected, blocked, allowed, seconds):
        visible = detected & ~blocked
        recovered = np.zeros_like(detected)
        radius = max(2, round(len(detected)*.004))
        if self.time is not None and 0 < seconds-self.time <= .15:
            for area, colour, core, outline in self.previous:
                current = image[area]
                if current.shape != colour.shape:
                    continue
                missing = core & (visible[area]==0)
                if np.count_nonzero(missing)<8:
                    continue
                match = core & (cv2.absdiff(current,colour).max(axis=2)<28)
                if np.count_nonzero(match) < .72*np.count_nonzero(core) or not (match & missing).any():
                    continue
                # Only the matching strokes and their border may be written.
                ink = cv2.dilate(match.astype(np.uint8)*255,disk(radius+2)) & outline
                recovered[area] |= ink

        # Record observations, never a mask inferred from the preceding frame.
        self.previous = []
        self.time = seconds
        cores = np.zeros_like(detected)
        observed = colour_strokes(image, detected, allowed, cores)
        groups = cv2.dilate(observed, np.ones((3,2*radius+1),np.uint8))
        for contour in contours(groups):
            x,y,w,h = cv2.boundingRect(contour)
            if w < 1.3*h or w < .055*detected.shape[1]:
                continue
            area = np.s_[y:y+h,x:x+w]
            rgb = image[area]
            core = cores[area]!=0
            if np.count_nonzero(core)>=20:
                self.previous.append((area,rgb.copy(),core,observed[area].copy()))
        return recovered & allowed, observed


class StableComposite:
    def __init__(self):
        self.anchor = self.output = self.mask = None
        self.plate_contexts = {}

    def plate_reuse(self, source, mask, plates, reuse):
        """Hold a filled plate only while the visible scene at its boundary stays still."""
        previous, self.plate_contexts = self.plate_contexts, {}
        for x, y, w, h in previous.keys() - set(plates):
            reuse[y:y+h, x:x+w] = False
        for box in plates:
            x, y, w, h = box
            pad = max(10, h // 2)
            crop = np.s_[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad]
            active = mask[crop]
            pixels = source[crop]
            old = previous.get(box)
            if old is not None and np.array_equal(old[1], active):
                # Compare against the frame that supplied the cached fill. The
                # opaque lettering can remain unchanged across substantial motion.
                visible = cv2.erode((active == 0).astype(np.uint8), disk(3)) != 0
                if visible.any():
                    change = cv2.absdiff(pixels, old[0]).max(axis=2)[visible]
                    if (change.mean() < 2.5 and np.mean(change > 10) < .025 and
                            reuse[y:y+h, x:x+w][mask[y:y+h, x:x+w] != 0].all()):
                        self.plate_contexts[box] = old
                        continue
            reuse[y:y+h, x:x+w] = False
            self.plate_contexts[box] = (pixels.copy(), active.copy())

    def apply(self, source, output, mask, plates=()):
        if self.anchor is not None and source.shape == self.anchor.shape:
            # Compare to the source of the reused pixels. Comparing only to
            # the last input would freeze slow camera motion indefinitely.
            delta = cv2.absdiff(source, self.anchor).max(axis=2)
            quiet = (cv2.blur(delta.astype(np.float32), (19,19)) < 4) & (delta < 17)
            reuse = quiet & (mask != 0) & (self.mask != 0)
            combined = mask | self.mask
            rows = cv2.dilate(combined.any(axis=1).astype(np.uint8)[:,None],
                              np.ones((9,1),np.uint8)).ravel()
            edges = np.diff(np.pad(rows.astype(np.int8), 1))
            for top, bottom in zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1)):
                x, _, width, _ = cv2.boundingRect(combined[top:bottom])
                band = np.s_[top:bottom, x:x+width]
                # If the caption changes or a cut crosses the line, replacing
                # just a few glyph-shaped fragments would leave a patchwork.
                change = delta[band]
                if np.mean(change > 18) > .035 or cv2.mean(change)[0] > 4:
                    reuse[band] = False
            if plates or self.plate_contexts:
                self.plate_reuse(source, mask, plates, reuse)
            np.copyto(output, self.output, where=reuse[:,:,None])
            np.copyto(self.anchor, source, where=~reuse[:,:,None])
        else:
            self.anchor = source.copy()
            self.plate_contexts.clear()
            if plates:
                self.plate_reuse(source, mask, plates, np.zeros(mask.shape, dtype=bool))
        self.output = output.copy()
        self.mask = mask.copy()

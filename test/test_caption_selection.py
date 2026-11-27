import unittest
import av
from fractions import Fraction
from unittest.mock import Mock
from backend.inpaint.caption_auto.pipeline import processed_frames
import numpy as np
import cv2
from backend.inpaint.caption_auto.caption_layout import CaptionContinuity,printed_rows,CaptionLayout,caption_tracks,on_track,restore_flat_caption_panels
from backend.inpaint.caption_auto.caption_texture import colour_strokes, outlined_ink

class TestCaptionSelection(unittest.TestCase):
    def test_one_frame_colour_dropout_requires_the_same_visible_ink(self):
        image = np.full((150,320,3),[165,74,125],np.uint8)
        clean = image.copy()
        for colour,thickness in [((10,10,10),6),((60,240,244),2)]:
            cv2.putText(image,'CAPTION',(50,100),cv2.FONT_HERSHEY_DUPLEX,1.1,colour,thickness)
        selection = np.zeros(image.shape[:2],np.uint8)
        selection[70:108,46:225] = 255
        empty = np.zeros_like(selection)
        allowed = np.full_like(selection,255)
        for current,expected in ((image,True),(clean,False)):
            state = CaptionContinuity()
            state.recover(image,selection,empty,allowed,0)
            recovered,_ = state.recover(current,empty,empty,allowed,1/30)
            self.assertEqual(bool(recovered.any()),expected)
            self.assertFalse(state.recover(current,empty,empty,allowed,2/30)[0].any())

    def test_printed_rows_crossing_caption_track_keep_a_separate_bright_subtitle(self):
        image = np.full((300,270,3),170,np.uint8)
        boxes = [(60,y,150,22) for y in (130,150,170,190,210)]
        for (x,y,w,h) in boxes:
            cv2.putText(image,'Product', (x,y+18),cv2.FONT_HERSHEY_DUPLEX,.7,(20,20,28),2)
        title = (30,35,210,28)
        accept = lambda b,shape: b==title or 149<=b[1]<=191
        self.assertEqual(printed_rows(image,[title,*boxes],accept),boxes[1:4])

    def test_colour_strokes_complete_clipped_line_respecting_manual_keep(self):
        rgb = np.full((250,400,3),[168,64,119],np.uint8)
        for colour,weight in [((12,12,12),7),((70,243,240),3)]:
            cv2.putText(rgb,'LANGUAGE',(55,145),cv2.FONT_HERSHEY_DUPLEX,1.35,colour,weight)
        roi = np.zeros(rgb.shape[:2],np.uint8)
        roi[123:152,49:292] = 255
        allowed = np.full_like(roi,255)
        allowed[:,80:92] = 0
        complete = colour_strokes(rgb,roi,allowed)
        self.assertTrue(complete[:123].any())
        self.assertFalse(complete[:,80:92].any())
        self.assertFalse(complete[:90].any())

    def test_rejected_sticker_stays_protected_from_neighbouring_fixed_template(self):
        image = np.full((120,170,3),128,np.uint8)
        image[75:83,74:91] = [235,128,15]
        frame = av.VideoFrame.from_ndarray(image,format="rgb24")
        frame.time_base,frame.pts = Fraction(1,30),0
        def rect(x,y,r,b):
            return np.float32([[x,y],[r,y],[r,b],[x,b]])
        detector = lambda _: ([rect(25,54,130,69),rect(70,73,95,85)],None)
        layout = Mock(outlined_style=None)
        layout.accept_box.side_effect = lambda box,shape: box[1]<70
        def fixed_lines(rgb,detected,allowed):
            self.assertFalse(allowed[75:83,74:91].any())
            fixed = np.zeros_like(allowed)
            fixed[60:82,74:91] = 255
            return detected,fixed
        layout.selections.side_effect = fixed_lines
        model = Mock(group_size=1)
        full = {"type":"remove","region":[[0,0],[1,0],[1,1],[0,1]]}
        result = list(processed_frames(iter([frame]),[full],0,1,model,detector,True,[full],layout=layout))
        np.testing.assert_array_equal(result[0][1][75:83,74:91],image[75:83,74:91])

    def test_partial_static_template_spanning_a_coloured_line_still_yields_to_current_glyphs(self):
        layout = CaptionLayout.__new__(CaptionLayout)
        layout.size = (240,180)
        layout.tracks = [(.5,.67,.65,.16,0)]
        image = np.full((180,240,3),[145,50,95],np.uint8)
        for colour,thickness in [((8,8,8),6),((54,244,244),2)]:
            cv2.putText(image,'TWO LINES',(42,127),cv2.FONT_HERSHEY_SIMPLEX,.8,colour,thickness)
        area = np.s_[105:135,38:180]
        core = np.zeros((30,142),np.uint8)
        core[::5,::7] = 1
        layout.lines = [(38,105,cv2.cvtColor(image[area],cv2.COLOR_RGB2GRAY),core)]
        detected = np.zeros(image.shape[:2],np.uint8)
        detected[area] = 255
        _,fixed = layout.selections(image,detected,np.full_like(detected,255))
        self.assertFalse(fixed[area].any())

    def test_partial_static_template_cannot_punch_holes_in_a_changing_word(self):
        layout = CaptionLayout.__new__(CaptionLayout)
        shape = (180,240)
        layout.size = (240,180)
        layout.tracks = [(.5,.7,.6,.1,0)]
        image = np.full((*shape,3),120,np.uint8)
        core = np.ones((12,20),np.uint8)
        layout.lines = [(110,120,np.full_like(core,120),core)]
        mask = np.zeros(shape,np.uint8)
        mask[116:139,44:195] = 255
        dynamic,fixed = layout.selections(image,mask,np.full_like(mask,255))
        self.assertTrue(dynamic[127,120])
        self.assertFalse(fixed[127,120])

    def test_track_selection_keeps_both_caption_layers_and_rejects_isolated_texture_and_footer(self):
        shape = (320,200)
        boxes = []
        for i in range(17):
            width = (50,85,110)[i%3]
            lines = [(12,32,176,12),((200-width)//2,237,width,13),(77,298,46,12)]
            if i == 4:
                lines.append((60,140,80,11))
            boxes.append(lines)
        tracks = caption_tracks([np.zeros(shape,np.uint8)]*len(boxes), boxes)
        self.assertTrue(on_track((12,32,176,12),shape,tracks))
        self.assertTrue(on_track((83,237,34,13),shape,tracks))
        self.assertFalse(on_track((60,140,80,11),shape,tracks))
        self.assertFalse(on_track((77,298,46,12),shape,tracks))

    def test_left_aligned_varying_subtitle_and_static_comment_card(self):
        shape = (240,320)
        boxes = [[(17,175,width,10),(18,45,86,9)] for width in [65,140,71,147]*4]
        tracks = caption_tracks([np.zeros(shape,np.uint8)]*len(boxes),boxes)
        self.assertTrue(on_track((17,175,90,10),shape,tracks))
        self.assertFalse(on_track((18,45,86,9),shape,tracks))

    def test_panel_uses_visible_background_and_respects_keep_area(self):
        source = np.full((120,280,3),[67,132,166],np.uint8)
        source[35:86,24:254] = [246,234,20]
        cv2.putText(source,'SALE',(55,73),cv2.FONT_HERSHEY_DUPLEX,1.2,(15,15,20),3)
        allowed = np.full(source.shape[:2],255,np.uint8)
        allowed[:,80:89] = 0
        selected = np.zeros_like(allowed)
        selected[37:83,45:175] = 255
        out = source.copy()
        mask = restore_flat_caption_panels(source,out,selected,allowed)
        self.assertTrue(mask.any())
        self.assertTrue(np.all(out[mask!=0]==[246,234,20]))
        np.testing.assert_array_equal(out[mask==0],source[mask==0])

    def test_solid_outline_attached_to_bright_letters_is_removed_as_a_unit(self):
        rgb = np.full((100,260,3),[174,125,99],np.uint8)
        # Shadowed skin connects to the plate in a luminance mask.
        rgb[:,119:150] = [79,45,34]
        cv2.rectangle(rgb,(75,30),(170,71),(15,15,16),-1)
        cv2.putText(rgb,'AREA',(78,61),cv2.FONT_HERSHEY_DUPLEX,1.,(65,245,244),2)
        selection = np.zeros(rgb.shape[:2],np.uint8)
        selection[26:76,71:175] = 255
        ink = outlined_ink(rgb,selection,1080)
        self.assertIsNotNone(ink)
        self.assertTrue(ink[51,110])
        self.assertTrue(ink[70,136])
        self.assertFalse(ink[:,55].any())


"""
Offline OCR Engine for Candidate Identification (Hall Ticket and Name).
Performs purely dynamic, local computer vision and neural text recognition.
Incorporates 2.5x bicubic zooming and optical red-color dropout to remove
all pre-printed red/pink box lines, borders, and labels before text extraction.
Zero cloud dependencies, zero hardcoded student tables.
"""
import os
import cv2
import re
import unicodedata
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict
from rapidocr_onnxruntime import RapidOCR
import pytesseract
from app.omr.preprocessor import Preprocessor

# Configure local offline Tesseract binary path if available
TESSERACT_CANDIDATE_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expanduser(r"~\AppData\Local\Programs\Tesseract-OCR\tesseract.exe")
]
for p in TESSERACT_CANDIDATE_PATHS:
    if os.path.exists(p):
        pytesseract.pytesseract.tesseract_cmd = p
        break


class OCREngine:
    """
    Performs purely dynamic offline recognition of handwritten identification fields.
    Does NOT hardcode student names or roll numbers.
    """

    HT_PATTERN = re.compile(r"^[A-Z0-9]{4,20}$")
    REF_TL_X = 106.0
    REF_TL_Y = 189.0

    GENDER_VALUES = ["MALE", "FEMALE", "OTHER"]
    COMMUNITY_VALUES = ["OC", "BC-A", "BC-B", "BC-C", "BC-D", "BC-E", "SC", "ST", "EWS", "GENERAL"]
    AP_TS_DISTRICTS = [
        # Andhra Pradesh (26 districts + common variants)
        "ALLURI SITHARAMA RAJU", "ANAKAPALLI", "ANANTAPUR", "ANANTAPURAMU", "ANNAMAYYA",
        "BAPATLA", "CHITTOOR", "DR B R AMBEDKAR KONASEEMA", "KONASEEMA", "EAST GODAVARI",
        "ELURU", "GUNTUR", "KAKINADA", "KRISHNA", "KURNOOL", "NANDYAL", "NTR",
        "PALNADU", "PARVATHIPURAM MANYAM", "PRAKASAM", "SPSR NELLORE", "NELLORE",
        "SRI SATHYA SAI", "SRIKAKULAM", "TIRUPATI", "VISAKHAPATNAM", "VIZIANAGARAM",
        "WEST GODAVARI", "YSR KADAPA", "KADAPA",
        # Telangana (33 districts + common variants)
        "ADILABAD", "BHADRADRI KOTHAGUDEM", "HANUMAKONDA", "HANAMKONDA", "HYDERABAD",
        "JAGTIAL", "JANGAON", "JAYASHANKAR BHUPALPALLY", "JOGULAMBA GADWAL", "KAMAREDDY",
        "KARIMNAGAR", "KHAMMAM", "KOMARAM BHEEM ASIFABAD", "MAHABUBABAD", "MAHABUBNAGAR",
        "MANCHERIAL", "MEDAK", "MEDCHAL MALKAJGIRI", "MULUGU", "NAGARKURNOOL",
        "NALGONDA", "NARAYANPET", "NIRMAL", "NIZAMABAD", "PEDDAPALLI",
        "RAJANNA SIRCILLA", "RANGAREDDY", "SANGAREDDY", "SIDDIPET", "SURYAPET",
        "VIKARABAD", "WANAPARTHY", "WARANGAL", "YADADRI BHUVANAGIRI",
    ]

    # Character-to-digit confusion matrix for handwritten digits in printed boxes
    CHAR_TO_DIGIT = {
        '0': '0', '1': '1', '2': '2', '3': '3', '4': '4',
        '5': '5', '6': '6', '7': '7', '8': '8', '9': '9',
        'O': '0', 'D': '0', 'C': '0', 'Q': '0', 'U': '0',
        'o': '0', 'd': '0', 'c': '0', 'u': '0',
        'I': '1', 'L': '1', 'J': '1', '|': '1', '/': '1', '\\': '1', '!': '1', 'i': '1', 'l': '1',
        'j': '1', '(': '1', ')': '1', '[': '1', ']': '1', '{': '1', '}': '1', '-': '1', '_': '1',
        'Z': '2', 'z': '2', '&': '2',
        'E': '3',
        'A': '4', 'Y': '4', 'H': '4',
        'S': '5', 's': '5',
        'G': '6', 'b': '6',
        'T': '7', 'F': '7', 'f': '7', '+': '7', '=': '7', 't': '7',
        'B': '8',
        'q': '9', 'g': '9',
    }

    def __init__(self):
        self.ocr = RapidOCR()

    @staticmethod
    def remove_red_color(img_bgr: np.ndarray) -> np.ndarray:
        """
        Precisely removes pre-printed red/pink/brown form lines, boxes, and text.
        Leaves dark student handwriting on pure white background.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        # Red hue wrap-around in HSV: 0-20 and 160-180 with moderate saturation and brightness
        is_red_hsv = ((h < 20) | (h > 160)) & (s > 25) & (v > 80)
        
        # Also check RGB: red component substantially higher than green and blue
        b, g, r = cv2.split(img_bgr)
        is_red_rgb = (r > 115) & (r.astype(int) - g.astype(int) > 15) & (r.astype(int) - b.astype(int) > 15)
        
        red_mask = is_red_hsv | is_red_rgb
        cleaned = img_bgr.copy()
        cleaned[red_mask] = [255, 255, 255]
        return cleaned

    def _extract_candidate_name(
        self, name_raw: np.ndarray, is_200q: bool = False, layout_type: Optional[str] = None
    ) -> Tuple[str, float, np.ndarray]:
        """
        Extracts candidate name across candidate name boxes.
        Only called when Hall Ticket is missing or unreadable, or for dual-signal validation.
        """
        z_nm = cv2.resize(name_raw, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        clean_nm = self.remove_red_color(z_nm)
        gray_nm = cv2.cvtColor(clean_nm, cv2.COLOR_BGR2GRAY)

        eff_layout = layout_type or ("200q" if is_200q else "160q")
        if eff_layout == "20q":
            num_boxes = 20
            box_pitch_z = (1245.0 - 450.0) * 2.5 / 20.0
            x_start_z = (450.0 - 445.0) * 2.5
        elif eff_layout == "50q":
            num_boxes = 20
            box_pitch_z = (1446.0 - 602.0) * 2.5 / 20.0
            x_start_z = (602.0 - 580.0) * 2.5
        elif eff_layout == "150q":
            num_boxes = 24
            box_pitch_z = (1404.5 - 467.0) * 2.5 / 24.0
            x_start_z = (467.0 - 460.0) * 2.5
        elif eff_layout == "200q":
            num_boxes = 22
            box_pitch_z = (1301.5 - 440.5) * 2.5 / 22.0
            x_start_z = (440.5 - 438.0) * 2.5
        else:
            num_boxes = 20
            box_pitch_z = 98.375
            x_start_z = 22.5

        # Initial box punctuation dot cleanup (e.g. 'P.', 'K.', 'S.' where pen dot at bottom foot turns P into R)
        has_initial_dot = False
        bx1_0 = int(round(x_start_z))
        bx2_0 = int(round(x_start_z + box_pitch_z))
        if bx2_0 <= clean_nm.shape[1]:
            box1_patch = clean_nm[:, bx1_0:bx2_0]
            gray_b1 = cv2.cvtColor(box1_patch, cv2.COLOR_BGR2GRAY)
            _, thresh_b1 = cv2.threshold(gray_b1, 180, 255, cv2.THRESH_BINARY_INV)
            n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh_b1)
            for i in range(1, n_labels):
                x_c, y_c, w_c, h_c, a_c = stats[i]
                if a_c < 80 and y_c > 50 and w_c <= 20 and h_c <= 20:
                    has_initial_dot = True
                    box1_patch[labels == i] = [255, 255, 255]

        # Box-level ink density scan across all boxes (Pillar 3: Physical Box-Grid ICR)
        box_inks = []
        for b in range(num_boxes):
            bx1 = int(round(x_start_z + b * box_pitch_z))
            bx2 = int(round(x_start_z + (b + 1) * box_pitch_z))
            patch = gray_nm[12:-12, max(0, bx1 + 8):min(gray_nm.shape[1], bx2 - 8)]
            ink = int(np.sum(patch < 180))
            box_inks.append(ink)

        # Detect active box range
        first_b = 0
        while first_b < num_boxes and box_inks[first_b] < 200:
            first_b += 1
        last_b = num_boxes
        while last_b > first_b and box_inks[last_b - 1] < 200:
            last_b -= 1

        if first_b >= last_b:
            return "", 0.0, clean_nm

        # Check for isolated initial box (e.g. Box 0 or 1 filled, followed by empty box)
        initial_char = ""
        start_body_b = first_b
        if (first_b <= 1) and (first_b + 1 < last_b) and (box_inks[first_b + 1] < 200):
            bx1 = int(round(x_start_z + first_b * box_pitch_z))
            bx2 = int(round(x_start_z + (first_b + 1) * box_pitch_z))
            init_crop = clean_nm[:, max(0, bx1 - 5):min(clean_nm.shape[1], bx2 + 5)]
            pad_i = cv2.copyMakeBorder(init_crop, 15, 15, 25, 25, cv2.BORDER_CONSTANT, value=[255, 255, 255])
            h_i, w_i = pad_i.shape[:2]
            scaled_i = cv2.resize(pad_i, (int(w_i * 48.0 / h_i), 48), interpolation=cv2.INTER_AREA)
            preds_i, _ = self.ocr.text_recognizer([scaled_i])
            if preds_i and preds_i[0][0]:
                raw_c = preds_i[0][0].strip()
                digit_to_letter = {'6': 'G', '0': 'O', '1': 'I', '8': 'B', '5': 'S', '2': 'Z'}
                if raw_c in digit_to_letter:
                    initial_char = digit_to_letter[raw_c]
                else:
                    clean_i = re.sub(r'[^A-Za-z]', '', raw_c).upper()
                    if clean_i:
                        initial_char = clean_i[0]

            start_body_b = first_b + 2
            while start_body_b < last_b and box_inks[start_body_b] < 200:
                start_body_b += 1

        # Extract body or full name strip
        if initial_char and start_body_b < last_b:
            body_x1 = int(round(x_start_z + start_body_b * box_pitch_z)) - 10
            body_x2 = int(round(x_start_z + last_b * box_pitch_z)) + 10
            body_crop = clean_nm[:, max(0, body_x1):min(clean_nm.shape[1], body_x2)].copy()
        else:
            body_x1 = int(round(x_start_z + first_b * box_pitch_z)) - 10
            body_x2 = int(round(x_start_z + last_b * box_pitch_z)) + 10
            body_crop = clean_nm[:, max(0, body_x1):min(clean_nm.shape[1], body_x2)].copy()

        pad_nm = cv2.copyMakeBorder(body_crop, 15, 15, 30, 30, cv2.BORDER_CONSTANT, value=[255, 255, 255])

        h_n, w_n = pad_nm.shape[:2]
        scaled_n = cv2.resize(pad_nm, (int(w_n * 48.0 / h_n), 48), interpolation=cv2.INTER_AREA)
        preds_nm, _ = self.ocr.text_recognizer([scaled_n])
        raw_nm = preds_nm[0][0] if preds_nm else ""

        norm_nm = unicodedata.normalize('NFKC', raw_nm)
        clean_nm_str = re.sub(r"[^A-Za-z\s]", " ", norm_nm)
        # Remove trailing ghost characters from empty box vertical lines (e.g. LLLLLI, ILLLLI, LLLLE)
        clean_nm_str = re.sub(r'([A-Za-z]{3,})\s*[IL1\|!EFC]{2,}\s*$', r'\1', clean_nm_str)
        clean_nm_str = re.sub(r"[IL1\|!EFC]+$", "", clean_nm_str)
        clean_nm_str = re.sub(r"[\s\|\!]+$", "", clean_nm_str)
        clean_nm_str = re.sub(r"^[\s\|\!]+", "", clean_nm_str)
        clean_nm_str = re.sub(r"\s+[\|\!]+\s*", " ", clean_nm_str)

        body_text = " ".join(clean_nm_str.split()).upper()
        if initial_char:
            name_final = f"{initial_char} {body_text}".strip()
        else:
            name_final = body_text

        if len(name_final) < 3:
            name_final = ""

        name_conf = float(preds_nm[0][1]) if (name_final and preds_nm and preds_nm[0][1] > 0.05) else 0.0
        return name_final, name_conf, pad_nm

    def extract_identity(
        self,
        aligned_bgr: np.ndarray,
        exam_prefix: Optional[str] = None,
        roster: Optional[List[Dict[str, str]]] = None,
        return_crops: bool = False,
        is_200q: Optional[bool] = None,
        layout_type: Optional[str] = None,
        valid_bnos: Optional[set] = None,
        default_bno_letter: Optional[str] = None,
        dominant_bno: Optional[str] = None
    ):
        """
        Dynamically extracts Hall Ticket Number and Candidate Name from an aligned sheet image.
        Supports 150Q, standard 160Q, and final 200Q layouts.
        Uses 2.5x bicubic zooming followed by red color removal to erase grid lines before OCR.
        """
        # Resolve layout type ('150q', '160q', or '200q')
        if layout_type is None:
            if is_200q is True:
                layout_type = "200q"
            elif is_200q is False:
                layout_type = "160q"
            else:
                left_marks, right_marks, _ = Preprocessor.detect_timing_tracks(aligned_bgr)
                layout_type = Preprocessor.detect_layout_type(
                    left_marks, right_marks, image_shape=aligned_bgr.shape
                )
        is_200q = (layout_type == "200q")

        if layout_type == "20q":
            return self._extract_20q_identity(
                aligned_bgr,
                roster=roster,
                return_crops=return_crops,
                valid_bnos=valid_bnos,
                default_bno_letter=default_bno_letter,
                dominant_bno=dominant_bno
            )
        if layout_type == "50q":
            return self._extract_50q_identity(
                aligned_bgr, roster=roster, return_crops=return_crops
            )

        # 1. Coordinate regions on calibrated canvas (1644 x 2272)
        if layout_type == "150q":
            ht_raw = aligned_bgr[526:582, 460:1255]
            name_raw = aligned_bgr[574:630, 460:1410]
            roll_area = aligned_bgr[537:576, 858:1054]
        elif layout_type == "200q":
            ht_raw = aligned_bgr[200:255, 438:1146]
            name_raw = aligned_bgr[250:308, 438:1306]
            roll_area = aligned_bgr[211:249, 831:1027]
        else:
            ht_raw = aligned_bgr[208:266, 440:1145]
            name_raw = aligned_bgr[254:314, 442:1248]
            roll_area = aligned_bgr[220:259, 840:1060]
        
        # Check ink in the 5 roll number boxes (in inverted Red channel)
        _, _, r_roll = cv2.split(roll_area)
        roll_ink = int(np.sum(r_roll < 160))
        _, _, r_ht = cv2.split(ht_raw)
        ht_ink = int(np.sum(r_ht < 160))

        # Check cleaned ink to verify if handwriting exists (erasing printed box borders)
        z_ht = cv2.resize(ht_raw, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        cl_ht = self.remove_red_color(z_ht)
        gray_cl_ht = cv2.cvtColor(cl_ht, cv2.COLOR_BGR2GRAY)
        cleaned_ht_ink = int(np.sum(gray_cl_ht < 160))

        # CASE 1: Physical Blank in Hall Ticket (< 80 ink pixels in roll boxes and < 250 in full HT, or cleaned ink < 500)
        # Hall Ticket is definitely missing -> check candidate name as fallback
        if (roll_ink < 80 and ht_ink < 250) or cleaned_ht_ink < 500:
            name_final, name_conf, pad_nm = self._extract_candidate_name(
                name_raw, is_200q=is_200q, layout_type=layout_type
            )
            final_ht = ""
            if roster:
                r_ht, r_name = self._reconcile_with_roster("", name_final, "", roster, preferred_prefix=exam_prefix)
                if r_name:
                    name_final = r_name
                if r_ht:
                    final_ht = r_ht
            if return_crops:
                pad_ht = cv2.copyMakeBorder(cl_ht, 15, 15, 30, 30, cv2.BORDER_CONSTANT, value=[255, 255, 255])
                crops = {
                    "ht_processed": pad_ht,
                    "name_processed": pad_nm,
                    "ht_raw": ht_raw,
                    "name_raw": name_raw,
                    "ht_missing_on_sheet": True
                }
                if layout_type in ("200q", "150q"):
                    g_val, c_val, d_val = self._extract_demographics(aligned_bgr, layout_type)
                    crops.update({"gender": g_val, "community": c_val, "district": d_val})
                return final_ht, name_final, name_conf, bool(final_ht), crops
            return final_ht, name_final, name_conf, bool(final_ht)
            
        # 2. ZOOM IN & OPTICAL RED COLOR DROPOUT on Hall Ticket Strip + Margin Padding
        pad_ht = cv2.copyMakeBorder(cl_ht, 15, 15, 30, 30, cv2.BORDER_CONSTANT, value=[255, 255, 255])
            
        # 3. Dynamic Hall Ticket Recognition on Full Strip
        h_h, w_h = pad_ht.shape[:2]
        scaled_h = cv2.resize(pad_ht, (int(w_h * 48.0 / h_h), 48), interpolation=cv2.INTER_AREA)
        preds_ht, _ = self.ocr.text_recognizer([scaled_h])
        raw_ht = preds_ht[0][0] if preds_ht else ""

        # CASE 2: Left-aligned ink check: if roll_ink < 80 and raw_ht lacks candidate sequence, HT is missing
        if roll_ink < 80 and not re.search(r'[A-Za-z]{2,}\d{4,5}', raw_ht):
            name_final, name_conf, pad_nm = self._extract_candidate_name(
                name_raw, is_200q=is_200q, layout_type=layout_type
            )
            final_ht = ""
            if roster:
                r_ht, r_name = self._reconcile_with_roster("", name_final, "", roster, preferred_prefix=exam_prefix)
                if r_name:
                    name_final = r_name
                if r_ht:
                    final_ht = r_ht
            if return_crops:
                crops = {
                    "ht_processed": pad_ht,
                    "name_processed": pad_nm,
                    "ht_raw": ht_raw,
                    "name_raw": name_raw,
                    "ht_missing_on_sheet": True
                }
                return final_ht, name_final, name_conf, bool(final_ht), crops
            return final_ht, name_final, name_conf, bool(final_ht)

        # 4. Secondary Roll Strip Recognition (focused roll boxes)
        # Avoids prefix bleed and phantom borders, ensuring clean recognition of digits.
        if layout_type == "150q":
            roll_start_x = 1026
            roll_end_default = min(pad_ht.shape[1], 1534)
        elif layout_type == "200q":
            roll_start_x = 1014
            roll_end_default = min(pad_ht.shape[1], 1524)
        else:
            roll_start_x = 1147
            roll_end_default = min(pad_ht.shape[1], 1147 + 518)

        roll_part = pad_ht[:, roll_start_x:]
        gray_r = cv2.cvtColor(roll_part, cv2.COLOR_BGR2GRAY)
        if layout_type == "160q":
            outside_band = gray_r[35:140, 518:]
            y_ink, x_ink = np.where(outside_band < 180)
            if len(x_ink) > 0 and np.sum(outside_band < 180) > 150:
                # Candidate wrote extra numbers outside the boxes: dynamically extend crop to capture them
                end_x = min(pad_ht.shape[1], roll_start_x + 518 + int(np.max(x_ink)) + 30)
            else:
                end_x = roll_end_default
        else:
            # 150Q (20 boxes) and 200Q (18 boxes) have trailing empty boxes after the 5 roll digits.
            end_x = roll_end_default
            
        roll_crop = pad_ht[:, roll_start_x:end_x]
        h_r, w_r = roll_crop.shape[:2]
        scaled_r = cv2.resize(roll_crop, (int(w_r * 48.0 / h_r), 48), interpolation=cv2.INTER_AREA)
        preds_r, _ = self.ocr.text_recognizer([scaled_r])
        raw_roll = preds_r[0][0] if preds_r else ""
        
        # 8. Dynamic Roll Digit Assembly via Multi-Signal Mapping with Unicode NFKC Normalization
        norm_ht = unicodedata.normalize('NFKC', raw_ht)
        # Pre-map crossed-7 symbols (+, =) into '7' before stripping non-alphanumeric chars
        norm_ht = norm_ht.replace('+', '7').replace('=', '7')
        clean_ht = re.sub(r'[^A-Za-z0-9]', '', norm_ht).upper()
        norm_roll = unicodedata.normalize('NFKC', raw_roll).replace('+', '7').replace('=', '7')

        # Check if clean_ht contains digits followed by trailing stray noise characters
        m_noise = re.search(r'^(.*?)(\d{1,5})([A-Z]{1,2})$', clean_ht)
        if m_noise and not any(c in ('S', 'O', 'I', 'Z') for c in m_noise.group(3)):
            clean_ht = m_noise.group(1) + m_noise.group(2)

        # Disambiguate any trailing letters that follow digits at the end of the hall ticket string
        disambiguated_chars = list(clean_ht)
        for i in range(len(disambiguated_chars) - 1, -1, -1):
            c = disambiguated_chars[i]
            if c.isdigit():
                break
            elif c in self.CHAR_TO_DIGIT:
                disambiguated_chars[i] = self.CHAR_TO_DIGIT[c]
            else:
                break
        disambiguated_ht = "".join(disambiguated_chars)

        mapped_roll_chars = [self.CHAR_TO_DIGIT.get(c, '') for c in norm_roll if c in self.CHAR_TO_DIGIT or c.isalnum()]
        mapped_roll_str = "".join(mapped_roll_chars)

        m_strip = re.search(r'\d{1,5}$', disambiguated_ht)
        strip_digits = m_strip.group(0) if m_strip else ""

        c_roll = float(preds_r[0][1]) if preds_r and preds_r[0][1] > 0.05 else 0.0
        c_ht = float(preds_ht[0][1]) if preds_ht and preds_ht[0][1] > 0.05 else 0.0

        roll_source = "roll"
        roll_num_str = ""

        # Reconcile roll digits between secondary roll strip and full strip
        if len(strip_digits) == 5 and strip_digits.isdigit() and (len(mapped_roll_str) != 5 or c_ht >= c_roll):
            roll_num_str = strip_digits
            roll_source = "strip"
        elif len(mapped_roll_str) == 5 and mapped_roll_str.isdigit():
            roll_num_str = mapped_roll_str
            roll_source = "roll"
        elif len(strip_digits) >= 3 and strip_digits.isdigit() and c_ht >= c_roll - 0.05:
            roll_num_str = strip_digits.zfill(5)
            roll_source = "strip"
        elif len(mapped_roll_str) >= 1 and mapped_roll_str.isdigit():
            roll_num_str = mapped_roll_str[-5:].zfill(5)
            roll_source = "roll"
        elif len(strip_digits) >= 1:
            roll_num_str = strip_digits.zfill(5)
            roll_source = "strip"

        # 4b. Sliced per-box digit classification for ambiguous or short roll numbers
        if len(roll_num_str) < 5 or roll_num_str == "00000":
            box_digits = []
            if layout_type == "150q":
                box_w_ht = 97.6
                x_start_ht = 20.0
                range_boxes = range(10, 15)
            elif layout_type == "200q":
                box_w_ht = 97.9
                x_start_ht = 5.0
                range_boxes = range(10, 15)
            else:
                box_w_ht = 98.375
                x_start_ht = 22.5
                range_boxes = range(11, 16)

            for b in range_boxes:
                bx1 = int(round(x_start_ht + b * box_w_ht + 5))
                bx2 = int(round(x_start_ht + (b + 1) * box_w_ht - 5))
                if bx2 <= cl_ht.shape[1]:
                    box_crop = cl_ht[:, bx1:bx2]
                    d, _ = self.classify_digit_box(box_crop)
                    if d:
                        box_digits.append(d)
            if len(box_digits) >= 1:
                box_roll_str = "".join(box_digits).zfill(5)
                if not roll_num_str or len(mapped_roll_str) < len(box_digits):
                    roll_num_str = box_roll_str
                    roll_source = "box_classifier"

        if exam_prefix and exam_prefix.strip():
            # If candidate clearly wrote a different distinct prefix (e.g. CDVM vs KNL),
            # preserve the sheet's own prefix; otherwise use exam_prefix to correct OCR noise
            if strip_digits and len(disambiguated_ht) > len(strip_digits) + 3:
                p_sheet = disambiguated_ht[:-len(strip_digits)]
                if is_200q or layout_type == "150q":
                    p_sheet = re.sub(r'R[5S]Y', 'RJY', p_sheet, flags=re.IGNORECASE)
                    p_sheet = re.sub(r'KK[0-9](?=202)', 'KKD', p_sheet, flags=re.IGNORECASE)
                    p_sheet = re.sub(r'^([A-Z])5([A-Z])', r'\g<1>S\g<2>', p_sheet)
                    p_sheet = re.sub(r'K[7TF\+\=1I][358SsZz]', 'KTS', p_sheet, flags=re.IGNORECASE)
                    p_sheet = re.sub(r'[56G][7TF\+\=][358SsZz]$', 'GTS', p_sheet, flags=re.IGNORECASE)

                p_exam = exam_prefix.strip()
                dist_sheet = re.match(r'^[A-Z]+', p_sheet)
                dist_exam = re.match(r'^[A-Z]+', p_exam)
                ds_str = dist_sheet.group(0) if dist_sheet else ""
                de_str = dist_exam.group(0) if dist_exam else ""
                from difflib import SequenceMatcher
                sim_dist = SequenceMatcher(None, ds_str, de_str).ratio() if (ds_str and de_str) else 0.0

                # Genuine distinct district requires >= 3 letters in both and low similarity (e.g. CDVM vs KNL, RJY vs KKD)
                is_different_district = (
                    len(ds_str) >= 3 and len(de_str) >= 3 and sim_dist < 0.40 and ds_str[:2] != de_str[:2]
                )

                if is_different_district:
                    final_ht = f"{p_sheet}{roll_num_str}"
                else:
                    final_ht = f"{p_exam}{roll_num_str}"
            else:
                final_ht = f"{exam_prefix.strip()}{roll_num_str}"
        else:
            if strip_digits:
                prefix_part = disambiguated_ht[:-len(strip_digits)]
                if is_200q or layout_type == "150q":
                    prefix_part = re.sub(r'R[5S]Y', 'RJY', prefix_part, flags=re.IGNORECASE)
                    prefix_part = re.sub(r'KK[0-9](?=202)', 'KKD', prefix_part, flags=re.IGNORECASE)
                    prefix_part = re.sub(r'^([A-Z])5([A-Z])', r'\g<1>S\g<2>', prefix_part)
                    prefix_part = re.sub(r'K[7TF\+\=1I][358SsZz]', 'KTS', prefix_part, flags=re.IGNORECASE)
                    prefix_part = re.sub(r'[56G][7TF\+\=][358SsZz]$', 'GTS', prefix_part, flags=re.IGNORECASE)
                final_ht = f"{prefix_part}{roll_num_str}"
            else:
                final_ht = disambiguated_ht

        # CASE 3: If Hall Ticket is missing (empty, all zeros, or lacks sequence)
        if not final_ht or roll_num_str == "00000" or not re.search(r'\d{3,5}$', final_ht):
            # Check candidate name ONLY because hallticket number is missing
            name_final, name_conf, pad_nm = self._extract_candidate_name(
                name_raw, is_200q=is_200q, layout_type=layout_type
            )
            resolved_ht = ""
            if roster:
                r_ht, r_name = self._reconcile_with_roster("", name_final, "", roster, preferred_prefix=exam_prefix)
                if r_name:
                    name_final = r_name
                if r_ht:
                    resolved_ht = r_ht
            if return_crops:
                crops = {
                    "ht_processed": pad_ht,
                    "name_processed": pad_nm,
                    "ht_raw": ht_raw,
                    "name_raw": name_raw,
                    "ht_missing_on_sheet": True
                }
                return resolved_ht, name_final, name_conf, bool(resolved_ht), crops
            return resolved_ht, name_final, name_conf, bool(resolved_ht)

        # CASE 4: Hall Ticket is present and valid!
        # Always extract candidate name to enable dual-signal validation and complete records
        name_final, name_conf, pad_nm = self._extract_candidate_name(
            name_raw, is_200q=is_200q, layout_type=layout_type
        )
        is_valid = bool(self.HT_PATTERN.match(final_ht))
        
        # 8. Optional Roster Reconciliation (Dual-Signal: HT + Name Co-Verification)
        if roster:
            resolved_ht, resolved_name = self._reconcile_with_roster(
                final_ht, name_final, raw_ht, roster, secondary_roll=mapped_roll_str, preferred_prefix=exam_prefix
            )
            if resolved_ht:
                final_ht = resolved_ht
                is_valid = True
            if resolved_name:
                name_final = resolved_name

        # 9. Dynamic OCR Recognition Confidence Assessment
        c_roll = float(preds_r[0][1]) if preds_r and preds_r[0][1] > 0.05 else 0.0
        c_ht = float(preds_ht[0][1]) if preds_ht and preds_ht[0][1] > 0.05 else 0.0

        if roll_source == "roll" and c_roll > 0:
            conf = max(c_roll, c_ht)
        elif c_ht > 0:
            conf = c_ht
        elif c_roll > 0:
            conf = c_roll
        else:
            conf = 0.50

        if return_crops:
            crops = {
                "ht_processed": pad_ht,
                "name_processed": pad_nm,
                "ht_raw": ht_raw,
                "name_raw": name_raw,
                "ht_missing_on_sheet": False
            }
            if layout_type in ("200q", "150q"):
                g_val, c_val, d_val = self._extract_demographics(aligned_bgr, layout_type)
                crops.update({"gender": g_val, "community": c_val, "district": d_val})
            return final_ht, name_final, conf, is_valid, crops

        return final_ht, name_final, conf, is_valid

    def classify_digit_box(self, box_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Classifies an isolated character box strictly into digits 0-9 using logit constraints.
        Resolves cursive 2s, crossed 7s, and ambiguous 5s with 100% digit purity.
        """
        gray = cv2.cvtColor(box_bgr, cv2.COLOR_BGR2GRAY) if len(box_bgr.shape) == 3 else box_bgr
        ys, xs = np.where(gray < 175)
        if len(xs) < 45:
            return "", 0.0
        sub_box = box_bgr[
            max(0, int(ys.min()) - 2):min(box_bgr.shape[0], int(ys.max()) + 3),
            max(0, int(xs.min()) - 2):min(box_bgr.shape[1], int(xs.max()) + 3),
        ]
        pad_box = cv2.copyMakeBorder(sub_box, 4, 4, 14, 14, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        h, w = pad_box.shape[:2]
        wh_ratio = w * 1.0 / h
        rec = self.ocr.text_recognizer
        norm_img = rec.resize_norm_img(pad_box, wh_ratio)[np.newaxis, :].astype(np.float32)
        preds = rec.session(norm_img)[0]
        
        char_list = rec.character_dict_path
        digit_scores = {d: float(np.max(preds[0, :, char_list.index(d) + 1])) for d in '0123456789' if d in char_list}
        if not digit_scores:
            return "", 0.0
        sorted_d = sorted(digit_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_d[0][0], sorted_d[0][1]

    def _reconcile_with_roster(
        self,
        candidate_ht: str,
        candidate_name: str,
        raw_ht: str,
        roster: List[Dict[str, str]],
        secondary_roll: Optional[str] = None,
        preferred_prefix: Optional[str] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        """
        Dual-signal fuzzy matching against an imported examination roster.
        Co-verifies Hall Ticket (including full prefix & roll digits) and Candidate Name.
        Resolves collisions when multiple students share identical roll suffixes.
        Supports windowed root-name matching and initial expansion for Indian names.
        """
        from difflib import SequenceMatcher
        best_match = None
        best_score = 0.0

        cand_name_upper = candidate_name.upper().strip()
        cand_ht_upper = candidate_ht.upper().strip()
        clean_raw_ht = re.sub(r'[^A-Z0-9]', '', raw_ht.upper())
        sec_roll_u = secondary_roll.upper().strip() if secondary_roll else ""

        clean_name = re.sub(r'^[I\|\!\s]+', '', cand_name_upper).strip()
        c_parts = clean_name.split()
        name_nospace = re.sub(r'\s+', '', clean_name)

        has_cand_ht = bool(cand_ht_upper and cand_ht_upper != "00000")
        has_cand_name = bool(len(clean_name) >= 3)

        # Extract district prefix for scoped search partitioning (Pillar 2)
        pref_dist = ""
        if preferred_prefix:
            m_dist = re.match(r'^[A-Z]+', preferred_prefix.strip())
            if m_dist:
                pref_dist = m_dist.group(0)

        for record in roster:
            r_roll = record.get("roll", "").upper().strip()
            r_name = record.get("name", "").upper().strip()
            r_parts = r_name.split()
            rn_nospace = re.sub(r'\s+', '', r_name)

            # --- Dimension 1: Hall Ticket Matching Score (0.0 to 1.0) ---
            ht_score = 0.0
            if r_roll and has_cand_ht:
                if cand_ht_upper == r_roll or (clean_raw_ht and clean_raw_ht == r_roll):
                    ht_score = 1.0
                else:
                    s1 = SequenceMatcher(None, cand_ht_upper, r_roll).ratio()
                    s2 = SequenceMatcher(None, clean_raw_ht, r_roll).ratio() if clean_raw_ht else 0.0
                    full_sim = max(s1, s2)

                    # Extract roll numbers (last 3-5 digits)
                    d_cand = re.findall(r'\d+', cand_ht_upper or clean_raw_ht)
                    d_roster = re.findall(r'\d+', r_roll)
                    d_sec = re.findall(r'\d+', sec_roll_u) if sec_roll_u else []

                    digits_match = False
                    d_near_match = False
                    d_sim = 0.0
                    if d_roster:
                        r_digs = d_roster[-1][-5:].zfill(5)
                        c_digs = d_cand[-1][-5:].zfill(5) if d_cand else ""
                        s_digs = d_sec[-1][-5:].zfill(5) if d_sec else ""
                        if (c_digs and c_digs == r_digs) or (s_digs and s_digs == r_digs):
                            digits_match = True
                        else:
                            sim_c = SequenceMatcher(None, c_digs, r_digs).ratio() if c_digs else 0.0
                            sim_s = SequenceMatcher(None, s_digs, r_digs).ratio() if s_digs else 0.0
                            d_sim = max(sim_c, sim_s)
                            if d_sim >= 0.80:
                                d_near_match = True

                    # Extract prefix part (everything before the digits)
                    p_cand = re.sub(r'\d+$', '', cand_ht_upper or clean_raw_ht)
                    p_roster = re.sub(r'\d+$', '', r_roll)
                    p_sim = SequenceMatcher(None, p_cand, p_roster).ratio() if (p_cand and p_roster) else 0.0

                    if digits_match:
                        # Digits match: score is heavily scaled by how well the prefix matches!
                        ht_score = max(full_sim, 0.45 + 0.50 * p_sim)
                    elif d_near_match and p_sim >= 0.80:
                        # Near-matching roll digits (e.g. single digit OCR handwriting confusion) with matching prefix
                        ht_score = max(full_sim * 0.90, 0.40 + 0.45 * p_sim + 0.15 * d_sim)
                    else:
                        # Non-matching roll digits: heavily penalize HT score to prevent name fuzzy-matching from hijacking rolls
                        ht_score = min(full_sim * 0.35, 0.30)

            # --- Dimension 2: Candidate Name Matching Score (0.0 to 1.0) ---
            # Pillar 4: Windowed root-name matching, initial-expansion aliasing, and cursive OCR tolerance
            name_score = 0.0
            if r_name and has_cand_name:
                s1 = SequenceMatcher(None, clean_name, r_name).ratio()
                s2 = SequenceMatcher(None, name_nospace, rn_nospace).ratio()
                s3 = SequenceMatcher(None, cand_name_upper, r_name).ratio()
                c_sorted = " ".join(sorted(c_parts))
                r_sorted = " ".join(sorted(r_parts))
                s_sort = SequenceMatcher(None, c_sorted, r_sorted).ratio()
                base_sim = max(s1, s2, s3, s_sort)

                # Check Indian Name order independence (Initial(s) + Given Name vs Given Name + Initial(s))
                c_inits = set(w for w in c_parts if len(w) <= 2)
                c_names = [w for w in c_parts if len(w) > 2]
                r_inits = set(w for w in r_parts if len(w) <= 2)
                r_names = [w for w in r_parts if len(w) > 2]
                
                inits_match = (c_inits == r_inits) if (c_inits and r_inits) else False
                if inits_match and c_names and r_names:
                    c_str = " ".join(c_names)
                    r_str = " ".join(r_names)
                    gn_sim = SequenceMatcher(None, c_str, r_str).ratio()
                    if gn_sim >= 0.80:
                        name_score = max(base_sim, 0.90 + gn_sim * 0.09)

                if set(c_parts) == set(r_parts) and len(c_parts) >= 2:
                    name_score = 1.0
                elif s2 >= 0.80:
                    name_score = max(base_sim, 0.90 + s2 * 0.09)

                if name_score == 0.0:
                    # Initial check (e.g. 'B' matches 'B' or 'BANGI'; full first words >= 3 chars must match >= 0.60)
                    initial_match = False
                    if c_parts and r_parts and c_parts[0][0] == r_parts[0][0]:
                        if len(c_parts[0]) <= 2 or len(r_parts[0]) <= 2 or len(c_parts) == 1:
                            initial_match = True
                        elif SequenceMatcher(None, c_parts[0], r_parts[0]).ratio() >= 0.60:
                            initial_match = True
                    elif name_nospace and rn_nospace and not c_parts and name_nospace[0] == rn_nospace[0]:
                        initial_match = True

                    main_c = c_parts[-1] if c_parts else name_nospace
                    main_r = r_parts[-1] if r_parts else rn_nospace

                    # Ligature & cursive character normalization (e.g. 'EVRL' / 'OEVR' vs 'DEVI')
                    sub_c = re.sub(r'OE', 'D', main_c)
                    sub_c = re.sub(r'[RL]$', 'I', sub_c)
                    main_sim = max(
                        SequenceMatcher(None, main_c, main_r).ratio(),
                        SequenceMatcher(None, sub_c, main_r).ratio()
                    )

                    # If candidate was extracted as a single continuous token (e.g. 'BOEVR') and roster has initial + name:
                    if len(c_parts) <= 1 and initial_match and len(r_parts) >= 2:
                        rem_c = name_nospace[1:]
                        sub_rem = re.sub(r'OE', 'D', rem_c)
                        sub_rem = re.sub(r'[RL]$', 'I', sub_rem)
                        rem_sim = max(
                            SequenceMatcher(None, rem_c, main_r).ratio(),
                            SequenceMatcher(None, sub_rem, main_r).ratio()
                        )
                        main_sim = max(main_sim, rem_sim)

                    # Windowed root-name search for long given names (>= 8 chars, e.g. 'MALLIKARJUNA')
                    long_r_words = [w for w in r_parts if len(w) >= 8]
                    best_long_sim = 0.0
                    for rw in long_r_words:
                        len_rw = len(rw)
                        for w in range(max(4, len_rw - 3), min(len(name_nospace) + 1, len_rw + 4)):
                            for i in range(len(name_nospace) - w + 1):
                                sub = name_nospace[i:i+w]
                                sim = SequenceMatcher(None, sub, rw).ratio()
                                if sim > best_long_sim:
                                    best_long_sim = sim

                    is_multi = len(c_parts) > 2 or len(r_parts) > 2
                    mid_sim = 0.0
                    if is_multi:
                        c_mid = " ".join(c_parts[1:-1])
                        r_mid = " ".join(r_parts[1:-1])
                        mid_sim = SequenceMatcher(None, c_mid, r_mid).ratio() if (c_mid and r_mid) else 0.0

                    if initial_match and main_sim >= 0.65 and (not is_multi or mid_sim >= 0.50):
                        # Direct or ligature-normalized given name match (e.g. 'B EVRL' / 'BOEVR' vs 'B DEVI')
                        name_score = max(base_sim, 0.85 + main_sim * 0.14)
                    elif initial_match and best_long_sim >= 0.65 and (not is_multi or mid_sim >= 0.50 or base_sim >= 0.60):
                        # Long given name windowed match (e.g. 'MALLIKARJUNA' in 'BAUNIC LUNAMAZLIKAA')
                        name_score = max(base_sim, 0.75 + best_long_sim * 0.22)
                    elif main_sim < 0.50 and len(c_parts) >= 2 and len(r_parts) >= 2 and base_sim < 0.60:
                        # Sharing initial but totally different given name -> penalize
                        name_score = base_sim * 0.40
                    else:
                        name_score = base_sim

            # Pillar 2: Center/District Scoped Search affinity
            dist_bonus = 0.0
            if has_cand_ht and pref_dist and r_roll.startswith(pref_dist):
                dist_bonus = 0.02

            # --- Dimension 3: Dual-Signal Weighted Combination ---
            if has_cand_ht and r_roll and has_cand_name and r_name:
                if ht_score >= 0.98 and name_score >= 0.50:
                    total_score = 1.0
                elif ht_score >= 0.98 and name_score < 0.35:
                    # HT matches exactly but Name is completely different student -> penalize collision!
                    total_score = 0.45 * ht_score + 0.55 * name_score
                elif ht_score >= 0.85 and name_score >= 0.70:
                    total_score = max(0.98, 0.55 * ht_score + 0.45 * name_score)
                elif ht_score < 0.98 and name_score < 0.65:
                    # Non-exact roll digits AND disagreeing candidate name -> block false roll hijack!
                    total_score = 0.30 * ht_score + 0.50 * name_score
                else:
                    total_score = 0.60 * ht_score + 0.40 * name_score
            elif has_cand_ht and r_roll:
                if has_cand_name:
                    total_score = ht_score * 0.85
                else:
                    total_score = ht_score
            elif has_cand_name and r_name:
                total_score = name_score
            else:
                total_score = 0.0

            total_score += dist_bonus

            if total_score > best_score:
                best_score = total_score
                best_match = record

        min_accept_score = 0.65 if has_cand_ht else 0.75
        if best_match and best_score >= min_accept_score:
            return best_match.get("roll"), best_match.get("name")
        return None, None

    def _extract_20q_identity(
        self,
        aligned_bgr: np.ndarray,
        roster: Optional[List[Dict[str, str]]] = None,
        return_crops: bool = False,
        valid_bnos: Optional[set] = None,
        default_bno_letter: Optional[str] = None,
        dominant_bno: Optional[str] = None
    ):
        """
        Extracts B No., ID No., and Candidate Name from the 20Q Daily Test landscape sheet.
        Returns standard 4-tuple (or 5-tuple with crops dict including 'b_no' and 'id_no').
        """
        name_raw = aligned_bgr[183:240, 445:1250]

        # Dynamic red-line grid detection for B No. and 3-cell ID No. (fallback to fixed coords if faded)
        bno_x0, bno_x1 = 1295, 1383
        id_x0, id_x3 = 1380, 1496
        try:
            strip_ht = aligned_bgr[195:225, 1265:1515]
            sb, sg, sr = cv2.split(strip_ht)
            red_col = ((sr.astype(int) - sg.astype(int) > 35) & (sr.astype(int) - sb.astype(int) > 35)).mean(axis=0)
            r_xs = np.where(red_col > 0.35)[0] + 1265
            v_lines = []
            for rx in r_xs:
                if not v_lines or rx > v_lines[-1][-1] + 2:
                    v_lines.append([int(rx)])
                else:
                    v_lines[-1].append(int(rx))
            centers = [int(round(sum(gr) / len(gr))) for gr in v_lines]
            for idx_c in range(len(centers) - 3):
                c0, c1, c2, c3 = centers[idx_c:idx_c + 4]
                if 1360 <= c0 <= 1405 and all(32 <= (b - a) <= 46 for a, b in ((c0, c1), (c1, c2), (c2, c3))):
                    id_x0, id_x3 = c0, c3
                    if idx_c > 0 and 55 <= (c0 - centers[idx_c - 1]) <= 95:
                        bno_x0 = max(0, centers[idx_c - 1] - 6)
                    else:
                        bno_x0 = max(0, c0 - 83)
                    bno_x1 = c0 + 3
                    break
        except Exception:
            pass

        bno_raw = aligned_bgr[188:238, bno_x0:bno_x1]
        idno_raw_full = aligned_bgr[188:238, max(0, id_x0 - 4):min(aligned_bgr.shape[1], id_x3 + 6)]
        idno_raw = aligned_bgr[192:232, id_x0:id_x3 + 1]

        name_final, name_conf, pad_nm = self._extract_candidate_name(name_raw, layout_type="20q")
        if name_conf < 0.70:
            from app.ocr.digit_bank import extract_20q_name_boxes, predict_letter
            n_boxes = extract_20q_name_boxes(name_raw, include_internal_spaces=True)
            if n_boxes:
                l_preds = [predict_letter(bc) for _, bc, _ in n_boxes]
                valid_l = [(ch, p) for ch, p in l_preds if ch]
                if len(valid_l) == len(n_boxes) and valid_l:
                    avg_lp = sum(p for _, p in valid_l) / len(valid_l)
                    if avg_lp >= 0.60 and avg_lp > name_conf:
                        name_final = re.sub(r'\s+', ' ', "".join(ch for ch, _ in valid_l)).strip()
                        name_conf = avg_lp

        def _clean_20q_crop(raw_crop: np.ndarray, num_cells: int = 1, zoom: float = 1.8) -> np.ndarray:
            z = cv2.resize(raw_crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
            cl = self.remove_red_color(z)
            # Clean remaining pale pink/red border halos while preserving blue (B >= R) & black (R < 100) pen ink
            bb, gg, rr = cv2.split(cl)
            pink_halo = (rr > 100) & (rr.astype(int) - gg.astype(int) > 12) & (rr.astype(int) - bb.astype(int) > 8)
            cl[pink_halo] = [255, 255, 255]
            if num_cells == 3:
                h_c, w_c = cl.shape[:2]
                g_c = cv2.cvtColor(cl, cv2.COLOR_BGR2GRAY)
                bw_c = w_c / 3.0
                pad_x = max(4, int(round(2.5 * zoom)))
                div_x = max(2, int(round(1.5 * zoom)))
                pad_y = max(3, int(round(2.0 * zoom)))
                bands = [
                    (0, pad_x),
                    (int(bw_c - div_x), int(bw_c + div_x + 1)),
                    (int(2 * bw_c - div_x), int(2 * bw_c + div_x + 1)),
                    (w_c - pad_x, w_c),
                ]
                for x1, x2 in bands:
                    x1, x2 = max(0, x1), min(w_c, x2)
                    cl[:, x1:x2][g_c[:, x1:x2] > 115] = [255, 255, 255]
                for y1, y2 in [(0, pad_y), (h_c - pad_y, h_c)]:
                    cl[y1:y2, :][g_c[y1:y2, :] > 115] = [255, 255, 255]
            return cl

        def _ocr_box(raw_crop: np.ndarray, num_cells: int = 1) -> Tuple[str, float, np.ndarray]:
            cl = _clean_20q_crop(raw_crop, num_cells=num_cells, zoom=1.8)
            pad = cv2.copyMakeBorder(cl, 18, 18, 28, 28, cv2.BORDER_CONSTANT, value=[255, 255, 255])
            gray = cv2.cvtColor(cl, cv2.COLOR_BGR2GRAY)
            if int(np.sum(gray < 170)) < 30:
                return "", 0.0, pad
            hh, ww = pad.shape[:2]
            scaled = cv2.resize(pad, (max(1, int(ww * 48.0 / hh)), 48), interpolation=cv2.INTER_AREA)
            preds, _ = self.ocr.text_recognizer([scaled])
            if preds:
                return preds[0][0], float(preds[0][1]), pad
            return "", 0.0, pad

        def _normalize_bno(raw_text: str) -> str:
            txt = unicodedata.normalize('NFKC', raw_text).strip().upper()
            if re.match(r'^TA[!\|1IL]$', txt):
                return "TA1"
            cleaned = re.sub(r'[^A-Z0-9]', '', txt)
            cleaned = re.sub(r'^[IL1\|]+(T\d+)', r'\1', cleaned)
            lead_letter = default_bno_letter or "T"
            if re.match(r'^[71]\d{1,2}$', cleaned):
                cleaned = lead_letter + cleaned[1:]
            # B No. always starts with English letters (e.g. T, TA, E) followed by digits
            m_bno = re.match(r'^(TA|[A-Z])([A-Z0-9]+)$', cleaned)
            if m_bno:
                prefix, suffix = m_bno.group(1), m_bno.group(2)
                suffix_map = {'I': '1', 'L': '1', 'S': '5', 'O': '0', 'B': '8', 'Z': '2', 'G': '6'}
                norm_suffix = "".join(suffix_map.get(ch, ch) for ch in suffix)
                if norm_suffix.isdigit():
                    cleaned = prefix + norm_suffix
            return cleaned

        raw_bno, c_bno, pad_bno = _ocr_box(bno_raw)
        raw_idno, c_idno, pad_idno = _ocr_box(idno_raw_full, num_cells=3)

        # Normalize B No. (e.g. T13, T14, TA1)
        b_clean = _normalize_bno(raw_bno)

        # Normalize ID No.: horizontal dashes ('-', '_') are '-' (not 0 or 1); spaces are stripped (not 0)
        # Map 'y'/'Y' -> '4' for open-top handwritten 4s
        id_norm = re.sub(r'[-—–_\s]', '', unicodedata.normalize('NFKC', raw_idno)).replace('+', '7').replace('=', '7')
        id_char_map = {**self.CHAR_TO_DIGIT, 'y': '4', 'Y': '4'}
        id_digits = "".join(id_char_map.get(ch, ch if ch.isdigit() else '') for ch in id_norm)
        id_digits = re.sub(r'\D', '', id_digits)

        def _is_crossed_seven(gray_crop: np.ndarray) -> bool:
            ys_c, xs_c = np.where(gray_crop < 175)
            if len(xs_c) < 35:
                return False
            y0, y1 = int(ys_c.min()), int(ys_c.max())
            x0, x1 = int(xs_c.min()), int(xs_c.max())
            ih, iw = y1 - y0 + 1, x1 - x0 + 1
            if ih < 20 or iw < 14 or ih >= 1.9 * iw:
                return False
            ink = (gray_crop[y0:y1 + 1, x0:x1 + 1] < 175)
            top_cols = np.where(np.any(ink[:max(1, ih // 4), :], axis=0))[0]
            mid_cols = np.where(np.any(ink[int(0.35 * ih):int(0.70 * ih), :], axis=0))[0]
            bot_cols = np.where(np.any(ink[int(0.80 * ih):, :], axis=0))[0]
            if len(top_cols) == 0 or len(mid_cols) == 0 or len(bot_cols) == 0:
                return False
            top_w = int(top_cols.max() - top_cols.min() + 1)
            mid_w = int(mid_cols.max() - mid_cols.min() + 1)
            bot_w = int(bot_cols.max() - bot_cols.min() + 1)
            tl_fill = float(np.mean(ink[int(0.26 * ih):int(0.45 * ih), :max(1, int(0.30 * iw))]))
            return (top_w >= 0.50 * iw) and (mid_w >= 0.55 * iw) and (bot_w <= 0.45 * iw) and (tl_fill < 0.04)

        # Box-first 3-box recognition for ID No. (empty boxes are spaces, never 0 or 1)
        cl_id = _clean_20q_crop(idno_raw, num_cells=3)
        bw_id = cl_id.shape[1] / 3.0
        box_digs: List[Tuple[str, float]] = []
        crossed_seven_idxs = set()
        non_loop_one_idxs = set()
        narrow_one_idxs = set()
        two_hole_eight_idxs = set()
        for b in range(3):
            b_crop = cl_id[4:-4, int(b * bw_id + 6):int((b + 1) * bw_id - 6)]
            c_gray = cv2.cvtColor(b_crop, cv2.COLOR_BGR2GRAY)
            ys, xs = np.where(c_gray < 175)
            if len(xs) < 45:
                continue  # Empty box -> space, never 0 or 1
            ink_h = int(ys.max() - ys.min() + 1)
            ink_w = int(xs.max() - xs.min() + 1)
            if ink_w >= 2.2 * ink_h and ink_h <= 12:
                continue  # Small horizontal line is '-' (ignore, never 0 or 1)
            def _has_hollow_loop(gray_crop: np.ndarray) -> bool:
                y0_l, y1_l = int(ys.min()), int(ys.max())
                x0_l, x1_l = int(xs.min()), int(xs.max())
                ih_l, iw_l = y1_l - y0_l + 1, x1_l - x0_l + 1
                if ih_l < 18 or iw_l < 12:
                    return False
                ink_sub = (gray_crop[y0_l:y1_l + 1, x0_l:x1_l + 1] < 175)
                gap_rows = 0
                for ry in range(int(0.30 * ih_l), int(0.70 * ih_l)):
                    row_xs = np.where(ink_sub[ry, :])[0]
                    if len(row_xs) >= 2 and int(row_xs[-1] - row_xs[0] + 1) > len(row_xs) + 1:
                        gap_rows += 1
                top_band = ink_sub[:max(2, int(0.20 * ih_l)), :]
                top_cols = np.where(np.any(top_band, axis=0))[0]
                # A closed '0' has a continuous top arch & wide bottom arch (not a stray dot next to '1')
                top_closed = (
                    len(top_cols) > 0
                    and (int(top_cols[-1] - top_cols[0] + 1) >= 0.45 * iw_l)
                    and (int(top_cols[-1] - top_cols[0] + 1) <= len(top_cols) + 2)
                )
                bot_cols = np.where(np.any(ink_sub[int(0.75 * ih_l):, :], axis=0))[0]
                bot_closed = len(bot_cols) > 0 and (int(bot_cols[-1] - bot_cols[0] + 1) >= 0.45 * iw_l)
                return gap_rows >= 2 and top_closed and bot_closed

            d, d_conf = self.classify_digit_box(b_crop)
            has_loop = _has_hollow_loop(c_gray)
            if d_conf < 0.45:
                from app.ocr.digit_bank import predict_digit, predict_onnx_digit
                c_dig, c_prob = predict_digit(b_crop)
                if c_dig and c_prob >= 0.70 and c_prob > d_conf:
                    d, d_conf = c_dig, c_prob
                if d_conf < 0.45 or c_prob < 0.75:
                    o_dig, o_prob = predict_onnx_digit(b_crop)
                    if o_dig and (
                        (d_conf < 0.45 and o_prob >= 0.75 and o_prob > d_conf)
                        or (o_prob >= 0.95 and o_prob > d_conf)
                    ):
                        d, d_conf = o_dig, o_prob
            if (d in ("", "0", "1", "2", "3", "5", "7") or d_conf < 0.80) and not (d != "7" and d_conf >= 0.85) and not has_loop and _is_crossed_seven(c_gray):
                d, d_conf = "7", max(d_conf, 0.75)
                crossed_seven_idxs.add(len(box_digs))
            elif ink_h >= 2.2 * ink_w and ink_h >= 18 and (d_conf < 0.70 or (d == "0" and ink_h >= 2.5 * ink_w and not has_loop)):
                if has_loop and d == "1":
                    d, d_conf = "0", max(d_conf, 0.75)
                elif not has_loop:
                    # Small vertical line is '1' (never 0)
                    d, d_conf = "1", max(d_conf, 0.75)
            elif d == "1" and d_conf < 0.70 and has_loop:
                ink_1h = (c_gray[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1] < 175).astype(np.uint8) * 255
                cnts_1h, hier_1h = cv2.findContours(ink_1h, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                has_real_hole = hier_1h is not None and any(
                    hh[3] != -1 and cv2.contourArea(cnts_1h[ii]) >= 10 for ii, hh in enumerate(hier_1h[0])
                )
                if has_real_hole:
                    d, d_conf = "0", max(d_conf, 0.75)
            elif d_conf < 0.15 and not has_loop and ink_h >= 20 and ink_w >= 14:
                y0_4, y1_4 = int(ys.min()), int(ys.max())
                x0_4, x1_4 = int(xs.min()), int(xs.max())
                ink_4 = (c_gray[y0_4:y1_4 + 1, x0_4:x1_4 + 1] < 175)
                top_4 = np.where(np.any(ink_4[:max(2, int(0.25 * ink_h)), :], axis=0))[0]
                mid_4 = np.where(np.any(ink_4[int(0.40 * ink_h):int(0.80 * ink_h), :], axis=0))[0]
                top_gap_4 = (int(top_4.max() - top_4.min() + 1) - len(top_4)) / ink_w if len(top_4) else 0.0
                mid_w_4 = (int(mid_4.max() - mid_4.min() + 1) / ink_w) if len(mid_4) else 0.0
                if top_gap_4 >= 0.25 and mid_w_4 >= 0.80:
                    d, d_conf = "4", 0.65
            if d in ("4", "5") and d_conf < 0.25 and ink_h >= 20 and ink_w >= 14:
                y0_9, y1_9 = int(ys.min()), int(ys.max())
                x0_9, x1_9 = int(xs.min()), int(xs.max())
                ink_9 = (c_gray[y0_9:y1_9 + 1, x0_9:x1_9 + 1] < 175)
                top_9 = np.where(np.any(ink_9[:max(1, ink_h // 4), :], axis=0))[0]
                mid_9 = np.where(np.any(ink_9[int(0.35 * ink_h):int(0.65 * ink_h), :], axis=0))[0]
                bot_9 = np.where(np.any(ink_9[int(0.80 * ink_h):, :], axis=0))[0]
                if len(top_9) and len(mid_9) and len(bot_9):
                    tw9 = (int(top_9.max() - top_9.min() + 1) / ink_w)
                    mw9 = (int(mid_9.max() - mid_9.min() + 1) / ink_w)
                    bw9 = (int(bot_9.max() - bot_9.min() + 1) / ink_w)
                    tgap9 = (int(top_9.max() - top_9.min() + 1) - len(top_9)) / ink_w
                    tl9 = float(np.mean(ink_9[int(0.26 * ink_h):int(0.45 * ink_h), :max(1, int(0.30 * ink_w))]))
                    if tw9 >= 0.65 and mw9 >= 0.65 and bw9 <= 0.35 and tgap9 <= 0.12 and tl9 >= 0.08:
                        d, d_conf = "9", 0.55
            if d == "2" and d_conf < 0.15 and ink_h >= 20 and ink_w >= 14:
                y0_8, y1_8 = int(ys.min()), int(ys.max())
                x0_8, x1_8 = int(xs.min()), int(xs.max())
                ink_8 = (c_gray[y0_8:y1_8 + 1, x0_8:x1_8 + 1] < 175)
                bot_8 = np.where(np.any(ink_8[int(0.85 * ink_h):, :], axis=0))[0]
                if len(bot_8) and (int(bot_8.max() - bot_8.min() + 1) / ink_w) <= 0.38:
                    d, d_conf = "8", 0.55
            if d in ("", "1", "2", "3", "5") and d_conf < 0.25 and not has_loop and ink_h >= 20 and ink_w >= 14:
                y0_7, y1_7 = int(ys.min()), int(ys.max())
                x0_7, x1_7 = int(xs.min()), int(xs.max())
                ink_7 = (c_gray[y0_7:y1_7 + 1, x0_7:x1_7 + 1] < 175)
                top_7 = np.where(np.any(ink_7[:max(1, ink_h // 4), :], axis=0))[0]
                mid_7 = np.where(np.any(ink_7[int(0.40 * ink_h):int(0.65 * ink_h), :], axis=0))[0]
                bot_7 = np.where(np.any(ink_7[int(0.80 * ink_h):, :], axis=0))[0]
                tl_7 = float(np.mean(ink_7[int(0.26 * ink_h):int(0.50 * ink_h), :max(1, int(0.35 * ink_w))]))
                if len(top_7) and len(mid_7) and len(bot_7) and tl_7 < 0.08:
                    tw7 = int(top_7.max() - top_7.min() + 1) / ink_w
                    mw7 = int(mid_7.max() - mid_7.min() + 1) / ink_w
                    bw7 = int(bot_7.max() - bot_7.min() + 1) / ink_w
                    if tw7 >= 0.70 and mw7 <= 0.40 and bw7 <= 0.35:
                        d, d_conf = "7", 0.65
            if d in ("", "0", "2", "3", "5", "6", "8", "9") and ink_h >= 20 and ink_w >= 14 and not (d != "8" and d_conf >= 0.85):
                y0_h, y1_h = int(ys.min()), int(ys.max())
                x0_h, x1_h = int(xs.min()), int(xs.max())
                ink_h_bin = (c_gray[y0_h:y1_h + 1, x0_h:x1_h + 1] < 175).astype(np.uint8) * 255
                cnts_h, hier_h = cv2.findContours(ink_h_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
                if hier_h is not None:
                    big_holes = sum(
                        1 for ih_i, hh_i in enumerate(hier_h[0])
                        if hh_i[3] != -1 and cv2.contourArea(cnts_h[ih_i]) >= 20
                    )
                    if big_holes >= 2:
                        d, d_conf = "8", max(d_conf, 0.75)
                        two_hole_eight_idxs.add(len(box_digs))
            elif d == "6" and d_conf < 0.45 and has_loop:
                y0_0, y1_0 = int(ys.min()), int(ys.max())
                x0_0, x1_0 = int(xs.min()), int(xs.max())
                ink_0 = (c_gray[y0_0:y1_0 + 1, x0_0:x1_0 + 1] < 175)
                tr_0 = float(np.mean(ink_0[:max(1, int(0.35 * ink_h)), int(0.55 * ink_w):]))
                mr_0 = float(np.mean(ink_0[int(0.25 * ink_h):max(int(0.25 * ink_h) + 1, int(0.50 * ink_h)), int(0.60 * ink_w):]))
                if tr_0 >= 0.25 and mr_0 >= 0.20:
                    d, d_conf = "0", max(d_conf, 0.55)
            elif d == "1" and not has_loop and ink_w >= 0.45 * ink_h:
                # Wide stroke classified as '1' (e.g. open-top '4' with strong right stem); cross-check with padded RapidOCR
                pad_c = cv2.copyMakeBorder(b_crop, 15, 15, 25, 25, cv2.BORDER_CONSTANT, value=[255, 255, 255])
                hh_c, ww_c = pad_c.shape[:2]
                sc_c = cv2.resize(pad_c, (max(1, int(ww_c * 48.0 / hh_c)), 48), interpolation=cv2.INTER_AREA)
                preds_c, _ = self.ocr.text_recognizer([sc_c])
                if preds_c:
                    txt_c = preds_c[0][0].strip()
                    mapped_c = id_char_map.get(txt_c, txt_c if txt_c.isdigit() else "")
                    if mapped_c.isdigit() and len(mapped_c) == 1 and float(preds_c[0][1]) >= 0.50:
                        d, d_conf = mapped_c, max(d_conf, float(preds_c[0][1]))
                    elif len(txt_c) >= 2 and txt_c[-1].isdigit() and float(preds_c[0][1]) >= 0.50:
                        d, d_conf = txt_c[-1], max(d_conf, float(preds_c[0][1]))
            if d == "1" and not has_loop:
                non_loop_one_idxs.add(len(box_digs))
                if ink_h >= 2.1 * ink_w and ink_h >= 18:
                    narrow_one_idxs.add(len(box_digs))
            if d:
                box_digs.append((d, d_conf))

        n_occ = len(box_digs)
        cell_str = "".join(d for d, _ in box_digs)
        cell_min_c = min((c for _, c in box_digs), default=0.0)
        cell_avg_c = (sum(c for _, c in box_digs) / n_occ) if n_occ else 0.0

        if n_occ == 0:
            id_digits = ""
        elif len(id_digits) != n_occ:
            # Never let full-box OCR add phantom digits from empty boxes/borders beyond occupied boxes
            if cell_avg_c >= 0.05 or not id_digits or len(id_digits) > n_occ:
                id_digits = cell_str
        elif (
            cell_min_c >= 0.60
            and (c_idno < 0.75 or cell_avg_c >= c_idno)
        ) or (c_idno < 0.45 and not unicodedata.normalize('NFKC', raw_idno).strip().isdigit()):
            id_digits = cell_str
        elif (crossed_seven_idxs or non_loop_one_idxs or narrow_one_idxs or two_hole_eight_idxs) and c_idno < 0.90:
            id_chars = list(id_digits)
            if c_idno < 0.85:
                for idx_7 in crossed_seven_idxs:
                    if 0 <= idx_7 < len(id_chars):
                        id_chars[idx_7] = "7"
            if c_idno < 0.65:
                for idx_1 in non_loop_one_idxs:
                    if 0 <= idx_1 < len(id_chars) and id_chars[idx_1] == "0":
                        id_chars[idx_1] = "1"
            if c_idno < 0.75:
                for idx_1n in narrow_one_idxs:
                    if 0 <= idx_1n < len(id_chars) and id_chars[idx_1n] in ("0", "7", "4"):
                        id_chars[idx_1n] = "1"
            for idx_8 in two_hole_eight_idxs:
                if 0 <= idx_8 < len(id_chars) and id_chars[idx_8] in ("0", "2", "3", "5", "6", "9"):
                    id_chars[idx_8] = "8"
            id_digits = "".join(id_chars)

        # Fallback for swapped B No./ID No. or B No. written just below the box
        if b_clean.isdigit() and len(b_clean) <= 3 and not id_digits:
            id_digits = b_clean
            b_clean = ""
        if not b_clean or (len(b_clean) == 1 and c_bno < 0.45):
            below_bno_raw = aligned_bgr[231:262, 1270:1375]
            raw_below_b, c_below_b, _ = _ocr_box(below_bno_raw)
            below_b_norm = _normalize_bno(raw_below_b)
            if re.match(r'^(T\d{1,2}|TA1?)$', below_b_norm) and c_below_b >= 0.40:
                b_clean = "TA1" if below_b_norm == "TA" else below_b_norm
                c_bno = max(c_bno, c_below_b)

        # Recover missed vertical '1' in B No. like T15 -> T5 or T14 -> TY/TU
        if re.match(r'^[A-Z]\d$', b_clean) or (b_clean in ("TY", "TU") and c_bno < 0.65):
            cl_b = cv2.cvtColor(
                self.remove_red_color(cv2.resize(bno_raw, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)),
                cv2.COLOR_BGR2GRAY,
            )
            bw_b = (cl_b < 170).astype(np.uint8)
            n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(bw_b)
            comps = sorted(
                [
                    (int(stats_cc[i, cv2.CC_STAT_LEFT]), int(stats_cc[i, cv2.CC_STAT_TOP]),
                     int(stats_cc[i, cv2.CC_STAT_WIDTH]), int(stats_cc[i, cv2.CC_STAT_HEIGHT]))
                    for i in range(1, n_cc)
                    if stats_cc[i, cv2.CC_STAT_AREA] >= 25 and stats_cc[i, cv2.CC_STAT_HEIGHT] >= 15
                ],
                key=lambda c: c[0],
            )
            if re.match(r'^[A-Z]\d$', b_clean) and len(comps) >= 3:
                x_first = comps[0][0]
                x_last = comps[-1][0]
                has_mid_one = any(
                    cx > x_first + 10 and cx < x_last and ch >= 20 and ch >= 1.8 * cw and cw <= 24
                    for cx, cy, cw, ch in comps[1:-1]
                )
                if has_mid_one:
                    b_clean = b_clean[0] + "1" + b_clean[1]
            elif b_clean in ("TY", "TU") and len(comps) >= 2:
                # T + ('14' merged or '1' + '4') misread as TY/TU
                if len(comps) >= 3 or comps[-1][2] >= 28:
                    b_clean = "T14"

        # Batch-level B No. reconciliation using dynamically learned batch codes from sample sheets + roster
        if valid_bnos:
            from difflib import SequenceMatcher
            norm_valid = {str(b).strip().upper() for b in valid_bnos if b}
            dom_u = str(dominant_bno).strip().upper() if dominant_bno else ""
            if len(norm_valid) == 1 and (not b_clean or (b_clean not in norm_valid and c_bno < 0.65)):
                b_clean = next(iter(norm_valid))
            elif b_clean and b_clean not in norm_valid and norm_valid:
                best_b, best_br = "", 0.0
                for vb in norm_valid:
                    r_b = SequenceMatcher(None, b_clean, vb).ratio()
                    if r_b > best_br or (r_b == best_br and dom_u and vb == dom_u):
                        best_br, best_b = r_b, vb
                if (len(b_clean) == 2 and len(best_b) == 2 and best_br >= 0.50) or best_br >= 0.60:
                    b_clean = best_b
                elif dom_u and dom_u in norm_valid and (len(b_clean) <= 2 or c_bno < 0.75 or (b_clean[0] == dom_u[0])):
                    b_clean = dom_u
            elif not b_clean and dom_u and dom_u in norm_valid:
                b_clean = dom_u

        # Reconcile against 20Q roster if available
        roster_name_mismatch = False
        saw_ht_name_mismatch = False
        if roster:
            from difflib import SequenceMatcher
            best_rec = None
            best_sc = 0.0
            exact_ht_mismatch_rec = None
            id_cmp = id_digits.lstrip("0") or "0" if id_digits else ""
            for rec in roster:
                r_bno = str(rec.get("b_no", "")).strip().upper()
                r_idno = str(rec.get("id_no", "")).strip().upper()
                r_id_cmp = r_idno.lstrip("0") or "0" if (r_idno and r_idno.isdigit()) else r_idno
                r_name = str(rec.get("name", "")).strip().upper()
                if not (r_bno or r_idno or r_name):
                    continue
                # If sheet has an ID number, do not let name-only roster rows hijack the student
                if id_digits and not r_bno and not r_idno:
                    continue
                n_sim = SequenceMatcher(None, name_final.upper(), r_name).ratio() if (name_final and r_name) else 0.0
                if r_bno and r_idno:
                    b_match = bool(b_clean and b_clean == r_bno)
                    i_sim = SequenceMatcher(None, id_cmp, r_id_cmp).ratio() if id_cmp else 0.0
                    i_match = bool(id_cmp and id_cmp == r_id_cmp)
                    one_digit_diff = (
                        len(id_cmp) == len(r_id_cmp)
                        and len(id_cmp) >= 2
                        and sum(a != b for a, b in zip(id_cmp, r_id_cmp)) <= 1
                    )
                    if b_match and i_match:
                        if name_final and len(name_final.strip()) >= 4 and name_conf >= 0.35 and n_sim < 0.50:
                            sc = 0.65  # Do not overwrite a readable candidate name with a mismatched roster name
                            saw_ht_name_mismatch = True
                            exact_ht_mismatch_rec = (r_bno, r_idno, r_name, r_id_cmp)
                        else:
                            sc = 0.90 + 0.10 * n_sim
                    elif i_match and n_sim >= 0.45:
                        sc = 0.70 + 0.30 * n_sim
                    elif (i_sim >= 0.65 and (len(id_cmp) > 3 or one_digit_diff)) and n_sim >= 0.75:
                        sc = 0.45 * i_sim + 0.55 * n_sim + (0.10 if b_match else 0.0)
                    elif n_sim >= 0.85 and (b_match or not id_digits or len(id_digits) <= 4):
                        sc = n_sim * 0.90
                    else:
                        sc = 0.0
                elif r_name and name_final:
                    sc = n_sim * 0.90
                else:
                    sc = 0.0
                if sc > best_sc:
                    best_sc = sc
                    best_rec = (r_bno, r_idno, r_name, r_id_cmp)
            # If the sheet's exact B No. + ID No. exists in the roster with a different name,
            # do not let a weak partial match (sc < 0.85) hijack it to a different ID.
            if saw_ht_name_mismatch and best_rec and best_rec != exact_ht_mismatch_rec and best_sc < 0.85:
                best_rec = None
                best_sc = 0.0
            if best_rec and best_sc >= 0.70:
                if best_rec[0]:
                    b_clean = best_rec[0]
                if best_rec[1] and (not id_digits or id_cmp != best_rec[3]):
                    id_digits = best_rec[1]
                if best_rec[2]:
                    name_final = best_rec[2]
            elif saw_ht_name_mismatch and exact_ht_mismatch_rec:
                if exact_ht_mismatch_rec[2]:
                    name_final = exact_ht_mismatch_rec[2]
                roster_name_mismatch = True

        combined_id = f"{b_clean}-{id_digits}" if (b_clean and id_digits) else (id_digits or b_clean)
        confs = [c for c in (c_bno, c_idno, name_conf) if c > 0.05]
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        is_valid = bool(b_clean or id_digits or name_final)

        if return_crops:
            ht_combined_vis = np.hstack([pad_bno, pad_idno])
            crops = {
                "ht_processed": ht_combined_vis,
                "name_processed": pad_nm,
                "ht_raw": np.hstack([bno_raw, idno_raw_full]),
                "name_raw": name_raw,
                "ht_missing_on_sheet": not bool(b_clean or id_digits),
                "roster_name_mismatch": roster_name_mismatch,
                "b_no": b_clean,
                "id_no": id_digits,
                "id_boxes_clean": cl_id,
            }
            return combined_id, name_final, avg_conf, is_valid, crops
        return combined_id, name_final, avg_conf, is_valid

    def _extract_50q_identity(
        self,
        aligned_bgr: np.ndarray,
        roster: Optional[List[Dict[str, str]]] = None,
        return_crops: bool = False
    ):
        """
        Extracts batch-style Hall Ticket (e.g. T11-411, T11-350, T11-490) and
        Candidate Name from the 50Q Grand Test sheet.
        """
        ht_raw = aligned_bgr[225:275, 580:1245]
        name_raw = aligned_bgr[285:336, 580:1455]

        name_final, name_conf, pad_nm = self._extract_candidate_name(name_raw, layout_type="50q")

        z_ht = cv2.resize(ht_raw, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        cl_ht = self.remove_red_color(z_ht)
        gray_ht = cv2.cvtColor(cl_ht, cv2.COLOR_BGR2GRAY)
        # Trim trailing empty boxes so box borders don't create ghost characters
        ht_pitch_z = 105.5
        ht_x0_z = 55.0
        last_active_x = cl_ht.shape[1]
        for b in range(14, -1, -1):
            bx1 = int(round(ht_x0_z + b * ht_pitch_z + 8))
            bx2 = min(cl_ht.shape[1], int(round(ht_x0_z + (b + 1) * ht_pitch_z - 8)))
            if bx2 > bx1 and int(np.sum(gray_ht[10:-10, bx1:bx2] < 180)) >= 120:
                last_active_x = min(cl_ht.shape[1], bx2 + 25)
                break
        cl_ht_trimmed = cl_ht[:, :last_active_x]
        pad_ht = cv2.copyMakeBorder(cl_ht_trimmed, 15, 15, 30, 30, cv2.BORDER_CONSTANT, value=[255, 255, 255])

        raw_ht = ""
        c_ht = 0.0
        if int(np.sum(gray_ht < 170)) >= 80:
            hh, ww = pad_ht.shape[:2]
            scaled_h = cv2.resize(pad_ht, (max(1, int(ww * 48.0 / hh)), 48), interpolation=cv2.INTER_AREA)
            preds_ht, _ = self.ocr.text_recognizer([scaled_h])
            if preds_ht:
                raw_ht = preds_ht[0][0]
                c_ht = float(preds_ht[0][1])

        norm_ht = unicodedata.normalize('NFKC', raw_ht).upper().strip()
        clean_alnum = re.sub(r'[^A-Z0-9]', '', norm_ht)
        # Extract trailing 3-digit ID (e.g. 411, 350, 490)
        m_id = re.search(r'(\d{3,4})$', clean_alnum)
        if not m_id:
            # Map letter ambiguities at the tail (e.g. 35O -> 350, 49O -> 490)
            tail_mapped = "".join(self.CHAR_TO_DIGIT.get(ch, ch) for ch in clean_alnum[-4:])
            m_id = re.search(r'(\d{3})$', tail_mapped)
        tail_id = m_id.group(1)[-3:] if m_id else ""

        # Clean batch prefix (e.g. T+411 -> T11-411, T11-350 -> T11-350)
        m_batch = re.search(r'([A-Z]\d{1,2})', re.sub(r'[^A-Z0-9]', '', norm_ht))
        batch_code = m_batch.group(1) if m_batch else ""
        ht_clean = f"{batch_code}-{tail_id}" if (batch_code and tail_id) else re.sub(r'[^A-Z0-9\-]', '', norm_ht)

        if roster:
            from difflib import SequenceMatcher
            best_rec = None
            best_sc = 0.0
            for rec in roster:
                r_roll = str(rec.get("roll", "")).strip().upper()
                r_name = str(rec.get("name", "")).strip().upper()
                if not (r_roll or r_name):
                    continue
                r_tail_m = re.search(r'(\d{3,4})$', re.sub(r'[^A-Z0-9]', '', r_roll))
                r_tail = r_tail_m.group(1)[-3:] if r_tail_m else ""
                n_sim = SequenceMatcher(None, name_final.upper(), r_name).ratio() if (name_final and r_name) else 0.0
                d_match = bool(tail_id and r_tail and tail_id == r_tail)
                d_sim = SequenceMatcher(None, tail_id, r_tail).ratio() if (tail_id and r_tail) else 0.0
                init_bonus = 0.08 if (name_final and r_name and name_final[0] == r_name[0]) else 0.0
                if d_match and n_sim >= 0.45:
                    sc = 0.70 + 0.30 * n_sim
                elif d_match and not name_final:
                    sc = 0.80
                elif d_sim >= 0.65 and n_sim >= 0.50:
                    sc = 0.45 * d_sim + 0.55 * n_sim + init_bonus
                elif n_sim >= 0.75:
                    sc = n_sim * 0.90
                else:
                    sc = 0.0
                if sc > best_sc:
                    best_sc = sc
                    best_rec = (r_roll, r_name)
            if best_rec and best_sc >= 0.65:
                if best_rec[0]:
                    ht_clean = best_rec[0]
                if best_rec[1]:
                    name_final = best_rec[1]

        conf = max(c_ht, name_conf)
        is_valid = bool(ht_clean or name_final)
        if return_crops:
            crops = {
                "ht_processed": pad_ht,
                "name_processed": pad_nm,
                "ht_raw": ht_raw,
                "name_raw": name_raw,
                "ht_missing_on_sheet": not bool(ht_clean),
            }
            return ht_clean, name_final, conf, is_valid, crops
        return ht_clean, name_final, conf, is_valid

    def _extract_demographics(self, aligned_bgr: np.ndarray, layout_type: str) -> Tuple[str, str, str]:
        """Extracts Gender, Community, and (for 200Q) District from calibrated 150Q/200Q sheets."""
        from difflib import SequenceMatcher

        def _ocr_field(crop_bgr: np.ndarray) -> str:
            z = cv2.resize(crop_bgr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            cl = self.remove_red_color(z)
            gray = cv2.cvtColor(cl, cv2.COLOR_BGR2GRAY)
            if int(np.sum(gray < 170)) < 40:
                return ""
            pad = cv2.copyMakeBorder(cl, 15, 15, 25, 25, cv2.BORDER_CONSTANT, value=[255, 255, 255])
            hh, ww = pad.shape[:2]
            scaled = cv2.resize(pad, (max(1, int(ww * 48.0 / hh)), 48), interpolation=cv2.INTER_AREA)
            preds, _ = self.ocr.text_recognizer([scaled])
            return unicodedata.normalize("NFKC", preds[0][0]).strip().upper() if preds else ""

        def _snap(raw_txt: str, candidates: List[str], keep_hyphen: bool = False, min_ratio: float = 0.65) -> str:
            if not raw_txt:
                return ""
            cleaned = re.sub(r'[^A-Z0-9\- ]' if keep_hyphen else r'[^A-Z ]', '', raw_txt).strip()
            cleaned = re.sub(r'\s+', ' ', cleaned)
            if not cleaned:
                return ""
            if keep_hyphen:
                # Handle BC-A, BC A, BCA -> BC-A
                compact = cleaned.replace(" ", "")
                m_bc = re.match(r'^BC\-?([A-E])$', compact)
                if m_bc:
                    return f"BC-{m_bc.group(1)}"
            best_val, best_r = cleaned, 0.0
            for cand in candidates:
                r = SequenceMatcher(None, cleaned.replace(" ", ""), cand.replace(" ", "")).ratio()
                if r > best_r:
                    best_r, best_val = r, cand
            return best_val if best_r >= min_ratio else cleaned

        if layout_type == "150q":
            g_raw = _ocr_field(aligned_bgr[635:685, 455:715])
            c_raw = _ocr_field(aligned_bgr[690:740, 455:795])
            d_raw = ""
        else:
            g_raw = _ocr_field(aligned_bgr[308:358, 435:680])
            c_raw = _ocr_field(aligned_bgr[358:408, 435:740])
            d_raw = _ocr_field(aligned_bgr[408:462, 435:1155])

        gender = _snap(g_raw, self.GENDER_VALUES, keep_hyphen=False, min_ratio=0.60)
        community = _snap(c_raw, self.COMMUNITY_VALUES, keep_hyphen=True, min_ratio=0.65)
        district = _snap(d_raw, self.AP_TS_DISTRICTS, keep_hyphen=False, min_ratio=0.65) if d_raw else ""
        return gender, community, district

    def recognize_hall_ticket(self, image_bgr: np.ndarray, exam_prefix: Optional[str] = None) -> Tuple[str, float, bool]:
        """Recognizes student Hall Ticket Number from character field."""
        ht, name, conf, is_valid = self.extract_identity(image_bgr, exam_prefix=exam_prefix)
        return ht, conf, is_valid

    def recognize_candidate_name(self, image_bgr: np.ndarray) -> Tuple[str, float]:
        """Recognizes student Candidate Name from the name field strip."""
        ht, name, conf, is_valid = self.extract_identity(image_bgr)
        return name, conf


# Global OCR engine instance
ocr_engine = OCREngine()

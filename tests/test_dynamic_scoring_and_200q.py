"""Automated test suite for dynamic scoring, question ranges, and 200Q physical bubble grid template."""
import pytest
from pathlib import Path
from decimal import Decimal
from app.config.constants import TOTAL_QUESTIONS, TOTAL_QUESTIONS_200
from app.omr.template import get_template, template_160, template_200
from app.evaluation.scoring_engine import ScoringEngine
from app.evaluation.answer_key import AnswerKeyExtractor


def test_templates_dimensions_and_properties():
    """Verify 150Q, 160Q, and 200Q template geometries."""
    t150 = get_template(150)
    assert t150.total_questions == 150
    assert t150.num_columns == 3
    assert t150.questions_per_column == 50
    assert len(t150.column_base_x) == 3

    for q in (1, 50, 51, 100, 101, 150):
        x, y = t150.get_bubble_center(q, 0)
        assert 900 <= x <= 1500
        assert 600 <= y <= 2200

    t160 = get_template(160)
    assert t160.total_questions == 160
    assert t160.num_columns == 4
    assert t160.questions_per_column == 40
    assert len(t160.column_base_x) == 4

    t200 = get_template(200)
    assert t200.total_questions == 200
    assert t200.num_columns == 5
    assert t200.questions_per_column == 40
    assert len(t200.column_base_x) == 5

    # Verify bubble center bounds
    for q in (1, 40, 41, 80, 81, 120, 121, 160):
        x, y = t160.get_bubble_center(q, 0)
        assert 200 <= x <= 1500
        assert 1000 <= y <= 2250

    for q in (1, 40, 80, 120, 160, 200):
        x, y = t200.get_bubble_center(q, 0)
        assert 200 <= x <= 1500
        assert 1000 <= y <= 2280


def test_dynamic_scoring_two_questions_one_mark():
    """Requirement 1A: 2 questions has 1 mark (0.50 marks per question)."""
    engine = ScoringEngine(correct_mark=0.50, wrong_mark=0.00, unattempted_mark=0.00, total_questions=160)
    
    mock_detected = {q: {"detected_option": "A", "confidence": 0.9, "fills": [100, 10, 10, 10]} for q in range(1, 161)}
    mock_key = {q: "A" for q in range(1, 161)}

    _, corr, wr, un, marks, _, _ = engine.evaluate_sheet(mock_detected, mock_key)
    assert corr == 160
    assert wr == 0
    assert un == 0
    assert marks == 80.00  # 160 * 0.50 = 80.00


def test_dynamic_scoring_one_question_one_mark():
    """Requirement 1B: 1 question has 1 mark (1.00 mark per question)."""
    engine = ScoringEngine(correct_mark=1.00, wrong_mark=0.00, unattempted_mark=0.00, total_questions=200)
    
    mock_detected = {q: {"detected_option": "B", "confidence": 0.9, "fills": [10, 100, 10, 10]} for q in range(1, 201)}
    mock_key = {q: "B" for q in range(1, 201)}

    _, corr, wr, un, marks, _, _ = engine.evaluate_sheet(mock_detected, mock_key)
    assert corr == 200
    assert marks == 200.00


def test_dynamic_scoring_negative_marking():
    """Requirement 1C: Negative marking (e.g. -0.33 per wrong answer)."""
    engine = ScoringEngine(correct_mark=1.00, wrong_mark=-0.33, unattempted_mark=0.00, total_questions=100)
    
    # 70 correct, 20 wrong, 10 unattempted
    mock_detected = {}
    mock_key = {q: "A" for q in range(1, 101)}
    for q in range(1, 71):
        mock_detected[q] = {"detected_option": "A"}
    for q in range(71, 91):
        mock_detected[q] = {"detected_option": "B"}
    for q in range(91, 101):
        mock_detected[q] = {"detected_option": "BLANK"}

    _, corr, wr, un, marks, _, _ = engine.evaluate_sheet(mock_detected, mock_key)
    assert corr == 70
    assert wr == 20
    assert un == 10
    # Expected marks: 70 * 1.00 - 20 * 0.33 = 70.00 - 6.60 = 63.40
    assert marks == 63.40


def test_evaluation_scope_from_to_row():
    """Test evaluation restricted from row 1 to row 150 (ignoring rows 151..200)."""
    engine = ScoringEngine(
        correct_mark=1.00, wrong_mark=-0.25, unattempted_mark=0.00,
        total_questions=200, from_question=1, to_question=150
    )
    
    mock_detected = {q: {"detected_option": "A"} for q in range(1, 201)}
    mock_key = {q: "A" for q in range(1, 201)}

    responses, corr, wr, un, marks, _, _ = engine.evaluate_sheet(mock_detected, mock_key)
    assert corr == 150
    assert wr == 0
    assert un == 0
    assert marks == 150.00

    # Questions 151..200 must be marked as EXCLUDED with 0 marks
    for q in range(151, 201):
        assert responses[q].classification == "EXCLUDED"
        assert responses[q].awarded_marks == 0.0


def test_parse_200q_pdf_key_if_present():
    """Test AnswerKeyExtractor on real 200Q PDF key."""
    key_path = Path(r"c:\Projects\PC\Syam\AMP KTS-91\91 KEY.pdf")
    if not key_path.exists():
        pytest.skip("Test file 91 KEY.pdf not found.")

    extractor = AnswerKeyExtractor()
    key_obj = extractor.extract_from_pdf(key_path)
    assert len(key_obj.items) == 200
    assert key_obj.items[1] == "B"
    assert key_obj.items[2] == "A"
    assert key_obj.items[200] == "B"


def test_200q_identity_and_roster_reconciliation():
    """Verify 200Q 17-box HT and 24-box Candidate Name ICR with bottom roster records."""
    import cv2
    from app.ocr.engine import OCREngine
    from app.omr.preprocessor import Preprocessor

    img_path = Path(r"C:\Projects\PC\Syam\FeedBack\TESTING\OMR_343526.jpg")
    if not img_path.exists():
        pytest.skip("Test file OMR_343526.jpg not found.")

    engine = OCREngine()
    im = cv2.imread(str(img_path))
    aligned, _ = Preprocessor.align_and_deskew(im)

    roster = [
        {"roll": "KKD2025KTS00173", "name": ""},
        {"roll": "KK2025KTS01123", "name": "KHYMA BHAVANI"},
        {"roll": "KKD2025KTS00011", "name": "DESA MADHURIMA"},
        {"roll": "RJY2025KTS02115", "name": "G AADHVIKA"},
    ]

    ht, name, conf, valid = engine.extract_identity(
        aligned, exam_prefix="KKD2025KTS", roster=roster, is_200q=True
    )
    assert ht == "KK2025KTS01123"
    assert name == "KHYMA BHAVANI"
    assert valid is True


def test_200q_bilateral_timing_marks_fallback_and_recovery():
    """Verify that single-track timing marks safely fall back to standard grid, preventing vertical column drift."""
    t200 = get_template(200)

    # Mock left tracks (56 marks) and incomplete right tracks (51 marks)
    mock_left = [(100, 400 + i * 28, 20, 10) for i in range(56)]
    mock_right = [(1500, 400 + i * 28, 20, 10) for i in range(51)]

    # Single-sided tracks must NOT trigger track projection; must match standard calibrated grid
    x_single, y_single = t200.get_bubble_center(1, 0, timing_marks_left=mock_left, timing_marks_right=mock_right)
    x_std, y_std = t200.get_bubble_center(1, 0, timing_marks_left=None, timing_marks_right=None)
    assert x_single == x_std
    assert y_single == y_std


def test_final_200q_and_150q_client_layouts():
    """Verify final client 200Q and 150Q layout detection, alignment, OCR, and bubble extraction."""
    import cv2
    from app.omr.preprocessor import Preprocessor
    from app.omr.bubble_detector import BubbleDetector
    from app.ocr.engine import OCREngine

    samples = [
        (
            "200q", 200, "KKD2025KTS00052", 130,
            Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795592257862_7249c030.jpg"),
        ),
        (
            "150q", 150, "KKD2025GTS00025", 133,
            Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795592276700_32c68f6d.jpg"),
        ),
        (
            "150q", 150, "KKD2025GTS00112", 59,
            Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795592276726_f2bae1ab.jpg"),
        ),
    ]

    ocr = OCREngine()
    for expected_layout, q_count, expected_ht, expected_marked, img_path in samples:
        if not img_path.exists():
            pytest.skip(f"Client sample {img_path.name} not found.")
        im = cv2.imread(str(img_path))
        lm, rm, _ = Preprocessor.detect_timing_tracks(im)
        layout = Preprocessor.detect_layout_type(lm, rm)
        assert layout == expected_layout
        aligned, _ = Preprocessor.align_and_deskew(im, layout_type=layout)
        ht, _, _, valid = ocr.extract_identity(aligned, layout_type=layout)
        assert ht == expected_ht
        assert valid is True
        ink = Preprocessor.extract_ink_channel(aligned)
        det = BubbleDetector(get_template(q_count)).analyze_sheet(ink)
        marked = [q for q, d in det.items() if d["detected_option"] not in ("BLANK", "MULTIPLE", "AMBIGUOUS")]
        assert len(marked) == expected_marked


def test_20q_daily_test_layout_and_identity():
    """Verify 20Q Daily Test landscape strip layout, B No / ID No / Name extraction, and 20 bubbles."""
    import cv2
    from app.omr.preprocessor import Preprocessor
    from app.omr.bubble_detector import BubbleDetector
    from app.ocr.engine import OCREngine

    t20 = get_template(20)
    assert t20.total_questions == 20
    assert t20.num_columns == 4
    assert t20.questions_per_column == 5

    roster = [
        {"b_no": "T9", "id_no": "011", "roll": "T9-011", "name": "LAKSHMAN"},
        {"b_no": "T15", "id_no": "215", "roll": "T15-215", "name": "K HYMA"},
    ]
    samples = [
        ("T9", "011", "LAKSHMAN", 20, Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795603356406_4213b596.jpg")),
        ("T15", "215", "K HYMA", 13, Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795603356413_929b3ad0.jpg")),
    ]
    ocr = OCREngine()
    for exp_b, exp_id, exp_name, exp_marked, img_path in samples:
        if not img_path.exists():
            pytest.skip(f"20Q sample {img_path.name} not found.")
        im = cv2.imread(str(img_path))
        lm, rm, _ = Preprocessor.detect_timing_tracks(im)
        layout = Preprocessor.detect_layout_type(lm, rm, image_shape=im.shape)
        assert layout == "20q"
        aligned, _ = Preprocessor.align_and_deskew(im, layout_type="20q")
        _, name, _, valid, crops = ocr.extract_identity(aligned, roster=roster, return_crops=True, layout_type="20q")
        assert valid is True
        assert crops["b_no"] == exp_b
        assert crops["id_no"] == exp_id
        assert name == exp_name
        ink = Preprocessor.extract_ink_channel(aligned)
        det = BubbleDetector(t20).analyze_sheet(ink)
        marked = [q for q, d in det.items() if d["detected_option"] not in ("BLANK", "MULTIPLE", "AMBIGUOUS")]
        assert len(marked) == exp_marked


def test_50q_grand_test_layout_and_identity():
    """Verify 50Q Grand Test layout, batch-style HT (T11-411/350/490), Name, and 50-question bubbles."""
    import cv2
    from app.omr.preprocessor import Preprocessor
    from app.omr.bubble_detector import BubbleDetector
    from app.ocr.engine import OCREngine

    t50 = get_template(50)
    assert t50.total_questions == 50
    assert t50.num_columns == 4
    assert t50.questions_per_column == 13

    roster = [
        {"roll": "T11-411", "name": "PRIYA"},
        {"roll": "T11-490", "name": "SUPRIYA"},
        {"roll": "T11-350", "name": "K VENKATARAMANA"},
    ]
    samples = [
        ("T11-411", "PRIYA", 31, Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795605160015_96dd4e20.jpg")),
        ("T11-350", "K VENKATARAMANA", 26, Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795605160016_30fb87c8.jpg")),
        ("T11-490", "SUPRIYA", 28, Path(r"C:/Users/sveer/.gemini/antigravity/brain/0b2232b8-8dbd-40c6-a212-13069aed99e0/.user_uploaded/media_1795605160017_7cc97a3e.jpg")),
    ]
    ocr = OCREngine()
    for exp_ht, exp_name, exp_marked, img_path in samples:
        if not img_path.exists():
            pytest.skip(f"50Q sample {img_path.name} not found.")
        im = cv2.imread(str(img_path))
        lm, rm, _ = Preprocessor.detect_timing_tracks(im)
        layout = Preprocessor.detect_layout_type(lm, rm, image_shape=im.shape)
        assert layout == "50q"
        aligned, _ = Preprocessor.align_and_deskew(im, layout_type="50q")
        ht, name, _, valid = ocr.extract_identity(aligned, roster=roster, layout_type="50q")
        assert valid is True
        assert ht == exp_ht
        assert name == exp_name
        ink = Preprocessor.extract_ink_channel(aligned)
        det = BubbleDetector(t50).analyze_sheet(ink)
        marked = [q for q, d in det.items() if d["detected_option"] not in ("BLANK", "MULTIPLE", "AMBIGUOUS")]
        assert len(marked) == exp_marked




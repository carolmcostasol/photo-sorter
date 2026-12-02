import cv2
import numpy as np

from core import clean_name, count_faces, sort_photo


def blank_jpeg():
        blank = np.full((200, 200, 3), 255, dtype=np.uint8)
        ok, buffer = cv2.imencode(".jpg", blank)
        return buffer.tobytes()


def test_clean_name_removes_digits_and_symbols():
        assert clean_name("  Ana2  Lopez! ") == "Ana Lopez"


def test_clean_name_keeps_hyphen_and_apostrophe():
        assert clean_name("Anne-Marie O'Brien") == "Anne-Marie O'Brien"


def test_clean_name_with_only_digits_is_empty():
        assert clean_name("123") == ""


def test_count_faces_unreadable_returns_none():
        assert count_faces(b"not an image") is None


def test_count_faces_blank_image_is_zero():
        assert count_faces(blank_jpeg()) == 0


def test_sort_photo_unreadable(tmp_path):
        folders = sort_photo("broken.jpg", b"junk", {}, tmp_path)
        assert folders == ["unreadable"]
        assert (tmp_path / "unreadable" / "broken.jpg").exists()


def test_sort_photo_no_faces(tmp_path):
        folders = sort_photo("blank.jpg", blank_jpeg(), {}, tmp_path)
        assert folders == ["no_faces"]

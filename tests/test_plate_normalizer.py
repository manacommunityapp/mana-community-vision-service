import pytest
from app.core.plate_normalizer import IndianPlateNormalizer

def test_standard_indian_plate_valid():
    is_valid, normalized, format_type, state = IndianPlateNormalizer.validate_and_classify("KA 01 AB 1234")
    assert is_valid is True
    assert normalized == "KA01AB1234"
    assert format_type == "STANDARD"
    assert state == "KA"

def test_bh_series_plate_valid():
    is_valid, normalized, format_type, state = IndianPlateNormalizer.validate_and_classify("22 BH 1234 AA")
    assert is_valid is True
    assert normalized == "22BH1234AA"
    assert format_type == "BH_SERIES"
    assert state == "BH"

def test_character_disambiguation_correction():
    # 'O' in digits -> 0, 'I' in digits -> 1, 'Z' in digits -> 2
    raw = "KAOIABIZ34"
    is_valid, normalized, format_type, state = IndianPlateNormalizer.validate_and_classify(raw)
    assert is_valid is True
    assert normalized == "KA01AB1234"
    assert format_type == "STANDARD"
    assert state == "KA"

def test_delhi_format():
    is_valid, normalized, format_type, state = IndianPlateNormalizer.validate_and_classify("DL3CAA1234")
    assert is_valid is True
    assert normalized == "DL3CAA1234"
    assert format_type == "STANDARD"
    assert state == "DL"

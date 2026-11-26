import re
from typing import Tuple, Optional

# Valid 2-letter State & UT Codes in India
INDIAN_STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP", "HR",
    "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "PB",
    "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB"
}

# Character disambiguation maps
LETTER_TO_DIGIT = {"O": "0", "I": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "Q": "0"}
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"}

class IndianPlateNormalizer:
    @staticmethod
    def clean_text(raw: str) -> str:
        if not raw:
            return ""
        # Remove spaces, hyphens, dots, special chars
        return re.sub(r"[^A-Za-z0-9]", "", raw).upper()

    @classmethod
    def disambiguate_characters(cls, text: str) -> str:
        text = cls.clean_text(text)
        if len(text) < 8:
            return text

        chars = list(text)

        # Check if BH Series: starts with 2 digits followed by "BH"
        # Format: YY BH #### XX (e.g. 22BH1234AA)
        if len(text) == 10 and (text[2:4] == "BH" or text[2:4] == "8H"):
            chars[2] = "B"
            chars[3] = "H"
            # Positions 0,1: digits
            chars[0] = LETTER_TO_DIGIT.get(chars[0], chars[0])
            chars[1] = LETTER_TO_DIGIT.get(chars[1], chars[1])
            # Positions 4,5,6,7: digits
            for i in range(4, 8):
                chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])
            # Positions 8,9: letters
            chars[8] = DIGIT_TO_LETTER.get(chars[8], chars[8])
            chars[9] = DIGIT_TO_LETTER.get(chars[9], chars[9])
            return "".join(chars)

        # Standard Indian Format: SS DD LL DDDD or SS D L DDDD
        # Position 0, 1: State code (must be letters)
        chars[0] = DIGIT_TO_LETTER.get(chars[0], chars[0])
        chars[1] = DIGIT_TO_LETTER.get(chars[1], chars[1])

        # If length 10: Format is SS DD LL DDDD (e.g. KA 01 AB 1234)
        if len(chars) == 10:
            # Positions 2,3: RTO code (digits)
            chars[2] = LETTER_TO_DIGIT.get(chars[2], chars[2])
            chars[3] = LETTER_TO_DIGIT.get(chars[3], chars[3])
            # Positions 4,5: Series code (letters)
            chars[4] = DIGIT_TO_LETTER.get(chars[4], chars[4])
            chars[5] = DIGIT_TO_LETTER.get(chars[5], chars[5])
            # Positions 6,7,8,9: Vehicle number (digits)
            for i in range(6, 10):
                chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])
        elif len(chars) == 9:
            # Check pattern: SS D LL DDDD vs SS DD L DDDD
            # Last 4 are digits
            for i in range(5, 9):
                chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])
            # First 2 are state letters
            chars[2] = LETTER_TO_DIGIT.get(chars[2], chars[2])
            chars[4] = DIGIT_TO_LETTER.get(chars[4], chars[4])
        else:
            # Fallback: Last 4 characters are always 4 digits
            if len(chars) >= 4:
                for i in range(len(chars) - 4, len(chars)):
                    chars[i] = LETTER_TO_DIGIT.get(chars[i], chars[i])

        return "".join(chars)

    @classmethod
    def validate_and_classify(cls, raw: str) -> Tuple[bool, str, str, Optional[str]]:
        """
        Returns (is_valid, normalized_plate, plate_format, state_code)
        """
        cleaned = cls.disambiguate_characters(raw)

        # 1. BH Series: ^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$
        if re.match(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$", cleaned):
            return True, cleaned, "BH_SERIES", "BH"

        # 2. Standard Indian: ^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$
        match = re.match(r"^([A-Z]{2})([0-9]{1,2})([A-Z]{0,3})([0-9]{4})$", cleaned)
        if match:
            state = match.group(1)
            if state in INDIAN_STATE_CODES:
                return True, cleaned, "STANDARD", state
            return True, cleaned, "STANDARD", state

        # 3. Partial / Non-standard fallback
        return False, cleaned, "UNKNOWN", cleaned[:2] if len(cleaned) >= 2 else None

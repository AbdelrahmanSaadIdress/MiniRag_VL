def detect_language(text: str, default: str = "en") -> str:
    """Script-based detection, no dependency. Arabic vs everything else."""
    letters = [c for c in (text or "") if c.isalpha()]
    if not letters:
        return default
    arabic = sum(1 for c in letters if "\u0600" <= c <= "\u06FF")
    return "ar" if arabic / len(letters) > 0.3 else "en"
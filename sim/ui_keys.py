"""Keyboard codes shared by the simulator windows.

cv2.waitKeyEx() returns different codes for arrow keys on Windows and Linux,
and Hebrew keyboard layout sends Hebrew letters instead of English ones,
so every action lists all the codes that mean it.
"""

ARROWS = {
    "up": (2490368, 65362), "down": (2621440, 65364),
    "left": (2424832, 65361), "right": (2555904, 65363),
}
ENTER = (13, 10)
ESC = 27
BACKSPACE = (8, 65288)


def is_key(code: int, *chars: str) -> bool:
    """True if `code` is one of the given characters (English or the same key in Hebrew layout)."""
    hebrew = {"a": "ש", "b": "נ", "c": "ב", "d": "ג", "e": "ק", "h": "י", "n": "מ", "o": "ם",
              "q": "/", "r": "ר", "s": "ד", "w": "'", "z": "ז"}
    for ch in chars:
        options = {ch, ch.upper(), hebrew.get(ch.lower(), ch)}
        if code in {ord(c) for c in options}:
            return True
    return False


def is_arrow(code: int, name: str) -> bool:
    """Is this key code the arrow `name` (up / down / left / right)? The codes differ between systems."""
    return code in ARROWS[name]

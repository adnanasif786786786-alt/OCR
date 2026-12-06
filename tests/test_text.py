import ctypes
import ctypes.util
import random
import unicodedata

import pytest

from naqsh.text.bidi import logical_to_sweep, rtl_levels, sweep_to_logical
from naqsh.text.charset import Charset
from naqsh.text.normalize import normalize_target, strip_diacritics

ACCEPT = ["جلد ۲ (ص ۱۲۳)، باب 4", "عَلِمَ / عُلِمَ"]
REAL = ACCEPT + ["سن 2022ء میں", "۱۵ رجب ۱۴۴۲ھ", "نمبر 1 یہ عمل", "(۱۷) مزدلفہ پہنچ کر", "انچاس ۴۹ لے لیں",
                 "☆ قاری صاحب، C-178 تیسری منزل (دہلی-95)", "Email:Abdullahdbg1994@gmai;.com",
                 "لَبَّيك اللَّهُمَّ لَبَّيك", "دس ۱۰ گیارہ ۱۱ بارہ ۱۲ تک", "صفحہ ٣٤ اور ٥", "(قل ھو اللہ احد) پڑھیں۔"]


def test_charset_keeps_lookalikes_apart():
    cs = Charset()
    pairs = [("ی", "ي"), ("ک", "ك"), ("ہ", "ھ"), ("ہ", "ه"), ("ے", "ی"), ("۴", "٤"), ("۶", "٦")]
    for a, b in pairs:
        assert cs.encode(a) != cs.encode(b), (a, b)
    assert len(cs.hash) == 16
    with pytest.raises(KeyError):
        cs.encode("一")
    assert cs.unsupported("abc一") == ["一"]
    assert cs.decode(cs.encode("حج گائیڈ")) == "حج گائیڈ"


def test_normalisation_policy():
    assert normalize_target("ﻻ") == "لا"                       # presentation form → base
    assert normalize_target("ﷺ") == "ﷺ"                        # honorific ligature kept
    assert normalize_target("ک‌ی  ") == "کی"               # ZWNJ removed, whitespace trimmed
    assert normalize_target("ي") == "ي" and normalize_target("ی") == "ی"  # no NFKC folding
    assert normalize_target("مّ" + "ُ")[1:] == "ُّ"  # canonical mark order
    assert strip_diacritics("عَلِمَ") == "علم"


@pytest.mark.parametrize("s", REAL)
def test_sweep_roundtrip_exact(s):
    assert sweep_to_logical(logical_to_sweep(s)) == s


def test_sweep_reverses_only_ltr_runs():
    assert logical_to_sweep("جلد ۲ (ص ۱۲۳)، باب 4") == "جلد ۲ (ص ۳۲۱)، باب 4"
    assert logical_to_sweep("سن 2022ء") == "سن 2202ء"
    assert logical_to_sweep("عَلِمَ / عُلِمَ") == "عَلِمَ / عُلِمَ"


def test_sweep_visual_invariance_random():
    """Adversarial random strings: the reconstructed logical text must display
    exactly like the recognised sweep in >= 99.9 % of cases (visual order is
    not always invertible; real text round-trips exactly, see above)."""
    rng = random.Random(0)
    alphabet = list("ابجدہیک ") + list("0123456789") + list("۰۱۲۳") + list("abc") + list("()-.,/،")
    bad = 0
    for _ in range(5000):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 14)))
        sw = logical_to_sweep(s)
        bad += logical_to_sweep(sweep_to_logical(sw)) != sw
    assert bad <= 5


def _fribidi_levels(text):
    name = ctypes.util.find_library("fribidi")
    if not name:
        return None
    lib = ctypes.CDLL(name)
    n = len(text)
    arr = (ctypes.c_uint32 * n)(*[ord(c) for c in text])
    lv = (ctypes.c_int8 * n)()
    pdir = ctypes.c_uint32(0x00000111)  # FRIBIDI_PAR_RTL
    lib.fribidi_log2vis.restype = ctypes.c_int8
    lib.fribidi_log2vis(arr, n, ctypes.byref(pdir), None, None, None, lv)
    return list(lv)


@pytest.mark.parametrize("s", REAL)
def test_levels_match_fribidi(s):
    ref = _fribidi_levels(s)
    if ref is None:
        pytest.skip("FriBiDi not available")
    ours = rtl_levels(s)
    # compare after stripping trailing whitespace effects (L1 identical)
    assert ours == ref, (s, ours, ref)

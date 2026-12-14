"""Zero-dictionary multilingual lyrics tokenizer & dual-branch text encoder.

Supports Chinese (Mandarin & Cantonese), English, Japanese (Kanji + Kana),
Korean (with deterministic Unicode Jamo decomposition), and European languages
with zero external G2P dictionary dependencies at inference time.
"""
from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoTokenizer

from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRTextConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
    Qwen3ASRThinkerTextDecoderLayer,
    Qwen3ASRThinkerTextRMSNorm,
    Qwen3ASRThinkerTextRotaryEmbedding,
)

META_LINE_RE = re.compile(
    r"(作?词\s*[:：/]|作?曲\s*[:：/]|词曲\s*[:：/]|词/曲\s*[:：/]|曲/词\s*[:：/]|"
    r"编曲\s*[:：/]|制作人?\s*[:：/]|和声编写?\s*[:：/]|合声\s*[:：/]|伴唱\s*[:：/]|配唱\s*[:：/]|"
    r"录音\s*[:：/]|混音\s*[:：/]|母带(?:处理)?\s*[:：/]|监制\s*[:：/]|出品\s*[:：/]|发行\s*[:：/]|"
    r"企划\s*[:：/]|统筹\s*[:：/]|版权\s*[:：/]|鸣谢\s*[:：/]|演唱\s*[:：/]|原唱\s*[:：/]|歌手\s*[:：/]|"
    r"(?:吉他|木吉他|电吉他|贝斯|贝司|鼓|爵士鼓|打击乐|钢琴|键盘|合成器|弦乐|小提琴|大提琴|二胡|笛子|箫|古筝|琵琶|萨克斯|唢呐)\s*[:：/]|"
    r"^\s*[\[\(【（]\s*(verse|chorus|bridge|intro|outro|pre-?chorus|hook|interlude|solo|间奏|前奏|尾奏|副歌|主歌|桥段|男|女|合).*[\]\)】）]\s*$|"
    r"^\s*[\u4e00-\u9fa5A-Za-z0-9_/&\s]{1,12}\s*[:：]\s*$|"
    r"^\s*(lyrics|music|arranged|produced|composed|written|mixed|mastered)\s+by\b|"
    r"^\s*(作詞|作曲|編曲|歌)\s*[:：]|^\s*(작사|작곡|편곡)\s*[:：]|"
    r"^\s*(OP|SP)\s*[:：])",
    re.IGNORECASE,
)

UNIT_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]"  # Single CJK ideograph
    r"|[\u3040-\u309f\u30a0-\u30ff][\u3099\u309a\u30fc\u3083\u3085\u3087\u30e3\u30e5\u30e7\u3041\u3043\u3045\u3047\u3049\u30a1\u30a3\u30a5\u30a7\u30a9\u3063\u30c3]*"  # Kana (+ yoon/small-vowel/long/sokuon)
    r"|[\uac00-\ud7af]"  # Single Hangul syllable block
    r"|[A-Za-z\u00c0-\u024f\u0400-\u04ff]+(?:['’-][A-Za-z\u00c0-\u024f\u0400-\u04ff]+)*"  # Latin/Cyrillic word
    r"|[0-9]+(?:\.[0-9]+)?%?",
    re.UNICODE,
)

_FW_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ％．",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz%.",
)
JA_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
JA_DIGITS = {
    "0": ["ゼ", "ロ"], "1": ["い", "ち"], "2": ["に"], "3": ["さ", "ん"], "4": ["よ", "ん"],
    "5": ["ご"], "6": ["ろ", "く"], "7": ["な", "な"], "8": ["は", "ち"], "9": ["きゅ", "う"],
}


def _int_to_ja_morae(n: int) -> List[str]:
    if n < 10:
        return list(JA_DIGITS[str(n)])
    if n < 20:
        return ["じゅ", "う"] + (list(JA_DIGITS[str(n % 10)]) if n % 10 else [])
    if n < 100:
        t, u = divmod(n, 10)
        return list(JA_DIGITS[str(t)]) + ["じゅ", "う"] + (list(JA_DIGITS[str(u)]) if u else [])
    if n < 1000:
        h, rem = divmod(n, 100)
        if h == 1:
            base = ["ひゃ", "く"]
        elif h == 3:
            base = ["さ", "ん", "びゃ", "く"]
        elif h == 6:
            base = ["ろっ", "ぴゃ", "く"]
        elif h == 8:
            base = ["はっ", "ぴゃ", "く"]
        else:
            base = list(JA_DIGITS[str(h)]) + ["ひゃ", "く"]
        return base + (_int_to_ja_morae(rem) if rem else [])
    if n < 10000:
        th, rem = divmod(n, 1000)
        base = ["せ", "ん"] if th == 1 else (list(JA_DIGITS[str(th)]) + ["せ", "ん"])
        return base + (_int_to_ja_morae(rem) if rem else [])
    return [m for c in str(n) for m in JA_DIGITS[c]]

KNOWN_ACRONYMS = {
    "AI", "UI", "UX", "IO", "IP", "ID", "OS", "OK", "API", "GPU", "CPU", "NPU", "TPU",
    "ICU", "CEO", "CTO", "CFO", "UFO", "USA", "NBA", "VIP", "URL", "APP", "IOS", "EQ",
    "EDM", "OST", "BGM", "KTV", "MTV", "RTX", "GTX", "LLM", "NLP", "TTS", "ASR", "PDF",
    "USB", "RGB", "LED", "LCD", "RAM", "SSD", "HDD", "SQL", "FPS", "BPM", "SNR", "MP3",
}
ZH_DIGITS = {"0": "零", "1": "一", "2": "二", "3": "三", "4": "四", "5": "五", "6": "六", "7": "七", "8": "八", "9": "九"}
EN_DIGITS = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
EN_TEENS = {
    10: ["ten"], 11: ["e", "le", "ven"], 12: ["twelve"], 13: ["thir", "teen"], 14: ["four", "teen"],
    15: ["fif", "teen"], 16: ["six", "teen"], 17: ["se", "ven", "teen"], 18: ["eigh", "teen"], 19: ["nine", "teen"],
}
EN_TENS = {
    2: ["twen", "ty"], 3: ["thir", "ty"], 4: ["for", "ty"], 5: ["fif", "ty"],
    6: ["six", "ty"], 7: ["se", "ven", "ty"], 8: ["eigh", "ty"], 9: ["nine", "ty"],
}
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def _int_to_zh_cardinal(n: int) -> List[str]:
    """Convert small integer (0..9999) into spoken Chinese single-char syllables."""
    if n == 0:
        return ["零"]
    if n < 10:
        return [ZH_DIGITS[str(n)]]
    if n < 20:
        return ["十"] + ([ZH_DIGITS[str(n % 10)]] if n % 10 else [])
    if n < 100:
        res = [ZH_DIGITS[str(n // 10)], "十"]
        if n % 10:
            res.append(ZH_DIGITS[str(n % 10)])
        return res
    if n < 1000:
        h, rem = divmod(n, 100)
        res = [ZH_DIGITS[str(h)], "百"]
        if rem == 0:
            return res
        if rem < 10:
            res.extend(["零", ZH_DIGITS[str(rem)]])
        elif rem < 20:
            res.extend(["一", "十"] + ([ZH_DIGITS[str(rem % 10)]] if rem % 10 else []))
        else:
            res.extend(_int_to_zh_cardinal(rem))
        return res
    if n < 10000:
        th, rem = divmod(n, 1000)
        res = [ZH_DIGITS[str(th)], "千"]
        if rem == 0:
            return res
        if rem < 100:
            res.append("零")
            res.extend(_int_to_zh_cardinal(rem))
        else:
            res.extend(_int_to_zh_cardinal(rem))
        return res
    return [ZH_DIGITS[c] for c in str(n)]


def _int_to_en_syllables(n: int) -> List[str]:
    if n < 10:
        return [EN_DIGITS[str(n)]]
    if n < 20:
        return list(EN_TEENS[n])
    if n < 100:
        t, u = divmod(n, 10)
        return list(EN_TENS[t]) + ([EN_DIGITS[str(u)]] if u else [])
    if n < 1000:
        h, rem = divmod(n, 100)
        return [EN_DIGITS[str(h)], "hun", "dred"] + (_int_to_en_syllables(rem) if rem else [])
    return [s for d in str(n) for s, _, _ in syllabify_word(EN_DIGITS[d])]


EN_LETTER_SPOKEN = {
    "A": ["ay"], "B": ["bee"], "C": ["see"], "D": ["dee"], "E": ["ee"], "F": ["ef"],
    "G": ["gee"], "H": ["aitch"], "I": ["eye"], "J": ["jay"], "K": ["kay"], "L": ["el"],
    "M": ["em"], "N": ["en"], "O": ["oh"], "P": ["pee"], "Q": ["cue"], "R": ["are"],
    "S": ["ess"], "T": ["tea"], "U": ["you"], "V": ["vee"], "W": ["dou", "ble", "you"],
    "X": ["ex"], "Y": ["why"], "Z": ["zee"],
}


def expand_spoken_token(tok: str, line_text: str, tok_start: int, tok_end: int) -> Optional[List[str]]:
    """Zero-latency deterministic TN for acronyms ('RTX' -> are,tea,ex) and numbers ('4080' -> 四,零,八,零).
    Returns None if token should follow normal syllabification.
    """
    # 1. Spelled-out uppercase acronyms (strictly excluding regular uppercase lyric words like 'CHANEL', 'LOVE')
    if re.fullmatch(r"[A-Z]{2,5}", tok):
        has_vowel = any(c in "AEIOUY" for c in tok)
        if (not has_vowel) or (tok in KNOWN_ACRONYMS):
            out: List[str] = []
            for ch in tok:
                out.extend(EN_LETTER_SPOKEN.get(ch, [ch]))
            return out
        return None

    # 1b. Metric unit abbreviations right after numbers in Japanese context (e.g. '100m' -> メートル)
    if tok.lower() in ("m", "km", "cm", "kg") and JA_KANA_RE.search(line_text):
        prev_ch = line_text[max(0, tok_start - 2) : tok_start].strip()
        if prev_ch and prev_ch[-1].isdigit():
            unit_ja = {
                "m": ["メー", "ト", "ル"],
                "km": ["キ", "ロ", "メー", "ト", "ル"],
                "cm": ["セ", "ン", "チ"],
                "kg": ["キ", "ロ"],
            }
            return unit_ja[tok.lower()]

    # 2. Numbers / decimals / percentages
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?%?", tok):
        is_ja_ctx = bool(JA_KANA_RE.search(line_text))
        is_cjk_ctx = bool(CJK_CHAR_RE.search(line_text))
        is_pct = tok.endswith("%")
        core = tok[:-1] if is_pct else tok
        prev_ctx = line_text[max(0, tok_start - 10) : tok_start].strip()
        next_ctx = line_text[tok_end : min(len(line_text), tok_end + 4)].strip()

        if is_ja_ctx:
            suffix = ["パー", "セ", "ン", "ト"] if is_pct else []
            if "." in core:
                ip, fp = core.split(".", 1)
                lhs = _int_to_ja_morae(int(ip)) if len(ip) <= 4 else [m for c in ip for m in JA_DIGITS[c]]
                rhs = [m for c in fp for m in JA_DIGITS[c]]
                return lhs + ["て", "ん"] + rhs + suffix
            return _int_to_ja_morae(int(core)) + suffix
        elif is_cjk_ctx:
            prefix = ["百", "分", "之"] if is_pct else []
            if "." in core:
                ip, fp = core.split(".", 1)
                lhs = _int_to_zh_cardinal(int(ip)) if len(ip) <= 4 else [ZH_DIGITS[c] for c in ip]
                rhs = [ZH_DIGITS[c] for c in fp]
                return prefix + lhs + ["点"] + rhs
            # Model/code/year/long digits -> digit-by-digit readout (e.g. 'RTX 4080' -> 四零八零, '2026年' -> 二零二六)
            after_alpha = bool(re.search(r"[A-Za-z][-\s]*$", prev_ctx))
            is_year = (len(core) == 4 and core[:2] in ("19", "20") and (next_ctx.startswith("年") or not next_ctx))
            has_unit = bool(re.match(r"^(元|块|万|亿|个|次|秒|分|天|人|首|倍|米|克|斤|岁|度|毫|千|百)", next_ctx))
            if (not is_pct) and (not has_unit) and (after_alpha or is_year or core.startswith("0") or len(core) >= 5 or len(core) == 4):
                return [ZH_DIGITS[c] for c in core]
            return prefix + _int_to_zh_cardinal(int(core))
        else:
            suffix = ["per", "cent"] if is_pct else []
            if "." in core:
                ip, fp = core.split(".", 1)
                lhs = _int_to_en_syllables(int(ip)) if len(ip) <= 3 else [EN_DIGITS[c] for c in ip]
                rhs = [EN_DIGITS[c] for c in fp]
                return lhs + ["point"] + rhs + suffix
            if len(core) == 4 and not is_pct:
                a, b = int(core[:2]), int(core[2:])
                if b == 0:
                    return _int_to_en_syllables(a) + ["hun", "dred"]
                return _int_to_en_syllables(a) + (["oh", EN_DIGITS[str(b)]] if b < 10 else _int_to_en_syllables(b))
            if len(core) <= 3:
                return _int_to_en_syllables(int(core)) + suffix
            return [EN_DIGITS[c] for c in core] + suffix

    return None

LATIN_VOWELS = set("aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿœāēīōū")
CYRILLIC_VOWELS = set("аеёиоуыэюя")
ALL_VOWELS = LATIN_VOWELS | CYRILLIC_VOWELS
ALPHA_WORD_RE = re.compile(r"^[A-Za-z\u00c0-\u024f\u0400-\u04ff]+(?:['’-][A-Za-z\u00c0-\u024f\u0400-\u04ff]+)*$")
VALID_ONSET_2 = {
    "ch", "sh", "th", "ph", "wh", "qu", "gh",
    "tr", "dr", "cr", "pr", "br", "gr", "fr", "kr", "vr",
    "pl", "bl", "cl", "fl", "gl", "sl", "kl",
    "st", "sp", "sk", "sc", "sm", "sn", "sw", "tw", "wr", "kn", "gn",
    # Common Cyrillic onset clusters
    "пр", "бр", "тр", "др", "кр", "гр", "фр", "вл", "бл", "пл", "сл", "ст", "сп", "ск", "св", "зв", "чт", "шт",
}
VALID_ONSET_3 = {"str", "spr", "scr", "spl", "sch", "thr", "shr", "ств", "стр", "спр", "скр"}

# Phoneme vowel detector (handles ARPAbet, IPA, GTSinger _lang tags, and DiffSinger lang/ tags)
PH_VOWEL_CHARS = set("aeiouyəɛɔɪʊæɑʌɜøœɐʉɨɒɶɯɤ")


def is_vowel_phoneme(ph: str) -> bool:
    """Universal language-agnostic check whether a phoneme token is a vowel nucleus."""
    s = ph.strip().lower()
    if not s or s in ("<sp>", "<ap>", "sp", "ap", "sil", "pau", "br", "cl"):
        return False
    # Strip language prefix/suffix: e.g. 'en/eh1' -> 'eh1', 'EH1_en' -> 'eh1', 'ZH_a' -> 'a'
    if "/" in s:
        s = s.split("/", 1)[1]
    if "_" in s:
        parts = s.split("_")
        # Keep the phoneme core (non-2-letter-lang part)
        if len(parts[-1]) == 2 and parts[-1].isalpha() and len(parts) >= 2:
            s = "_".join(parts[:-1])
        elif len(parts[0]) == 2 and parts[0].isalpha() and len(parts) >= 2:
            s = "_".join(parts[1:])
    # Remove stress digits & length markers
    core = re.sub(r"[0-9ːˈˌ:~]+", "", s)
    if not core:
        return False
    # Single 'y' in ARPAbet ('Y') is palatal approximant /j/ (consonant), whereas 'iy', 'ey', 'ay', 'oy' are vowels!
    if core in ("y", "j", "w", "h", "hh", "r", "l", "m", "n", "ng", "zh", "ch", "sh", "th", "dh"):
        return False
    return any(c in PH_VOWEL_CHARS for c in core)


# Universal 64-class acoustic phoneme/IPA inventory for training-only auxiliary supervision
# (pruned cleanly at inference -> 0 extra inference params, sharpens cross-lingual consonant/vowel acuity!)
IPA_VOCAB_SIZE = 64
_IPA_GROUPS = {
    # 0 = silence / breath / non-vocal
    "sil": 0, "sp": 0, "ap": 0, "pau": 0, "br": 0, "cl": 0, "<sp>": 0, "<ap>": 0, "<pau>": 0, "<sil>": 0,
    # Stops (1..12)
    "p": 1, "b": 2, "t": 3, "d": 4, "k": 5, "g": 6, "q": 7, "ʔ": 8,
    "ph": 1, "th": 3, "kh": 5, "pʼ": 1, "tʼ": 3, "kʼ": 5,
    # Affricates (13..18)
    "ch": 13, "tʃ": 13, "tɕ": 14, "j": 14, "jh": 15, "dʒ": 15, "dz": 16, "ts": 17, "c": 17, "z": 16, "zh": 18, "x": 19,
    # Fricatives (19..30)
    "f": 20, "v": 21, "th_f": 22, "θ": 22, "dh": 23, "ð": 23, "s": 24, "sh": 25, "ʃ": 25, "ɕ": 19,
    "ʒ": 26, "h": 27, "hh": 27, "ʁ": 28, "χ": 28, "ç": 29, "ß": 24, "ɸ": 20,
    # Nasals (31..35)
    "m": 31, "n": 32, "ng": 33, "ŋ": 33, "ɲ": 34, "ñ": 34, "ɴ": 33,
    # Liquids & Glides (36..41)
    "l": 36, "r": 37, "ɹ": 37, "ɾ": 37, "ʀ": 28, "w": 38, "y": 39, "ɥ": 40, "ʎ": 36, "ɫ": 36,
    # Vowels — front unrounded (42..46)
    "i": 42, "iy": 42, "ih": 43, "ɪ": 43, "e": 44, "ey": 44, "eh": 45, "ɛ": 45, "ae": 46, "æ": 46,
    # Vowels — central / schwa (47..50)
    "ax": 47, "ə": 47, "ah": 48, "ʌ": 48, "er": 49, "ɝ": 49, "ɚ": 49, "ɨ": 50, "ɯ": 50, "ɤ": 50,
    # Vowels — back & open (51..56)
    "a": 51, "aa": 51, "ɑ": 51, "ao": 52, "ɔ": 52, "o": 53, "ow": 53, "uh": 54, "ʊ": 54, "u": 55, "uw": 55, "ɒ": 52,
    # Vowels — front rounded (French/German/Chinese ü: 56..58)
    "y_v": 56, "ü": 56, "v_zh": 56, "ø": 57, "œ": 58, "eu": 57,
    # Diphthongs & Nasal vowels (59..63)
    "ai": 59, "ay": 59, "au": 60, "aw": 60, "oi": 61, "oy": 61, "ei": 44, "ou": 53,
    "an": 62, "en": 62, "in": 62, "on": 63, "un": 63, "ang": 62, "eng": 62, "ing": 62, "ong": 63,
    "ã": 62, "ɛ̃": 62, "ɔ̃": 63, "œ̃": 63,
}


def phoneme_to_ipa_id(ph: str) -> int:
    """Map any corpus phoneme label (ARPAbet, IPA, Pinyin, GTSinger, DiffSinger) -> [0..63]."""
    s = str(ph).strip().lower()
    if not s:
        return 0
    if "/" in s:
        s = s.split("/", 1)[1]
    if "_" in s:
        parts = s.split("_")
        if len(parts[-1]) == 2 and parts[-1].isalpha() and len(parts) >= 2:
            s = "_".join(parts[:-1])
        elif len(parts[0]) == 2 and parts[0].isalpha() and len(parts) >= 2:
            s = "_".join(parts[1:])
    core = re.sub(r"[0-9ːˈˌ:]+", "", s)
    if not core:
        return 0
    if core in _IPA_GROUPS:
        return _IPA_GROUPS[core]
    if "~" in core or "\u0303" in core:
        return 63 if any(c in core for c in ("o", "ɔ", "u", "œ")) else 62
    # Fallback prefix match on longest prefix
    for plen in (3, 2, 1):
        if len(core) >= plen and core[:plen] in _IPA_GROUPS:
            return _IPA_GROUPS[core[:plen]]
    return 47 if is_vowel_phoneme(core) else 24


FRENCH_ACCENTS = set("èêàâôûîçœùé")


def _syllabify_simple_piece(piece: str) -> List[Tuple[str, int, int]]:
    """Deterministic zero-dict orthographic syllabifier for a single Latin/Cyrillic token."""
    n = len(piece)
    if n < 4 or not ALPHA_WORD_RE.match(piece):
        return [(piece, 0, n)]

    low = piece.lower()
    has_cyr = any("\u0400" <= c <= "\u04ff" for c in low)

    # Locate contiguous vowel clusters [start, end)
    clusters: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        ch = low[i]
        # Treat 'qu' + vowel as consonant 'qu' + vowel
        if ch == "q" and i + 2 < n and low[i + 1] == "u" and low[i + 2] in LATIN_VOWELS:
            i += 2
            continue
        # Treat leading or intervocalic 'y' before a vowel ('you', 'royaume', 'voyage', 'saying') as consonant glide /j/
        if ch == "y" and i + 1 < n and low[i + 1] in LATIN_VOWELS:
            if i == 0 or low[i - 1] in "'’" or low[i - 1] in LATIN_VOWELS:
                i += 1
                continue
        if ch in ALL_VOWELS:
            s = i
            i += 1
            while i < n and low[i] in ALL_VOWELS:
                # Break vowel cluster at intervocalic 'y' followed by another vowel (e.g. 'roy-aume', 'vo-yage')
                if low[i] == "y" and i + 1 < n and low[i + 1] in LATIN_VOWELS:
                    break
                i += 1
            clusters.append((s, i))
        else:
            i += 1

    if len(clusters) <= 1:
        return [(piece, 0, n)]

    # English/French/Latin silent trailing vowel cluster heuristics
    if not has_cyr:
        last_s, last_e = clusters[-1]
        tail = low[last_s:]
        prev_ch = low[last_s - 1] if last_s > 0 else ""
        has_fr_accent = any(c in FRENCH_ACCENTS for c in low)
        # 1. Trailing unaccented '-e' (or contraction '-e's', '-e'd', '-e're', '-e've', '-e'll') preceded by consonant
        if tail in ("e", "e's", "e’s", "e'd", "e’d", "e're", "e’re", "e've", "e’ve", "e'll", "e’ll") and prev_ch not in ALL_VOWELS:
            is_syllabic_le = (
                tail == "e"
                and prev_ch == "l"
                and last_s >= 2
                and low[last_s - 2] not in ALL_VOWELS
                and low[last_s - 2] not in "lr"
                and not has_fr_accent
            )
            if not is_syllabic_le:
                clusters.pop()
        # 2. Trailing unaccented '-ed' (keep as syllable only after 't'/'d', e.g. 'rus-ted', 'wan-ted')
        elif tail == "ed" and prev_ch not in ("t", "d") and prev_ch not in ALL_VOWELS and len(clusters) >= 2:
            if low.isascii():
                clusters.pop()
        # 3. Trailing unaccented '-es':
        #    - English ASCII (keep after sibilants s/x/z/c/g/sh/ch)
        #    - French accented words like 'mères', 'pères', 'fêtes', 'têtes', 'rêves', 'lèvres'
        elif tail == "es" and len(clusters) >= 2:
            if has_fr_accent:
                clusters.pop()
            elif low.isascii():
                prev2 = low[max(0, last_s - 2) : last_s]
                if prev_ch not in ("s", "x", "z", "c", "g") and prev2 not in ("sh", "ch"):
                    clusters.pop()
        # 4. French silent plural verb '-ent' (e.g. 'chantent', 'rêvent', 'pensent', 'vivent')
        #    Strictly exclude '-ment' adverbs/nouns & common English '-ent' words
        elif tail == "ent" and len(clusters) >= 2 and last_s >= 2:
            prev2 = low[max(0, last_s - 2) : last_s]
            if prev_ch not in ("m", "i", "u") and prev_ch not in ALL_VOWELS and prev2 not in ("qu",):
                if has_fr_accent or (len(low) >= 6 and prev_ch in ("t", "s", "v", "n", "l", "r", "c", "g", "p", "d", "b", "f")):
                    if low not in (
                        "parent", "present", "student", "talent", "silent", "current", "agent", "event",
                        "accent", "recent", "decent", "client", "patient", "ancient", "different", "innocent",
                        "content", "percent", "prevent", "invent", "intent", "extent", "consent", "descent",
                        "comment", "moment", "element", "segment", "payment", "statement", "treatment", "movement",
                    ):
                        clusters.pop()

    if len(clusters) <= 1:
        return [(piece, 0, n)]

    # Maximal-onset consonant split between adjacent vowel nuclei
    cuts = [0]
    for k in range(len(clusters) - 1):
        c_start = clusters[k][1]
        c_end = clusters[k + 1][0]
        cons = low[c_start:c_end]
        # Strip apostrophe from onset decision
        if len(cons) == 0:
            cut = c_end
        elif len(cons) == 1:
            cut = c_start
        elif len(cons) >= 3 and cons[-3:] in VALID_ONSET_3:
            cut = c_end - 3
        elif len(cons) >= 2 and cons[-2:] in VALID_ONSET_2:
            cut = c_end - 2
        else:
            cut = c_end - 1
        # Keep apostrophe attached to the right side only if not creating an empty left piece
        if cut > cuts[-1] and cut < n:
            cuts.append(cut)
    cuts.append(n)

    out: List[Tuple[str, int, int]] = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b > a:
            out.append((piece[a:b], a, b))
    if not out or "".join(x[0] for x in out) != piece:
        return [(piece, 0, n)]
    return out


def syllabify_word(word: str) -> List[Tuple[str, int, int]]:
    """Universal zero-dictionary orthographic syllabifier for Latin & Cyrillic words.
    CJK, Kana, Hangul, numbers, and short/monosyllabic words return unchanged as 1 unit.
    Returns list of (syll_text, rel_start, rel_end) strictly covering word.
    """
    if len(word) < 4 or not ALPHA_WORD_RE.match(word):
        return [(word, 0, len(word))]

    # Handle hyphenated compounds (e.g. 'pre-chorus', 'self-control') piece-by-piece
    if "-" in word:
        out: List[Tuple[str, int, int]] = []
        pos = 0
        for part in word.split("-"):
            if part:
                for st, a, b in _syllabify_simple_piece(part):
                    out.append((st, pos + a, pos + b))
            pos += len(part) + 1
        return out if out else [(word, 0, len(word))]

    return _syllabify_simple_piece(word)


def _clip_ph_spans(
    phs: Optional[List[str]],
    ph_spans: Optional[List[Tuple[float, float]]],
    s_t: float,
    e_t: float,
) -> Optional[List[List]]:
    if not phs or not ph_spans or len(phs) != len(ph_spans):
        return None
    out = []
    for p, (ps, pe) in zip(phs, ph_spans):
        a = max(s_t, ps)
        b = min(e_t, pe)
        if b > a + 0.004:
            out.append([str(p), round(a, 4), round(b, 4)])
    return out if out else None


def align_phonemes_to_syllables(
    word: str,
    word_start: float,
    word_end: float,
    phs: Optional[List[str]] = None,
    ph_spans: Optional[List[Tuple[float, float]]] = None,
) -> List[dict]:
    """Split a word into orthographic syllables with exact phoneme-guided 10ms boundaries!
    Used during manifest building for GTSinger (all 9 langs singing + paired speech) & SynthGT.
    Attaches exact phoneme spans `phs: [[ph, s, e], ...]` when available for IPA supervision.
    """
    sylls = [s for s, _, _ in syllabify_word(word)]
    if len(sylls) <= 1 or (word_end - word_start) < 0.045:
        item = {"text": word, "start": round(word_start, 4), "end": round(word_end, 4)}
        cp = _clip_ph_spans(phs, ph_spans, word_start, word_end)
        if cp:
            item["phs"] = cp
        return [item]

    n_syl = len(sylls)
    # 1. Try exact acoustic vowel-nucleus grouping from phoneme annotations
    if phs and ph_spans and len(phs) == len(ph_spans):
        v_idxs = [i for i, p in enumerate(phs) if is_vowel_phoneme(p)]
        if len(v_idxs) == n_syl:
            # Group phonemes around vowel nuclei using maximal-onset rule:
            # consonants between vowel k and vowel k+1 split before the last consonant (or all to k+1 if 1 consonant)
            cuts = [0]
            for k in range(n_syl - 1):
                c0 = v_idxs[k] + 1
                c1 = v_idxs[k + 1]
                n_c = c1 - c0
                if n_c <= 0:
                    cuts.append(c1)
                elif n_c == 1:
                    cuts.append(c0)
                else:
                    cuts.append(c1 - 1)
            cuts.append(len(phs))
            res = []
            valid = True
            for k, stxt in enumerate(sylls):
                p_lo, p_hi = cuts[k], cuts[k + 1]
                if p_hi <= p_lo:
                    valid = False
                    break
                s_t = ph_spans[p_lo][0]
                e_t = ph_spans[p_hi - 1][1]
                if e_t <= s_t + 0.01:
                    valid = False
                    break
                u_obj = {"text": stxt, "start": round(s_t, 4), "end": round(e_t, 4)}
                cp = [[str(phs[pi]), round(ph_spans[pi][0], 4), round(ph_spans[pi][1], 4)] for pi in range(p_lo, p_hi) if ph_spans[pi][1] > ph_spans[pi][0] + 0.004]
                if cp:
                    u_obj["phs"] = cp
                res.append(u_obj)
            if valid and len(res) == n_syl:
                return res

    # 2. Fallback when ortho syllable count != phoneme vowel count (e.g. elided schwa):
    # Distribute proportionally by syllable character weight, snapping internal cuts to nearest phoneme boundary!
    weights = [max(1.0, float(len(s))) for s in sylls]
    tot_w = sum(weights)
    dur = word_end - word_start
    bounds = [word_start]
    cum = 0.0
    ph_edges = sorted({t for s0, e0 in (ph_spans or []) for t in (s0, e0) if word_start + 0.018 < t < word_end - 0.018})
    for k in range(n_syl - 1):
        cum += weights[k]
        target = word_start + dur * (cum / tot_w)
        if ph_edges:
            nearest = min(ph_edges, key=lambda x: abs(x - target))
            max_snap = dur / float(n_syl) * 0.45
            if abs(nearest - target) <= max_snap and nearest > bounds[-1] + 0.018 and nearest < word_end - 0.018 * (n_syl - 1 - k):
                target = nearest
        bounds.append(target)
    bounds.append(word_end)

    res = []
    for k, stxt in enumerate(sylls):
        s_t, e_t = bounds[k], bounds[k + 1]
        if e_t <= s_t + 0.01:
            item = {"text": word, "start": round(word_start, 4), "end": round(word_end, 4)}
            cp = _clip_ph_spans(phs, ph_spans, word_start, word_end)
            if cp:
                item["phs"] = cp
            return [item]
        u_obj = {"text": stxt, "start": round(s_t, 4), "end": round(e_t, 4)}
        cp = _clip_ph_spans(phs, ph_spans, s_t, e_t)
        if cp:
            u_obj["phs"] = cp
        res.append(u_obj)
    return res


@dataclass
class LyricsUnit:
    text: str
    line_idx: int
    char_start: int
    char_end: int
    word_idx: int = -1


@dataclass
class ParsedLyrics:
    lines: List[str]
    units: List[LyricsUnit]
    line_unit_spans: List[Tuple[int, int]]  # inclusive-exclusive [s, e) per line
    line_meta_prior: List[float]  # q_meta in [0, 1] per line
    words: List[LyricsUnit] | None = None
    word_unit_spans: List[Tuple[int, int]] | None = None
    line_word_spans: List[Tuple[int, int]] | None = None


def detect_liaison_boundaries(units: List[LyricsUnit], line_unit_spans: List[Tuple[int, int]]) -> List[bool]:
    """Q3.1 Zero-dictionary detector for cross-word liaison/enchaînement boundaries (FR/EN/ES/DE).
    Returns [N] bool where True at index u means boundary u -> u+1 is a fluid liaison transition.
    """
    n = len(units)
    flags = [False] * n
    liaison_ends = set("sxztnrd")
    liaison_starts = LATIN_VOWELS | {"h"}
    for su, eu in line_unit_spans:
        for u in range(su, max(su, eu - 1)):
            u_cur, u_nxt = units[u], units[u + 1]
            # Only cross-word transitions within the same line
            if u_cur.word_idx >= 0 and u_cur.word_idx == u_nxt.word_idx:
                continue
            t1 = u_cur.text.strip().lower()
            t2 = u_nxt.text.strip().lower()
            if t1 and t2 and (t1[-1] in liaison_ends) and (t2[0] in liaison_starts):
                flags[u] = True
    return flags


def is_meta_line_prior(line: str, line_idx: int = -1) -> float:
    s = line.strip()
    if not s:
        return 1.0
    if META_LINE_RE.search(s):
        return 0.97
    if " - " in s and len(s) <= 50:
        return 0.95 if line_idx == 0 else 0.85
    if (":" in s or "：" in s) and len(s) <= 32:
        return 0.88
    return 0.02


def split_lyrics_to_units(lines: List[str], syllabify: bool = True, expand_tn: bool = True) -> ParsedLyrics:
    """Deterministically segment raw multilingual lyrics into syllable/char alignment units,
    preserving exact original word boundaries in `words`, `word_unit_spans`, and `line_word_spans`.
    Supports zero-latency spoken TN expansion for acronyms ('RTX') and numbers ('4080').
    """
    clean_lines: List[str] = []
    units: List[LyricsUnit] = []
    words: List[LyricsUnit] = []
    line_unit_spans: List[Tuple[int, int]] = []
    line_word_spans: List[Tuple[int, int]] = []
    word_unit_spans: List[Tuple[int, int]] = []
    line_meta_prior: List[float] = []

    for raw in lines:
        s = raw.strip().translate(_FW_TRANS)
        if not s:
            continue
        li = len(clean_lines)
        start_u = len(units)
        start_w = len(words)
        for m in UNIT_RE.finditer(s):
            w_idx = len(words)
            w_txt = m.group(0)
            w_cs, w_ce = m.start(), m.end()
            words.append(LyricsUnit(text=w_txt, line_idx=li, char_start=w_cs, char_end=w_ce, word_idx=w_idx))
            wu_s = len(units)
            expanded = expand_spoken_token(w_txt, s, w_cs, w_ce) if expand_tn else None
            if expanded:
                for stxt in expanded:
                    units.append(
                        LyricsUnit(
                            text=stxt,
                            line_idx=li,
                            char_start=w_cs,
                            char_end=w_ce,
                            word_idx=w_idx,
                        )
                    )
            else:
                pieces = syllabify_word(w_txt) if syllabify else [(w_txt, 0, len(w_txt))]
                for stxt, rel_s, rel_e in pieces:
                    units.append(
                        LyricsUnit(
                            text=stxt,
                            line_idx=li,
                            char_start=w_cs + rel_s,
                            char_end=w_cs + rel_e,
                            word_idx=w_idx,
                        )
                    )
            word_unit_spans.append((wu_s, len(units)))
        end_u = len(units)
        end_w = len(words)
        if end_u == start_u:
            continue
        clean_lines.append(s)
        line_unit_spans.append((start_u, end_u))
        line_word_spans.append((start_w, end_w))
        line_meta_prior.append(is_meta_line_prior(s, line_idx=li))

    return ParsedLyrics(
        lines=clean_lines,
        units=units,
        line_unit_spans=line_unit_spans,
        line_meta_prior=line_meta_prior,
        words=words,
        word_unit_spans=word_unit_spans,
        line_word_spans=line_word_spans,
    )


def decompose_jamo_or_bytes(unit_text: str) -> Tuple[int, int, int, List[int]]:
    """Deterministic Hangul Jamo decomposition (zero dict) + UTF-8 byte sequence."""
    cho, jung, jong = 0, 0, 0
    if len(unit_text) == 1:
        cp = ord(unit_text)
        if 0xAC00 <= cp <= 0xD7A3:
            idx = cp - 0xAC00
            cho = (idx // (21 * 28)) + 1       # 1..19
            jung = ((idx % (21 * 28)) // 28) + 1  # 1..21
            jong = (idx % 28) + 1              # 1..28
    raw_bytes = list(unit_text.lower().encode("utf-8"))[:16]
    if not raw_bytes:
        raw_bytes = [0]
    return cho, jung, jong, raw_bytes


class PrunedQwen3TokenizerHelper:
    """Maps Qwen3 tokenizer IDs into the pruned lyrics vocabulary table."""

    def __init__(self, orig_tokenizer_dir: pathlib.Path, vocab_map_path: pathlib.Path):
        self.tokenizer = AutoTokenizer.from_pretrained(str(orig_tokenizer_dir))
        vmap = json.loads(vocab_map_path.read_text(encoding="utf-8"))
        keep_old_ids = vmap["keep_old_ids"]
        self.vocab_size = len(keep_old_ids)
        self.old_to_new = {old_id: new_id for new_id, old_id in enumerate(keep_old_ids)}
        # Byte fallback map (ids 0..255 are always preserved in keep_old_ids)
        self.unk_new_id = self.old_to_new.get(self.tokenizer.unk_token_id, 0)

    def encode_units(self, parsed: ParsedLyrics) -> dict:
        """Encode full lyrics line-by-line and compute unit -> token spans."""
        all_tok_ids: List[int] = []
        unit_tok_spans: List[Tuple[int, int]] = []
        jamo_triples: List[Tuple[int, int, int]] = []
        byte_seqs: List[List[int]] = []

        for u in parsed.units:
            old_ids = self.tokenizer.encode(u.text, add_special_tokens=False)
            mapped: List[int] = []
            for oid in old_ids:
                nid = self.old_to_new.get(oid, -1)
                if nid >= 0:
                    mapped.append(nid)
                else:
                    # Fallback to byte tokens if rare token was pruned
                    for b in self.tokenizer.decode([oid]).encode("utf-8"):
                        mapped.append(self.old_to_new.get(b, self.unk_new_id))
            if not mapped:
                mapped = [self.unk_new_id]
            s = len(all_tok_ids)
            all_tok_ids.extend(mapped)
            e = len(all_tok_ids)
            unit_tok_spans.append((s, e))

            cho, jung, jong, bseq = decompose_jamo_or_bytes(u.text)
            jamo_triples.append((cho, jung, jong))
            byte_seqs.append(bseq)

        # Pad byte sequences to [N, 16]
        max_b = 16
        byte_mat = torch.zeros((len(parsed.units), max_b), dtype=torch.long)
        byte_len = torch.zeros((len(parsed.units),), dtype=torch.long)
        for i, bseq in enumerate(byte_seqs):
            L = min(len(bseq), max_b)
            byte_mat[i, :L] = torch.tensor(bseq[:L], dtype=torch.long)
            byte_len[i] = max(L, 1)

        return {
            "token_ids": torch.tensor(all_tok_ids, dtype=torch.long),
            "unit_tok_spans": unit_tok_spans,
            "jamo_ids": torch.tensor(jamo_triples, dtype=torch.long),
            "byte_ids": byte_mat,
            "byte_lens": byte_len,
            "line_unit_spans": parsed.line_unit_spans,
            "line_meta_prior": torch.tensor(parsed.line_meta_prior, dtype=torch.float32),
        }


class MultilingualLyricsEncoder(nn.Module):
    """Dual-branch zero-dictionary lyrics encoder:
      - Branch 1: Frozen pruned Qwen3 embeddings + first 2 Qwen3 Transformer layers
                  (bidirectional attention for contextual polyphone & cross-lingual pronunciation)
      - Branch 2: Deterministic UTF-8 byte Conv1D + Hangul Jamo triple embeddings + Bi-Conv1D residual
    """

    def __init__(
        self,
        text_config_dict: dict,
        out_dim: int = 512,
        freeze_embeddings: bool = True,
    ):
        super().__init__()
        self.text_cfg = Qwen3ASRTextConfig(**text_config_dict)
        # Ensure SDPA / eager works seamlessly for bidirectional alignment encoding
        if not getattr(self.text_cfg, "_attn_implementation", None):
            self.text_cfg._attn_implementation = "sdpa"
        self.d_text = int(self.text_cfg.hidden_size)  # 1024
        self.out_dim = out_dim

        # Branch 1: Pretrained Qwen3 embeddings + 2 layers
        self.embed_tokens = nn.Embedding(self.text_cfg.vocab_size, self.d_text)
        self.rotary_emb = Qwen3ASRThinkerTextRotaryEmbedding(self.text_cfg)
        self.layers = nn.ModuleList(
            [Qwen3ASRThinkerTextDecoderLayer(self.text_cfg, layer_idx=i) for i in range(self.text_cfg.num_hidden_layers)]
        )
        for layer in self.layers:
            layer.self_attn.is_causal = False  # Bidirectional context for alignment encoding
        self.norm = Qwen3ASRThinkerTextRMSNorm(self.d_text, eps=self.text_cfg.rms_norm_eps)
        self.branch1_proj = nn.Linear(self.d_text, out_dim)

        if freeze_embeddings:
            self.embed_tokens.weight.requires_grad_(False)

        # Branch 2: Fine-grained UTF-8 byte + Hangul Jamo pronunciation residual (~6.8M)
        d_sub = 256
        self.byte_emb = nn.Embedding(257, d_sub, padding_idx=0)
        self.byte_conv = nn.Sequential(
            nn.Conv1d(d_sub, d_sub, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_sub, d_sub, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.jamo_cho = nn.Embedding(21, 64, padding_idx=0)
        self.jamo_jung = nn.Embedding(23, 64, padding_idx=0)
        self.jamo_jong = nn.Embedding(30, 64, padding_idx=0)
        self.sub_proj = nn.Linear(d_sub + 192, out_dim)

        # Contextual unit-level bidirectional Conv1D residual block
        self.unit_ctx = nn.Sequential(
            nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
            nn.Conv1d(out_dim, out_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_dim),
        )
        self.final_norm = nn.LayerNorm(out_dim)

    def load_pretrained_qwen3(self, safetensors_path: pathlib.Path):
        sd = load_file(str(safetensors_path))
        own = self.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(own[k].dtype))
                loaded += 1
        return loaded

    def forward(
        self,
        token_ids: torch.Tensor,          # [B, L_tok]
        token_mask: torch.Tensor,         # [B, L_tok] bool
        unit_tok_spans: List[List[Tuple[int, int]]],
        jamo_ids: torch.Tensor,           # [B, N_max, 3]
        byte_ids: torch.Tensor,           # [B, N_max, 16]
        byte_lens: torch.Tensor,          # [B, N_max]
        unit_mask: torch.Tensor,          # [B, N_max] bool
    ) -> torch.Tensor:
        """Returns contextual unit embeddings [B, N_max, out_dim]."""
        B, L_tok = token_ids.shape
        N_max = unit_mask.shape[1]
        device = token_ids.device

        # 1. Branch 1: Bidirectional Qwen3 2-layer contextual encoding
        h = self.embed_tokens(token_ids)
        pos_1d = torch.arange(L_tok, device=device).unsqueeze(0).expand(B, L_tok)
        pos_3d = pos_1d.unsqueeze(0).expand(3, B, L_tok)
        position_embeddings = self.rotary_emb(h, pos_3d)

        # Bidirectional padding mask [B, 1, L_tok, L_tok]
        attn_mask = torch.zeros((B, 1, L_tok, L_tok), dtype=h.dtype, device=device)
        if not token_mask.all():
            invalid_k = (~token_mask).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L_tok]
            attn_mask = attn_mask.masked_fill(invalid_k, torch.finfo(h.dtype).min)

        for layer in self.layers:
            layer_out = layer(
                h,
                attention_mask=attn_mask,
                position_embeddings=position_embeddings,
            )
            h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
        h = self.norm(h)
        h_proj = self.branch1_proj(h)  # [B, L_tok, out_dim]

        # Span pool token representations back to visual alignment units
        unit_b1 = torch.zeros((B, N_max, self.out_dim), dtype=h_proj.dtype, device=device)
        for b in range(B):
            for ui, (s, e) in enumerate(unit_tok_spans[b]):
                if e > s:
                    unit_b1[b, ui] = h_proj[b, s:e].mean(dim=0)

        # 2. Branch 2: Byte Conv1D + Hangul Jamo residual
        b_emb = self.byte_emb(byte_ids.view(B * N_max, -1)).transpose(1, 2)  # [B*N, d_sub, 16]
        b_feat = self.byte_conv(b_emb)  # [B*N, d_sub, 16]
        # Masked mean pool over valid UTF-8 bytes
        b_idx = torch.arange(byte_ids.shape[-1], device=device).unsqueeze(0)
        b_valid = (b_idx < byte_lens.view(-1, 1)).unsqueeze(1).to(b_feat.dtype)
        b_pool = (b_feat * b_valid).sum(dim=-1) / b_valid.sum(dim=-1).clamp(min=1.0)
        b_pool = b_pool.view(B, N_max, -1)

        j_cho = self.jamo_cho(jamo_ids[..., 0])
        j_jung = self.jamo_jung(jamo_ids[..., 1])
        j_jong = self.jamo_jong(jamo_ids[..., 2])
        sub_feat = self.sub_proj(torch.cat([b_pool, j_cho, j_jung, j_jong], dim=-1))

        # Combine + masked contextual unit Conv1D
        u_feat = (unit_b1 + sub_feat) * unit_mask.unsqueeze(-1).to(unit_b1.dtype)
        u_ctx = self.unit_ctx(u_feat.transpose(1, 2)).transpose(1, 2)
        out = self.final_norm(u_feat + u_ctx) * unit_mask.unsqueeze(-1).to(u_feat.dtype)
        return out

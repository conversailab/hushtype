"""
Ultra-fast (<2ms) 100% local post-processor for dictated transcripts.
1. Collapses spaced-out acronyms from vocab.txt / screen context (e.g. "A D K" -> "ADK").
2. Fixes close phonetic whisper/ASR confusions against your vocab.txt + live screen terms
   (e.g. "get hub" -> "GitHub", "type script" -> "TypeScript").
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from context_vocab import get_screen_context_terms, load_static_vocab

# Explicit high-precision multi-word phonetic confusions observed on real whispered audio
KNOWN_PHONETIC_FIXES: list[tuple[str, str]] = [
    (r"\bget\s+hub\b", "GitHub"),
    (r"\btype\s+script\b", "TypeScript"),
    (r"\bjava\s+script\b", "JavaScript"),
    (r"\bpost\s+gres\b", "Postgres"),
    (r"\bhot\s*bots\b", "hotwords"),
]

# Common everyday words we never overwrite with fuzzy screen-term matching
COMMON_ENGLISH_GUARD = {
    "about", "after", "again", "audit", "before", "being", "between", "check", "could",
    "doing", "every", "first", "found", "going", "great", "having", "house",
    "maybe", "might", "never", "other", "people", "place", "point", "really",
    "right", "should", "since", "small", "sound", "start", "still", "taking",
    "thank", "their", "there", "these", "thing", "think", "those", "three",
    "today", "under", "using", "where", "which", "while", "without", "working",
    "would", "write", "wrong", "years", "yesterday",
}


def _phonetic_key(word: str) -> str:
    """Lightweight phonetic skeleton tuned for unvoiced whisper confusions (p/b, t/d, k/g, f/v, ph/f, s/z)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    # English digraph phonetics (e.g. "ph" -> "f", "ck" -> "k")
    w = w.replace("ph", "f").replace("ck", "k").replace("wh", "w")
    # Merge voiced/unvoiced pairs that collapse when whispering
    trans = str.maketrans({
        "b": "p",
        "d": "t",
        "g": "k",
        "v": "f",
        "z": "s",
        "c": "k",
        "q": "k",
    })
    w = w.translate(trans)
    # Collapse repeated letters and drop interior vowels except first char
    w = re.sub(r"(.)\1+", r"\1", w)
    if len(w) > 2:
        w = w[0] + re.sub(r"[aeiouyh]", "", w[1:])
    return w


def _clean_fillers_and_casing(text: str) -> str:
    """
    <1ms local polish (no LLM):
    1. Strips standalone spoken fillers ('uh', 'um', 'umm', 'uhh', ', you know,').
    2. Fixes stray mid-sentence capitals on common words Parakeet occasionally capitalizes ('Right').
    """
    out = text
    # Strip ASR hotword hallucination loops (3+ identical consecutive words)
    out = re.sub(r"\b([A-Za-z]{3,})(?:[\s,]+\1){2,}\b[.!?,]*\s*", "", out, flags=re.IGNORECASE)
    # Standalone fillers: "Uh, ...", ", um, ", " um "
    out = re.sub(r"(?:^|(?<=[\s,]))(?:uh+|um+|erm+|hmm+)[\s,]*(?=\s|$|[.,!?])", " ", out, flags=re.IGNORECASE)
    out = re.sub(r",\s*you\s+know\s*,", ",", out, flags=re.IGNORECASE)
    out = re.sub(r"\byou\s+know,\s*", "", out, flags=re.IGNORECASE)
    # Fix stray mid-sentence capitalization on "Right" (keep sentence-start "Right, ..." intact)
    out = re.sub(r"(?<=[a-z,]\s)Right\b", "right", out)
    # Clean punctuation & spacing left behind by filler removal
    out = re.sub(r"\s+([.,!?])", r"\1", out)
    out = re.sub(r"([.,!?])\s*,", r"\1", out)
    out = re.sub(r"^[\s,]+", "", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    if out and out[0].islower() and text and text[0].isupper():
        out = out[0].upper() + out[1:]
    return out


def _eat_self_corrections(text: str) -> str:
    """
    100% local (<1ms) self-correction cleanup on explicit cues only
    (never touches normal sentences like 'Sorry, I missed your call').
    """
    out = text

    # 1. "<clause>, scratch that / never mind, <new>" -> drop the clause right before the cue
    out = re.sub(
        r"(?:^|[.!?]\s+|,\s+)[^.!?]*?\b(?:scratch\s+that|never\s*mind|disregard\s+that)\b[\s,:-]*",
        lambda m: ". " if m.group(0).startswith((".", "!", "?")) else "",
        out,
        flags=re.IGNORECASE,
    )

    # 2. "<word>, sorry not <word>, <replacement>" -> "<replacement>"
    out = re.sub(
        r"\b([A-Za-z0-9_-]+)[\s,:-]+(?:sorry[\s,]+)?not\s+\1[\s,:-]+",
        "",
        out,
        flags=re.IGNORECASE,
    )

    # 3. "<word>, I mean <replacement>" -> "<replacement>"
    out = re.sub(
        r"\b[A-Za-z0-9_-]+[\s,]+i\s+mean[\s,]+",
        "",
        out,
        flags=re.IGNORECASE,
    )

    out = re.sub(r"\s{2,}", " ", out).strip()
    if out and out[0].islower() and text and text[0].isupper():
        out = out[0].upper() + out[1:]
    return out


def clean_transcript(
    text: str,
    include_screen: bool = True,
    extra_screen_terms: list[str] | None = None,
) -> str:
    if not text or not text.strip():
        return text

    out = _clean_fillers_and_casing(_eat_self_corrections(text.strip()))

    # 1. Apply known multi-word whisper phonetic fixes
    for pat, repl in KNOWN_PHONETIC_FIXES:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)

    # Gather live screen OCR terms ONLY (no static vocab.txt overwriting off-screen words)
    if extra_screen_terms:
        screen_terms = list(extra_screen_terms)
    elif include_screen:
        screen_terms = get_screen_context_terms(max_terms=45, use_ocr=False)
    else:
        screen_terms = []
    screen_low_set = {t.lower() for t in screen_terms}
    terms = screen_terms

    # Deduplicate preserving casing
    unique_terms: list[str] = []
    seen: set[str] = set()
    for t in terms:
        low = t.lower()
        if low not in seen:
            seen.add(low)
            unique_terms.append(t)

    # 2. Collapse spaced-out acronyms that exist in vocab / live screen (e.g., "A D K" -> "ADK")
    for t in unique_terms:
        if t.isupper() and 2 <= len(t) <= 6 and t.isalpha():
            spaced = r"\b" + r"[\s.-]+".join(list(t)) + r"\b"
            out = re.sub(spaced, t, out, flags=re.IGNORECASE)

    # 3. Generic 2-word phonetic split matcher against live screen + vocab terms (len >= 7)
    # Catches any compound name split in two by ASR (e.g. "type script" -> "TypeScript")
    long_vocab = [(t, t.lower(), _phonetic_key(t)) for t in unique_terms if len(t) >= 7 and t.isalpha()]
    words = out.split(" ")
    if len(words) >= 2 and long_vocab:
        rebuilt: list[str] = []
        i = 0
        while i < len(words):
            if i + 1 < len(words):
                w1 = re.sub(r"[^A-Za-z]", "", words[i])
                w2 = re.sub(r"[^A-Za-z]", "", words[i + 1])
                if len(w1) >= 2 and len(w2) >= 2:
                    if w1.lower() in seen:
                        rebuilt.append(words[i])
                        i += 1
                        continue
                    joined = (w1 + w2).lower()
                    joined_ph = joined.replace("ph", "f").replace("ck", "k")
                    jpk = _phonetic_key(joined)
                    matched = None
                    for orig, vlow, vpk in long_vocab:
                        if jpk and vpk and abs(len(joined_ph) - len(vlow)) <= 2:
                            # Also allow leading vowel mismatch on live screen terms (e.g. leading vowel whisper slip)
                            pk_sim = SequenceMatcher(None, jpk, vpk).ratio()
                            same_cons = (len(jpk) >= 4 and len(vpk) >= 4 and jpk[1:] == vpk[1:] and jpk[0] in "aeiou" and vpk[0] in "aeiou")
                            str_sim = SequenceMatcher(None, joined_ph, vlow).ratio()
                            if ((jpk == vpk or pk_sim >= 0.85) and str_sim >= 0.76) or (
                                vlow in screen_low_set and same_cons and str_sim >= 0.70
                            ):
                                matched = orig
                                break
                    if matched:
                        trail = re.search(r"[^A-Za-z]+$", words[i + 1])
                        rebuilt.append(matched + (trail.group(0) if trail else ""))
                        i += 2
                        continue
            rebuilt.append(words[i])
            i += 1
        out = " ".join(rebuilt)

    # 4. Single-word phonetic + fuzzy match (live screen terms get slightly looser phonetic tolerance)
    vocab_index: list[tuple[str, str, str, bool]] = []
    for t in unique_terms:
        if len(t) >= 5 and t.isalpha():
            vocab_index.append((t, t.lower(), _phonetic_key(t), t.lower() in screen_low_set))

    def _fix_token(m: re.Match) -> str:
        tok = m.group(0)
        low = tok.lower()
        if len(low) < 5:
            return tok
        # Exact case-insensitive match -> normalize casing (e.g. github -> GitHub)
        for orig, vlow, _, _ in vocab_index:
            if low == vlow:
                return orig
        if low in COMMON_ENGLISH_GUARD:
            return tok
        pk = _phonetic_key(low)
        if not pk:
            return tok
        best_orig = None
        best_score = 0.0
        for orig, vlow, vpk, on_screen in vocab_index:
            if not vpk or abs(len(low) - len(vlow)) > 3:
                continue
            pk_sim = 1.0 if pk == vpk else SequenceMatcher(None, pk, vpk).ratio()
            str_sim = SequenceMatcher(None, low, vlow).ratio()
            # Live screen terms: safe phonetic match (e.g. parakir -> Parakeet, githup -> GitHub)
            if on_screen and ((pk == vpk and str_sim >= 0.54 and abs(len(low) - len(vlow)) <= 2) or (pk_sim >= 0.80 and str_sim >= 0.66)):
                score = pk_sim * 0.5 + str_sim * 0.5 + 0.03
            # Static vocab.txt: stricter bar to avoid false positives when term isn't on screen
            elif (pk == vpk and str_sim >= 0.72) or (pk_sim >= 0.85 and str_sim >= 0.76):
                score = pk_sim * 0.5 + str_sim * 0.5
            else:
                continue
            if score > best_score:
                best_score = score
                best_orig = orig
        return best_orig if best_orig else tok

    out = re.sub(r"\b[A-Za-z]{5,}\b", _fix_token, out)
    return out

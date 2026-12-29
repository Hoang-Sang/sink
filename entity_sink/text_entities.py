"""Prompt cleaning, noun-chunk extraction, umT5 offset alignment, 3-way state routing, and bounded quota."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import ftfy as _ftfy
except ImportError:
    _ftfy = None

_SPACY_NLP = None
_SPACY_CHECKED = False

_DETERMINERS = {
    "a", "an", "the", "this", "that", "these", "those", "some", "another",
    "other", "one", "two", "three", "his", "her", "their", "its", "my", "our",
}
_ADJECTIVE_OR_MOD_SUFFIXES = (
    "ing", "ed", "ly", "ous", "ful", "less", "ic", "al", "ive",
)
_PRONOUN_COREREF_TRIGGERS = {
    "she", "her", "hers", "herself",
    "he", "him", "his", "himself",
    "they", "them", "their", "theirs", "themselves",
}
_DORMANT_REENTRY_GROUP_TRIGGERS = (
    "the couple", "the pair", "both of them", "all three",
    "reunite", "reunites", "reunited",
)
_GROUP_COREF_TRIGGERS = _DORMANT_REENTRY_GROUP_TRIGGERS + (
    "together", "everyone", "each other",
)
_MENTAL_OR_OFFSCREEN_PATTERNS = (
    r"\bthinking about\b",
    r"\bremembers?\b",
    r"\bremembering\b",
    r"\bdreams? of\b",
    r"\bdreaming of\b",
    r"\bmentions?\b",
    r"\bunseen\b",
    r"\bwithout\b",
    r"\bno longer\b",
    r"\bleft the (?:room|scene|frame|shot|park|bakery|gallery|chamber)\b",
)


_MASC_HEADS = {
    "man", "boy", "king", "prince", "wizard", "knight", "father", "dad", "son",
    "brother", "grandfather", "grandpa", "uncle", "husband", "gentleman", "guy",
    "actor", "waiter", "policeman", "fireman", "lord", "duke", "monk",
}
_FEM_HEADS = {
    "woman", "girl", "queen", "princess", "witch", "mother", "mom", "daughter",
    "sister", "grandmother", "grandma", "aunt", "wife", "lady", "actress",
    "waitress", "ballerina", "bride", "nun", "duchess", "female",
}


def infer_gender_hint(head: str) -> str:
    h = head.lower().strip()
    if h in _MASC_HEADS:
        return "masc"
    if h in _FEM_HEADS:
        return "fem"
    return "unk"


@dataclass
class NounSpan:
    text: str
    head: str
    start_char: int
    end_char: int
    number: str = "Sing"       # "Sing" | "Plur"
    gender_hint: str = "unk"   # "masc" | "fem" | "unk"
    role_priority: float = 1.0 # 1.0=subject/agent, 0.8=direct obj, 0.6=accessory, 0.25=locative/partitive


def clean_prompt(text: str) -> str:
    """Exact mirror of Wan `HuggingfaceTokenizer._clean` (`clean='whitespace'`)."""
    if _ftfy is not None:
        text = _ftfy.fix_text(text)
    text = html.unescape(html.unescape(text)).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _get_spacy_nlp():
    global _SPACY_NLP, _SPACY_CHECKED
    if not _SPACY_CHECKED:
        _SPACY_CHECKED = True
        try:
            import spacy
            _SPACY_NLP = spacy.load("en_core_web_sm")
        except Exception:
            _SPACY_NLP = None
    return _SPACY_NLP


_LOCATIVE_OR_PARTITIVE_PREPS = {
    "in", "on", "at", "into", "onto", "of", "from", "through", "under", "over",
    "above", "below", "beneath", "behind", "beside", "against", "along", "across",
    "around", "toward", "towards", "near", "inside", "outside", "upon", "between",
    "among", "amid", "beyond", "down", "up",
}
_ACCESSORY_PREPS = {"with", "holding", "wearing", "carrying", "bearing"}

_ADJECTIVE_LY_WHITELIST = {
    "scaly", "ghostly", "friendly", "elderly", "lonely", "lovely", "lively",
    "curly", "chilly", "burly", "ugly", "holy", "silly", "jolly", "stately",
    "beastly", "prickly", "wrinkly", "bubbly", "cuddly", "sparkly", "crinkly",
    "belly", "jelly", "lily", "alley", "family", "butterfly", "firefly",
    "dragonfly", "early", "hilly", "woolly", "oily", "surly", "gnarly", "pearly",
}
_BARE_ADJ_NOT_NOUN = {
    "small", "large", "big", "little", "tiny", "huge", "tall", "short", "long",
    "old", "young", "new", "ancient", "modern", "bright", "dark", "dim", "pale",
    "deep", "wide", "narrow", "thick", "thin", "heavy", "light", "soft", "hard",
    "warm", "cold", "cool", "hot", "dry", "wet", "clean", "dirty", "messy",
    "busy", "quiet", "calm", "empty", "full", "open", "closed", "free", "clear",
    "translucent", "transparent", "colorful", "vibrant", "glowing", "shimmering",
    "sparkling", "kind", "gentle", "stern", "wise", "curious", "shy", "brave",
    "happy", "sad", "angry", "tired", "lonely", "lost", "hidden", "secret",
    "mysterious", "famous", "legendary", "renowned", "charismatic", "patient",
    "determined", "spare", "extra", "single", "double", "final", "first", "last",
    "next", "other", "same", "own", "real", "true", "pure", "fresh", "sweet",
    "sour", "bitter", "sharp", "blunt", "smooth", "rough", "flat", "round",
    "square", "red", "blue", "green", "yellow", "orange", "purple", "pink",
    "white", "black", "gray", "grey", "brown", "gold", "golden", "silver",
    "sorrowful", "agape", "unreadable", "harmless", "triumphant", "collaborative",
}

_COMMON_VERBS_AND_PARTICIPLES = {
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "do", "does", "did", "could", "will", "would", "may", "might", "must",
    "depicts", "wanders", "notices", "adds", "bobs", "continues", "remains",
    "freezes", "appears", "emerges", "stops", "rolls", "gives", "shows",
    "smiles", "laughs", "walks", "runs", "flies", "glides", "stands", "sits",
    "holds", "watches", "looks", "turns", "points", "reaches", "offers",
    "takes", "places", "waves", "chants", "flaps", "floats", "bursts", "pats",
    "sneezes", "plays", "dances", "sings", "joins", "enters", "studies",
    "pets", "strokes", "sips", "checkmates", "shakes", "scoops", "moves",
    "hovers", "begins", "starts", "tries", "lets", "gets", "becomes", "seems",
    "feels", "hears", "sees", "finds", "discovers", "uncovers", "approaches",
    "interrupts", "visits", "observes", "copies", "photobombs", "defends",
    "admires", "shares", "extracts", "monitors", "whirs", "drills", "scans",
    "extends", "checks", "pauses", "hesitates", "eats", "nods", "speaks",
    "kneels", "pries", "fades", "squeaks", "saunters", "smirks", "raises",
    "closes", "opens", "winks", "wags", "twirls", "circles", "flicks",
    "dapples", "filters", "darts", "casts", "reflects", "echoes", "sinks",
    "passes", "beams", "chews", "calls", "asks", "explains", "listens",
    "scrutinizes", "softens", "works", "practices", "levitates", "flips",
    "sends", "forms", "grows", "clanks", "dwarfs", "stacks", "peeks", "licks",
    "towers", "completes", "trembles", "drifts", "engages", "pretends",
    "gathers", "applauds", "roars", "grins",
    "plants", "waters", "flickers", "swings", "says", "settles", "switches",
    "burns", "melts", "dries", "evaporates", "wobbles", "spins", "streaks",
    "blooms", "sprouts", "dims", "rests", "slows", "circles", "explodes",
    "stand", "swim", "walk", "sit", "run", "fly", "glide", "practice", "work",
    "perform", "laugh", "watch", "look", "drill", "collect", "admire", "share",
    "trapped", "dressed", "huddled", "perched", "shaped", "known", "filled",
    "lit", "used", "made", "covered", "surrounded", "painted", "brightened",
    "completed", "interrupted", "approached", "visited", "observed", "copied",
    "photobombed", "surprised", "startled", "alerted", "guided", "engrossed",
    "wide", "agape", "sorrowful", "nearly", "almost", "now", "already", "together",
}

# Modifiers that do NOT define distinct contrasting entities (e.g. "small child" vs "small, curious child")
_NON_CONTRASTING_MODS = _DETERMINERS | {
    "in", "with", "of", "on", "at", "by", "wearing", "holding", "and", "or",
    "small", "little", "large", "big", "curious", "happy", "smiling", "stern",
    "lost", "looking", "young", "lone", "famous", "majestic", "giant", "tiny",
    "bright", "colorful", "vibrant", "completed", "collaborative", "new",
    "once", "gray", "busy", "ancient", "dusty", "dark", "abandoned", "dimly",
    "lit", "empty", "sunlit", "quiet", "vast", "dense", "nearby", "distant",
    "friendly", "sleek", "wise", "shy", "tired", "patient", "determined",
}


def _is_verb_or_adverb_stop(word_low: str, has_collected_noun: bool, next_word_low: Optional[str] = None) -> bool:
    if word_low in _COMMON_VERBS_AND_PARTICIPLES:
        return True
    if has_collected_noun and word_low.endswith("ly") and len(word_low) > 4 and word_low not in _ADJECTIVE_LY_WHITELIST:
        return True
    # Present participle after a noun head ("player practicing", "mouse building a castle", "diver exploring")
    if has_collected_noun and "-" not in word_low and word_low.endswith("ing") and len(word_low) > 4:
        noun_ing = {"king", "ring", "wing", "thing", "string", "spring", "ceiling", "railing", "clothing", "lighting", "morning", "evening"}
        if word_low not in noun_ing:
            # Words like "building"/"painting" act as participles when followed by a determiner or preposition
            if word_low in ("building", "painting", "drawing", "carving"):
                if next_word_low in _DETERMINERS or next_word_low in _LOCATIVE_OR_PARTITIVE_PREPS:
                    return True
            else:
                return True
    return False


def _role_priority_from_prev(prev_word: Optional[str], at_sentence_start: bool) -> float:
    if at_sentence_start or prev_word is None:
        return 1.0
    pw = prev_word.lower()
    if pw in ("by", "and", "when", "while", "as", "where"):
        return 1.0
    if pw in _LOCATIVE_OR_PARTITIVE_PREPS:
        return 0.25
    if pw in _ACCESSORY_PREPS:
        return 0.60
    return 0.80


def is_same_entity_span(
    cand_name: str,
    cand_head: str,
    existing_name: str,
    existing_head: str,
    dedup_by_full_name: bool = True,
) -> bool:
    """Return True if candidate span refers to the same entity as `existing_name`.

    Prevents descriptive re-phrasings ("small child" vs "small, curious child") from
    spawning duplicate entities while preserving genuinely contrasting same-head pairs
    ("woman in red" vs "woman in blue", "young basketball player" vs "retired player").
    """
    cn = cand_name.strip().lower()
    en = existing_name.strip().lower()
    if cn == en:
        return True
    ch = cand_head.strip().lower()
    eh = existing_head.strip().lower()
    if ch != eh:
        return False
    if not dedup_by_full_name:
        return True

    c_words = {w for w in re.findall(r"[a-z]+", cn) if w != ch and w not in _NON_CONTRASTING_MODS}
    e_words = {w for w in re.findall(r"[a-z]+", en) if w != eh and w not in _NON_CONTRASTING_MODS}
    # If either side has no contrasting modifiers, or one is a subset of the other -> same entity!
    if not c_words or not e_words or c_words.issubset(e_words) or e_words.issubset(c_words):
        return True
    return False


def extract_noun_chunks(
    cleaned_text: str,
    boilerplate_nouns: Sequence[str] = (),
) -> List[NounSpan]:
    """Extract candidate foreground entity noun phrases with exact character spans and role priority."""
    boilerplate = {b.lower() for b in boilerplate_nouns}
    nlp = _get_spacy_nlp()
    spans: List[NounSpan] = []

    if nlp is not None:
        doc = nlp(cleaned_text)
        for chunk in doc.noun_chunks:
            toks = [t for t in chunk if t.pos_ not in ("DET", "PRON")]
            if not toks:
                continue
            head_lower = chunk.root.lemma_.lower()
            if chunk.root.pos_ == "PRON" or head_lower in boilerplate:
                continue
            start_char = toks[0].idx
            end_char = toks[-1].idx + len(toks[-1].text)
            phrase = cleaned_text[start_char:end_char].strip()
            if phrase and len(phrase) >= 2:
                num_vals = chunk.root.morph.get("Number")
                num_str = num_vals[0] if num_vals else ("Plur" if chunk.root.tag_ in ("NNS", "NNPS") else "Sing")
                dep = chunk.root.dep_
                if dep in ("nsubj", "nsubjpass"):
                    rprio = 1.0
                elif dep == "pobj":
                    prep_low = chunk.root.head.lemma_.lower()
                    if prep_low == "by":
                        rprio = 1.0
                    elif prep_low in _ACCESSORY_PREPS:
                        rprio = 0.60
                    elif prep_low in _LOCATIVE_OR_PARTITIVE_PREPS:
                        rprio = 0.25
                    else:
                        rprio = 0.70
                elif dep in ("dobj", "attr", "conj"):
                    rprio = 0.85
                else:
                    rprio = 0.65
                spans.append(NounSpan(
                    text=phrase,
                    head=head_lower,
                    start_char=start_char,
                    end_char=end_char,
                    number=num_str,
                    gender_hint=infer_gender_hint(head_lower),
                    role_priority=rprio,
                ))
        if spans:
            return _deduplicate_spans(spans)

    # Deterministic punctuation-aware English fallback when spaCy en_core_web_sm is unavailable.
    # Never crosses sentence/clause punctuation (. ! ? ; :) or finite verbs/participles/adverbs.
    stopwords = _DETERMINERS | _PRONOUN_COREREF_TRIGGERS | _LOCATIVE_OR_PARTITIVE_PREPS | _ACCESSORY_PREPS | {
        "and", "or", "but", "who", "which", "that", "while", "when", "where",
        "how", "what", "why", "whose", "whom",
        "then", "now", "not", "after", "before", "only", "still", "very", "also",
        "as", "by", "for", "to", "both", "all", "each", "than", "so", "just",
    }
    # Tokenize keeping punctuation so sentence and clause boundaries are strictly respected
    tok_matches = list(re.finditer(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*|[.!?;:,]", cleaned_text))
    i = 0
    while i < len(tok_matches):
        tok_raw = tok_matches[i].group(0)
        tok_low = tok_raw.lower()
        if tok_low in _DETERMINERS:
            # Determine grammatical role from immediately preceding token
            prev_tok = tok_matches[i - 1].group(0) if i > 0 else None
            at_sent_start = (prev_tok is None) or (prev_tok in ".!?;:")
            rprio = _role_priority_from_prev(None if at_sent_start else prev_tok, at_sent_start)

            j = i + 1
            kept: List[re.Match] = []
            while j < len(tok_matches) and len(kept) < 4:
                nxt_m = tok_matches[j]
                nxt_raw = nxt_m.group(0)
                nxt_l = nxt_raw.lower()
                # Hard stop on sentence-ending punctuation
                if nxt_raw in ".!?;:":
                    break
                # Allow comma ONLY inside coordinate adjectives ("small, curious child"), never before verbs/stops
                if nxt_raw == ",":
                    if not kept or (j + 1) >= len(tok_matches):
                        break
                    after_c = tok_matches[j + 1].group(0).lower()
                    if after_c in ".!?;:," or after_c in stopwords or _is_verb_or_adverb_stop(after_c, has_collected_noun=True):
                        break
                    # Don't allow a comma after a possessive ("artist's guidance, adds")
                    if any("'" in m.group(0) for m in kept):
                        break
                    j += 1
                    continue
                if nxt_l in stopwords:
                    break
                nxt_after = tok_matches[j + 1].group(0).lower() if (j + 1) < len(tok_matches) else None
                has_real_noun = any(
                    (m.group(0).lower() not in _BARE_ADJ_NOT_NOUN)
                    and (not (m.group(0).lower().endswith("ly") and len(m.group(0)) > 4 and m.group(0).lower() not in _ADJECTIVE_LY_WHITELIST))
                    and (not (m.group(0).lower().endswith(("ing", "ed")) and len(m.group(0)) > 4))
                    for m in kept
                )
                if _is_verb_or_adverb_stop(nxt_l, has_collected_noun=has_real_noun, next_word_low=nxt_after):
                    break
                # Stop after possessive noun phrase if next token is a clause break or verb
                if kept and kept[-1].group(0).endswith("'s"):
                    kept.append(nxt_m)
                    j += 1
                    break
                kept.append(nxt_m)
                j += 1

            # Strip trailing possessive-only or trailing verb/adjective debris
            while kept and (kept[-1].group(0).lower() in _COMMON_VERBS_AND_PARTICIPLES or kept[-1].group(0).endswith("'s")):
                kept.pop()

            if kept:
                # Trim leading adverb modifiers ("newly", "slowly") so phrase starts cleanly on adj/noun
                while len(kept) > 1 and kept[0].group(0).lower().endswith("ly") and len(kept[0].group(0)) > 4 and kept[0].group(0).lower() not in _ADJECTIVE_LY_WHITELIST:
                    kept.pop(0)
                raw_head = kept[-1].group(0).lower()
                if raw_head.endswith("ies") and len(raw_head) > 4:
                    head_low = raw_head[:-3] + "y"
                elif raw_head.endswith("s") and not raw_head.endswith(("ss", "us", "is")) and len(raw_head) > 3:
                    head_low = raw_head[:-1]
                else:
                    head_low = raw_head
                if head_low not in boilerplate and raw_head not in boilerplate and raw_head not in _BARE_ADJ_NOT_NOUN and len(head_low) >= 2:
                    sc = kept[0].start()
                    ec = kept[-1].end()
                    num_str = "Plur" if (raw_head.endswith("s") and not raw_head.endswith(("ss", "us", "is")) and len(raw_head) > 3) else "Sing"
                    spans.append(NounSpan(
                        text=cleaned_text[sc:ec].strip(" ,"),
                        head=head_low,
                        start_char=sc,
                        end_char=ec,
                        number=num_str,
                        gender_hint=infer_gender_hint(head_low),
                        role_priority=rprio,
                    ))
                i = j
                continue
        i += 1

    # Determiner-free fallback (e.g. "Candle burns and melts", "Yellow butter melts on hot toast",
    # "Rain begins streaking the wide window", "Basketball through hoop"): extract leading content NP.
    if not spans:
        k = 0
        while k < len(tok_matches):
            t_raw = tok_matches[k].group(0)
            t_low = t_raw.lower()
            if t_raw in ".!?;:," or t_low in stopwords or _is_verb_or_adverb_stop(t_low, has_collected_noun=False):
                k += 1
                continue
            if t_low.endswith("ly") and len(t_low) > 4 and t_low not in _ADJECTIVE_LY_WHITELIST:
                k += 1
                continue
            kept_fb: List[re.Match] = [tok_matches[k]]
            m_idx = k + 1
            while m_idx < len(tok_matches) and len(kept_fb) < 3:
                nr = tok_matches[m_idx].group(0)
                nl = nr.lower()
                if nr in ".!?;:," or nl in stopwords:
                    break
                na = tok_matches[m_idx + 1].group(0).lower() if (m_idx + 1) < len(tok_matches) else None
                has_rn = any(
                    (mm.group(0).lower() not in _BARE_ADJ_NOT_NOUN)
                    and (not (mm.group(0).lower().endswith(("ing", "ed")) and len(mm.group(0)) > 4))
                    for mm in kept_fb
                )
                if _is_verb_or_adverb_stop(nl, has_collected_noun=has_rn, next_word_low=na):
                    break
                kept_fb.append(tok_matches[m_idx])
                m_idx += 1
            while kept_fb and (kept_fb[-1].group(0).lower() in _COMMON_VERBS_AND_PARTICIPLES or kept_fb[-1].group(0).endswith("'s")):
                kept_fb.pop()
            if kept_fb:
                rh = kept_fb[-1].group(0).lower()
                hl = (rh[:-3] + "y") if (rh.endswith("ies") and len(rh) > 4) else ((rh[:-1]) if (rh.endswith("s") and not rh.endswith(("ss", "us", "is")) and len(rh) > 3) else rh)
                if hl not in boilerplate and rh not in boilerplate and rh not in _BARE_ADJ_NOT_NOUN and len(hl) >= 2:
                    spans.append(NounSpan(
                        text=cleaned_text[kept_fb[0].start() : kept_fb[-1].end()].strip(" ,"),
                        head=hl,
                        start_char=kept_fb[0].start(),
                        end_char=kept_fb[-1].end(),
                        number="Plur" if (rh.endswith("s") and not rh.endswith(("ss", "us", "is")) and len(rh) > 3) else "Sing",
                        gender_hint=infer_gender_hint(hl),
                        role_priority=1.0,
                    ))
                    break
            k = m_idx
    # Ultimate safety fallback for pure scene/minimal prompts (e.g. "In a still frame, courtyard", "an orange"):
    # allow the last non-stopword content word even if in boilerplate/color-noun list so 0-entity crashes never occur.
    if not spans:
        for tm in reversed(tok_matches):
            tr = tm.group(0)
            tl = tr.lower()
            if tr in ".!?;:," or tl in stopwords or tl in _COMMON_VERBS_AND_PARTICIPLES or len(tl) < 2:
                continue
            spans.append(NounSpan(
                text=tr,
                head=tl,
                start_char=tm.start(),
                end_char=tm.end(),
                number="Sing",
                gender_hint=infer_gender_hint(tl),
                role_priority=1.0,
            ))
            break
    return _deduplicate_spans(spans)


def _deduplicate_spans(spans: List[NounSpan]) -> List[NounSpan]:
    best_by_key: Dict[str, NounSpan] = {}
    order: List[str] = []
    for sp in spans:
        key = sp.text.lower()
        if key not in best_by_key:
            best_by_key[key] = sp
            order.append(key)
        elif sp.role_priority > best_by_key[key].role_priority:
            best_by_key[key] = sp
    return [best_by_key[k] for k in order]


def _reconstruct_slow_offsets(cleaned_text: str, tokens: Sequence[str]) -> List[Tuple[int, int]]:
    """Map slow SentencePiece tokens back to character spans in `cleaned_text`."""
    offsets: List[Tuple[int, int]] = []
    cursor = 0
    n = len(cleaned_text)
    for tok in tokens:
        if tok in ("</s>", "<pad>", "<unk>", "<s>"):
            offsets.append((0, 0))
            continue
        piece = tok.replace("\u2581", " ").strip()
        if not piece:
            offsets.append((0, 0))
            continue
        # Advance past whitespace if token began a word
        while cursor < n and cleaned_text[cursor].isspace():
            cursor += 1
        pos = cleaned_text.find(piece, cursor)
        if pos == -1:
            offsets.append((0, 0))
        else:
            offsets.append((pos, pos + len(piece)))
            cursor = pos + len(piece)
    return offsets


def align_spans_to_umt5_tokens(
    cleaned_text: str,
    spans: Sequence[NounSpan],
    tokenizer_wrapper,
    max_length: int = 512,
) -> Dict[str, List[int]]:
    """Map character spans of noun phrases to exact 0-based valid umT5 token indices."""
    hf_tok = getattr(tokenizer_wrapper, "tokenizer", tokenizer_wrapper)
    offsets: Optional[List[Tuple[int, int]]] = None

    if getattr(hf_tok, "is_fast", False):
        try:
            enc = hf_tok(
                [cleaned_text],
                return_offsets_mapping=True,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
            )
            offsets = list(enc["offset_mapping"][0])
        except (NotImplementedError, KeyError, TypeError):
            offsets = None

    if offsets is None:
        enc = hf_tok(
            [cleaned_text],
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
        ids = enc["input_ids"][0]
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        toks = hf_tok.convert_ids_to_tokens(ids)
        offsets = _reconstruct_slow_offsets(cleaned_text, toks)

    result: Dict[str, List[int]] = {}
    for sp in spans:
        matched = []
        for idx, (ts, te) in enumerate(offsets):
            if ts == 0 and te == 0:
                continue  # skip special tokens such as </s> / <pad>
            if te > sp.start_char and ts < sp.end_char:
                matched.append(idx)
        if matched:
            result[sp.text] = matched
    return result


def compute_token_birth_weights(
    embeds_cur: torch.Tensor,
    valid_len_cur: int,
    history_embeds_list: Sequence[Tuple[torch.Tensor, int]],
    w_lo: float = 0.15,
    w_hi: float = 0.65,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute clipped novelty birth weight w_birth in [0, 1] for tokens 0..valid_len_cur-1."""
    cur = F.normalize(embeds_cur[:valid_len_cur].float(), dim=-1)
    if not history_embeds_list:
        return torch.ones(valid_len_cur, device=cur.device, dtype=torch.float32)

    max_sim = torch.full((valid_len_cur,), -1.0, device=cur.device, dtype=torch.float32)
    for hist_emb, hist_len in history_embeds_list:
        if hist_len <= 0:
            continue
        hist = F.normalize(hist_emb[:hist_len].to(device=cur.device, dtype=torch.float32), dim=-1)
        sim = torch.matmul(cur, hist.transpose(0, 1)).max(dim=-1).values
        max_sim = torch.maximum(max_sim, sim)

    raw_novelty = 1.0 - max_sim
    return torch.clamp((raw_novelty - w_lo) / (w_hi - w_lo + eps), 0.0, 1.0)


def compute_entity_lexical_persistence(
    entity_token_embeds: torch.Tensor,
    cur_embeds_valid: torch.Tensor,
    w_lo: float = 0.15,
    w_hi: float = 0.65,
    eps: float = 1e-6,
) -> float:
    """Mean normalized lexical similarity Omega_lex(e, P_m) over |e| originating tokens."""
    if entity_token_embeds.numel() == 0 or cur_embeds_valid.numel() == 0:
        return 0.0
    e_norm = F.normalize(entity_token_embeds.float(), dim=-1)
    c_norm = F.normalize(cur_embeds_valid.to(device=e_norm.device, dtype=torch.float32), dim=-1)
    sim = torch.matmul(e_norm, c_norm.transpose(0, 1)).max(dim=-1).values
    shared = torch.clamp((sim - w_lo) / (w_hi - w_lo + eps), 0.0, 1.0)
    return float(shared.mean().item())


def detect_coreference_and_presence(
    entity_name: str,
    entity_head: str,
    prompt_text: str,
    prev_was_active: bool,
    enable_coref: bool = True,
    enable_shot_filter: bool = True,
    w_coref: float = 0.85,
) -> Tuple[float, bool]:
    """Return `(omega_coref, shot_presence_allowed)` for a single entity (head match + shot filter)."""
    low_prompt = prompt_text.lower()
    head_low = entity_head.lower()

    omega_coref = 0.0
    if enable_coref:
        if re.search(rf"\b{re.escape(head_low)}s?\b", low_prompt):
            omega_coref = w_coref
        elif prev_was_active and any(trig in low_prompt for trig in _GROUP_COREF_TRIGGERS):
            omega_coref = w_coref

    shot_allowed = True
    if enable_shot_filter:
        for pat in _MENTAL_OR_OFFSCREEN_PATTERNS:
            for m in re.finditer(pat, low_prompt):
                window = low_prompt[m.start():min(len(low_prompt), m.end() + 45)]
                if head_low in window or entity_name.lower() in window:
                    shot_allowed = False
                    break
            if not shot_allowed:
                break

    return omega_coref, shot_allowed


def resolve_entity_specific_coreference(
    entities_info: Sequence[Dict[str, object]],
    prompt_text: str,
    enable_coref: bool = True,
    enable_shot_filter: bool = True,
    w_coref: float = 0.85,
) -> Dict[int, Tuple[float, bool]]:
    """Entity-specific calibrated coreference & shot-presence filter (v2 spec Section 4.5).

    Rules:
    - Head noun match -> `w_coref`.
    - Singular pronouns (`he/him/his`, `she/her`, `it`) each resolve to AT MOST ONE
      entity: the most recently active entity whose `number` and `gender_hint` match.
    - Plural pronouns (`they/them/their`) match entities active in segment `P_{m-1}`.
    - Explicit group/reunion triggers (`the couple`, `the pair`, `both of them`,
      `reunite`, `together`, ...) match `prev_active` entities AND reactivate the
      most recent dormant entities when fewer than 2 entities were `prev_active`.
    - Shared-head disambiguation: when multiple entities share a head noun (e.g.
      `woman in red` vs `woman in blue`) and the prompt matches one entity's
      distinctive modifiers, only the matching entity receives `w_coref`.
    """
    low_prompt = prompt_text.lower()
    words = set(re.findall(r"[a-z]+", low_prompt))
    has_masc_pron = any(w in words for w in ("he", "him", "his", "himself"))
    has_fem_pron = any(w in words for w in ("she", "her", "hers", "herself"))
    has_it_pron = any(w in words for w in ("it", "its", "itself"))
    has_reentry_group_trig = any(trig in low_prompt for trig in _DORMANT_REENTRY_GROUP_TRIGGERS)
    has_prev_group_trig = any(trig in low_prompt for trig in _GROUP_COREF_TRIGGERS) or any(
        w in words for w in ("they", "them", "their", "theirs", "themselves")
    )

    # Sort descending by recency (last_active_segment, prev_was_active, eid)
    ordered = sorted(
        entities_info,
        key=lambda x: (int(x["last_active_segment"]), bool(x["prev_was_active"]), int(x["entity_id"])),
        reverse=True,
    )

    # Assign each singular pronoun to at most ONE matching entity
    pronoun_winners = set()
    if enable_coref:
        if has_masc_pron:
            for e in ordered:
                if e.get("number", "Sing") == "Sing" and e.get("gender_hint", "unk") in ("masc", "unk"):
                    pronoun_winners.add(int(e["entity_id"]))
                    break
        if has_fem_pron:
            for e in ordered:
                if e.get("number", "Sing") == "Sing" and e.get("gender_hint", "unk") in ("fem", "unk"):
                    pronoun_winners.add(int(e["entity_id"]))
                    break
        if has_it_pron:
            for e in ordered:
                if e.get("number", "Sing") == "Sing" and e.get("gender_hint", "unk") == "unk":
                    pronoun_winners.add(int(e["entity_id"]))
                    break

    # Precompute explicitly head-matched entities and shared-head modifier disambiguation
    _mod_ignore = _DETERMINERS | {"in", "with", "of", "on", "at", "by", "wearing", "holding", "and", "or", "a", "an"}
    head_groups: Dict[str, List[Tuple[int, set]]] = {}
    for e in entities_info:
        eid = int(e["entity_id"])
        hl = str(e["head"]).lower()
        name_words = set(re.findall(r"[a-z]+", str(e["name"]).lower()))
        mods = {w for w in name_words if w != hl and w not in _mod_ignore}
        head_groups.setdefault(hl, []).append((eid, mods))

    # For any head noun mentioned in the prompt, if at least one entity in its group
    # has non-empty modifiers that ALL appear in `words`, restrict head matches to those
    # and mark the non-matching same-head siblings as excluded (`excluded_siblings`).
    specific_head_winners: Dict[str, set] = {}
    excluded_siblings: set = set()
    explicitly_named_eids: set = set()
    for hl, members in head_groups.items():
        if re.search(rf"\b{re.escape(hl)}s?\b", low_prompt):
            if len(members) > 1:
                matched_ids = {eid for eid, mods in members if mods and mods.issubset(words)}
                if matched_ids:
                    specific_head_winners[hl] = matched_ids
                    explicitly_named_eids.update(matched_ids)
                    for eid, _ in members:
                        if eid not in matched_ids:
                            excluded_siblings.add(eid)
                    continue
            for eid, _ in members:
                explicitly_named_eids.add(eid)

    # Explicit cast-reentry triggers ("the couple", "the pair", "both of them", "reunite", ...)
    # wake dormant entities (excluding already explicitly-named individuals like "the child" in
    # "The child joins the couple"). Broad contextual phrases ("together", "they", ...) stay
    # strictly scoped to `prev_active` so they cannot wake unrelated dormant characters.
    group_reentry_winners = set()
    if enable_coref and has_reentry_group_trig:
        prev_active_eids = [int(e["entity_id"]) for e in ordered if bool(e["prev_was_active"])]
        unnamed_prev = [eid for eid in prev_active_eids if eid not in explicitly_named_eids]
        need_pair = any(k in low_prompt for k in ("couple", "pair", "both"))
        need_trio = "all three" in low_prompt
        if need_pair:
            target_group_size = 2
        elif need_trio:
            target_group_size = 3
        else:
            target_group_size = len(ordered)
        is_bounded_group = need_pair or need_trio
        if is_bounded_group:
            # Cap previously active unnamed members to target_group_size as well
            group_reentry_winners.update(unnamed_prev[:target_group_size])
        else:
            group_reentry_winners.update(prev_active_eids)
        if len(unnamed_prev) < target_group_size:
            added_dormant = 0
            needed_dormant = target_group_size - len(unnamed_prev)
            for e in ordered:
                eid = int(e["entity_id"])
                if eid in group_reentry_winners or eid in explicitly_named_eids or eid in excluded_siblings:
                    continue
                group_reentry_winners.add(eid)
                added_dormant += 1
                if is_bounded_group and added_dormant >= needed_dormant:
                    break

    results: Dict[int, Tuple[float, bool]] = {}
    for e in entities_info:
        eid = int(e["entity_id"])
        name = str(e["name"])
        head = str(e["head"])
        prev_active = bool(e["prev_was_active"])
        head_low = head.lower()

        omega = 0.0
        if enable_coref and eid not in excluded_siblings:
            if re.search(rf"\b{re.escape(head_low)}s?\b", low_prompt):
                if head_low in specific_head_winners:
                    if eid in specific_head_winners[head_low]:
                        omega = w_coref
                else:
                    omega = w_coref
            elif eid in pronoun_winners:
                omega = w_coref
            elif eid in group_reentry_winners:
                omega = w_coref
            elif has_prev_group_trig and not has_reentry_group_trig and prev_active:
                omega = w_coref

        shot_allowed = eid not in excluded_siblings
        if enable_shot_filter:
            for pat in _MENTAL_OR_OFFSCREEN_PATTERNS:
                for m in re.finditer(pat, low_prompt):
                    window = low_prompt[m.start():min(len(low_prompt), m.end() + 45)]
                    if head_low in window or name.lower() in window:
                        shot_allowed = False
                        break
                if not shot_allowed:
                    break

        results[eid] = (omega, shot_allowed)
    return results


def allocate_bounded_quotas(
    shot_entity_ids: Sequence[int],
    relevance_scores: Dict[int, float],
    last_active_segment: Dict[int, int],
    b_ent: int,
    m_min: int,
    m_max: int,
    eps: float = 1e-6,
    entity_max_tokens: Optional[Dict[int, int]] = None,
    max_entities: Optional[int] = None,
) -> Tuple[Dict[int, int], List[int]]:
    """Bounded iso-attention-budget quota allocator strictly over shot-present entities (Section 4.5).

    Clamps each entity to `[m_min, min(m_max, m_e_mask)]` so unused budget returns to `K_local`.
    """
    if not shot_entity_ids or b_ent < m_min:
        return {}, list(shot_entity_ids)

    total_rel = sum(max(0.0, relevance_scores.get(eid, 0.0)) for eid in shot_entity_ids)
    if total_rel <= eps:
        return {}, list(shot_entity_ids)

    ranked = sorted(
        shot_entity_ids,
        key=lambda eid: (relevance_scores.get(eid, 0.0), last_active_segment.get(eid, -1)),
        reverse=True,
    )

    max_keep = max(1, b_ent // m_min)
    if max_entities is not None and max_entities > 0:
        max_keep = min(max_keep, int(max_entities))
    kept = ranked[:max_keep]
    demoted = ranked[max_keep:]

    caps: Dict[int, int] = {
        eid: min(m_max, int(entity_max_tokens[eid])) if (entity_max_tokens and eid in entity_max_tokens) else m_max
        for eid in kept
    }
    alloc: Dict[int, int] = {eid: min(m_min, caps[eid]) for eid in kept}
    b_rem = b_ent - sum(alloc.values())

    # Distribute remaining budget proportionally with per-entity adaptive cap `min(m_max, m_e_mask)`
    unclamped = [eid for eid in kept if alloc[eid] < caps[eid]]
    while b_rem > 0 and unclamped:
        rel_sum = sum(max(0.0, relevance_scores.get(eid, 0.0)) for eid in unclamped)
        if rel_sum <= eps:
            share_each = b_rem // len(unclamped)
            if share_each == 0:
                break
            progressed = False
            next_unclamped = []
            for eid in unclamped:
                headroom = caps[eid] - alloc[eid]
                add = min(headroom, share_each)
                if add > 0:
                    alloc[eid] += add
                    b_rem -= add
                    progressed = True
                if alloc[eid] < caps[eid]:
                    next_unclamped.append(eid)
            unclamped = next_unclamped
            if not progressed:
                break
            continue

        distributed = 0
        next_unclamped = []
        for eid in unclamped:
            headroom = caps[eid] - alloc[eid]
            if headroom <= 0:
                continue
            prop = int(b_rem * (max(0.0, relevance_scores.get(eid, 0.0)) / (rel_sum + eps)))
            add = min(headroom, prop)
            alloc[eid] += add
            distributed += add
            if alloc[eid] < caps[eid]:
                next_unclamped.append(eid)

        b_rem -= distributed
        if distributed == 0:
            for eid in list(next_unclamped):
                if b_rem <= 0:
                    break
                if alloc[eid] < caps[eid]:
                    alloc[eid] += 1
                    b_rem -= 1
            break
        unclamped = next_unclamped

    return alloc, demoted

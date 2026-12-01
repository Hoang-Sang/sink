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
_GROUP_COREF_TRIGGERS = (
    "the couple", "the pair", "both of them", "all three", "together",
    "everyone", "each other", "reunite", "reunites", "reunited",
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


@dataclass
class NounSpan:
    text: str
    head: str
    start_char: int
    end_char: int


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


def extract_noun_chunks(
    cleaned_text: str,
    boilerplate_nouns: Sequence[str] = (),
) -> List[NounSpan]:
    """Extract candidate foreground entity noun phrases with exact character spans."""
    boilerplate = {b.lower() for b in boilerplate_nouns}
    nlp = _get_spacy_nlp()
    spans: List[NounSpan] = []

    if nlp is not None:
        doc = nlp(cleaned_text)
        for chunk in doc.noun_chunks:
            # Trim leading determiner/pronoun tokens so coreference/matching focuses on entity head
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
                spans.append(NounSpan(text=phrase, head=head_lower, start_char=start_char, end_char=end_char))
        if spans:
            return _deduplicate_spans(spans)

    # Deterministic lightweight fallback when spaCy en_core_web_sm is unavailable
    # Looks for "(det) + 0..3 modifiers + noun head" sequences split around prepositions/verbs.
    stopwords = _DETERMINERS | _PRONOUN_COREREF_TRIGGERS | {
        "in", "on", "at", "by", "with", "from", "to", "into", "onto", "of", "for",
        "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "as", "next", "near", "over", "under", "through",
        "beside", "behind", "across", "along", "around", "toward", "towards",
        "who", "which", "that", "while", "when", "where", "then", "now", "not",
        "after", "before", "only", "still", "very", "also", "against", "between",
    }
    verb_like = {
        "plays", "playing", "dances", "walks", "walking", "sings", "singing",
        "sits", "sitting", "stands", "standing", "looks", "looking", "smiles",
        "joins", "joining", "enters", "entering", "kneading", "contemplating", "adjusting",
        "studying", "studies", "pets", "petting", "strokes", "stroking", "sips", "sipping",
        "checkmates", "laughs", "shakes", "holds", "holding", "watching", "watches",
        "peering", "scoops", "move", "moves", "moving", "hovers", "hovering",
    }
    matches = list(re.finditer(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*", cleaned_text))
    i = 0
    while i < len(matches):
        w_raw = matches[i].group(0)
        w_low = w_raw.lower()
        if w_low in _DETERMINERS:
            j = i + 1
            kept = []
            while j < len(matches) and len(kept) < 4:
                nxt = matches[j].group(0)
                nxt_l = nxt.lower()
                if nxt_l in stopwords or nxt_l in verb_like:
                    break
                kept.append(matches[j])
                j += 1
            if kept:
                head_low = kept[-1].group(0).lower().rstrip("s") or kept[-1].group(0).lower()
                if head_low not in boilerplate and kept[-1].group(0).lower() not in boilerplate:
                    sc = kept[0].start()
                    ec = kept[-1].end()
                    spans.append(NounSpan(
                        text=cleaned_text[sc:ec],
                        head=head_low,
                        start_char=sc,
                        end_char=ec,
                    ))
                i = j
                continue
        i += 1
    return _deduplicate_spans(spans)


def _deduplicate_spans(spans: List[NounSpan]) -> List[NounSpan]:
    seen = set()
    out = []
    for sp in spans:
        key = sp.text.lower()
        if key not in seen:
            seen.add(key)
            out.append(sp)
    return out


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
    """Return `(omega_coref, shot_presence_allowed)` for candidate entity in `prompt_text`."""
    low_prompt = prompt_text.lower()
    head_low = entity_head.lower()
    words = set(re.findall(r"[a-z]+", low_prompt))

    omega_coref = 0.0
    if enable_coref:
        # Exact head or phrase match gives calibrated non-dominant boost if embeddings diverge slightly
        if re.search(rf"\b{re.escape(head_low)}s?\b", low_prompt):
            omega_coref = w_coref
        elif prev_was_active and any(w in words for w in ("she", "her", "he", "him", "his")):
            omega_coref = w_coref
        elif any(trig in low_prompt for trig in _GROUP_COREF_TRIGGERS) or ("they" in words or "them" in words):
            omega_coref = w_coref

    shot_allowed = True
    if enable_shot_filter:
        # Check whether the entity's mention is scoped inside an off-screen/mental clause
        for pat in _MENTAL_OR_OFFSCREEN_PATTERNS:
            for m in re.finditer(pat, low_prompt):
                window = low_prompt[m.start():min(len(low_prompt), m.end() + 45)]
                if head_low in window or entity_name.lower() in window:
                    shot_allowed = False
                    break
            if not shot_allowed:
                break

    return omega_coref, shot_allowed


def allocate_bounded_quotas(
    shot_entity_ids: Sequence[int],
    relevance_scores: Dict[int, float],
    last_active_segment: Dict[int, int],
    b_ent: int,
    m_min: int,
    m_max: int,
    eps: float = 1e-6,
) -> Tuple[Dict[int, int], List[int]]:
    """Bounded iso-budget quota allocator strictly over shot-present entities (Section 3.5).

    Returns:
        `(allocations, demoted_ids)` where `sum(allocations.values()) <= b_ent`.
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
    kept = ranked[:max_keep]
    demoted = ranked[max_keep:]

    alloc: Dict[int, int] = {eid: m_min for eid in kept}
    b_rem = b_ent - len(kept) * m_min

    # Distribute remaining budget proportionally with clamping and leftover redistribution
    unclamped = list(kept)
    while b_rem > 0 and unclamped:
        rel_sum = sum(max(0.0, relevance_scores.get(eid, 0.0)) for eid in unclamped)
        if rel_sum <= eps:
            share_each = b_rem // len(unclamped)
            if share_each == 0:
                break
            progressed = False
            next_unclamped = []
            for eid in unclamped:
                headroom = m_max - alloc[eid]
                add = min(headroom, share_each)
                if add > 0:
                    alloc[eid] += add
                    b_rem -= add
                    progressed = True
                if alloc[eid] < m_max:
                    next_unclamped.append(eid)
            unclamped = next_unclamped
            if not progressed:
                break
            continue

        distributed = 0
        next_unclamped = []
        for eid in unclamped:
            headroom = m_max - alloc[eid]
            if headroom <= 0:
                continue
            prop = int(b_rem * (max(0.0, relevance_scores.get(eid, 0.0)) / (rel_sum + eps)))
            add = min(headroom, prop)
            alloc[eid] += add
            distributed += add
            if alloc[eid] < m_max:
                next_unclamped.append(eid)

        b_rem -= distributed
        if distributed == 0:
            # Give residual single tokens in relevance order without exceeding m_max
            for eid in list(next_unclamped):
                if b_rem <= 0:
                    break
                if alloc[eid] < m_max:
                    alloc[eid] += 1
                    b_rem -= 1
            break
        unclamped = next_unclamped

    return alloc, demoted

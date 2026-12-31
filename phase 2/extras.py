"""Optional advanced track: Arabic queries, diversity re-ranking and session personalization."""
import re

import numpy as np

from engine import min_max

# ---------- 1. Arabic queries: translated with a small dictionary of the field ----------
ARABIC_TERMS = {
    "الترجمة الآلية": "machine translation", "ترجمة آلية": "machine translation",
    "الإجابة على الأسئلة": "question answering", "الإجابة عن الأسئلة": "question answering",
    "تحليل المشاعر": "sentiment analysis", "تلخيص النصوص": "text summarization",
    "أنظمة الحوار": "dialogue systems", "نظام حوار": "dialogue system",
    "نماذج اللغة الكبيرة": "large language models", "النماذج اللغوية الكبيرة": "large language models",
    "نماذج اللغة": "language models", "الرسم البياني المعرفي": "knowledge graph",
    "الرسوم البيانية المعرفية": "knowledge graph", "الصحة النفسية": "mental health",
    "الدعم العاطفي": "emotional support", "التعرف على الكلام": "speech recognition",
    "متعدد اللغات": "multilingual", "متعددة الوسائط": "multimodal", "متعدد الوسائط": "multimodal",
    "قليلة الموارد": "low resource", "منخفضة الموارد": "low resource",
    "اللغة الطبيعية": "natural language", "روبوت محادثة": "chatbot", "روبوتات المحادثة": "chatbot",
    "ترجمة": "translation", "تلخيص": "summarization", "حوار": "dialogue", "محادثة": "conversation",
    "محادثات": "conversation", "اجتماعات": "meeting", "اجتماع": "meeting", "أسئلة": "questions",
    "سؤال": "question", "إجابة": "answer", "لغات": "languages", "لغة": "language", "نماذج": "models",
    "نموذج": "model", "بيانات": "data", "تقييم": "evaluation", "جودة": "quality", "مقاييس": "metrics",
    "طبية": "medical", "طبي": "medical", "سريرية": "clinical", "نصوص": "text", "نص": "text",
    "صور": "image", "صورة": "image", "رؤية": "vision", "كلام": "speech", "عربية": "arabic",
    "لهجات": "dialects", "مشاعر": "sentiment", "قانونية": "legal", "أخبار": "news",
    "استرجاع": "retrieval", "هلوسة": "hallucination", "معرفة": "knowledge", "توليد": "generation",
    "تحيز": "bias", "استدلال": "reasoning",
}


def has_arabic(text):
    return re.search(r"[\u0600-\u06FF]", text) is not None


def _normal(text):
    # the same word can be written with different alef forms or with vowel marks
    text = re.sub(r"[\u064B-\u0652\u0640]", "", text)
    return re.sub(r"[أإآ]", "ا", text).replace("ى", "ي")


def translate_arabic(query):
    """Longest phrases first, then single words with common prefixes removed."""
    terms = {_normal(k): v for k, v in ARABIC_TERMS.items()}
    words = re.findall(r"[\u0600-\u06FF]+|[A-Za-z0-9]+", _normal(query))
    english, i = [], 0
    while i < len(words):
        for size in (3, 2, 1):
            phrase = " ".join(words[i:i + size])
            options = [phrase] + [phrase[len(p):] for p in ("وال", "بال", "لل", "ال", "و", "ب", "ل")
                                  if phrase.startswith(p)]
            options += ["ال" + phrase[2:]] if phrase.startswith("لل") else []
            match = next((terms[o] for o in options if o in terms), None)
            if match:
                english.append(match)
                i += size
                break
        else:
            if not has_arabic(words[i]):
                english.append(words[i])
            i += 1
    return " ".join(english)


# ---------- 2. Diversity: maximal marginal relevance (MMR) ----------
def diversify(scores, doc_vectors, top=10, pool=30, keep=0.7):
    """Picks papers one by one: high score, but not too similar to those already picked."""
    order = np.argsort(-scores, kind="stable")
    candidates = list(order[:pool])
    relevance = dict(zip(candidates, min_max(scores[candidates])))
    picked = [candidates.pop(0)]
    while candidates and len(picked) < top:
        values = [keep * relevance[c] - (1 - keep) * max(doc_vectors[c] @ doc_vectors[p] for p in picked)
                  for c in candidates]
        picked.append(candidates.pop(int(np.argmax(values))))
    rest = [d for d in order if d not in set(picked)]
    return np.array(picked + rest)


# ---------- 3. Session: earlier queries push the ranking towards the same topic ----------
def personalize(scores, engine, history, weight=0.3):
    if not history:
        return scores
    profile = engine.encode([engine.clean_query(q)[0] for q in history[-3:]]).mean(axis=0)
    return (1 - weight) * min_max(scores) + weight * min_max(engine.doc_embeddings @ profile)

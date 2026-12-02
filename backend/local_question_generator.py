"""Offline, extractive question generation for uploaded study material.

This uses a small pretrained T5 question-generation model stored in this
backend's models/local_qg directory. It never sends document text over the
network. EdNet is intentionally not used here: EdNet contains learner answer
events for knowledge tracing, not source text paired with quiz questions.
"""

import random
import re
from pathlib import Path

MODEL_DIR = Path(__file__).parent / "models" / "local_qg"

_STOP = {
    "about", "after", "again", "also", "among", "because", "before", "being",
    "between", "could", "does", "during", "each", "from", "have", "into",
    "itself", "more", "most", "other", "over", "same", "should", "some",
    "such", "than", "that", "their", "there", "these", "they", "this", "those",
    "through", "under", "using", "very", "what", "when", "where", "which",
    "while", "with", "would", "your", "then", "them", "were", "been", "will",
    "doesn", "must", "only", "within", "without", "based", "from", "into",
    "using", "use", "used", "if", "in", "on", "at", "by", "to", "of",
    "is", "are", "was", "were", "be", "been", "being", "and", "or", "but",
    "the", "a", "an", "this", "that", "these", "those", "it", "its",
}
_SECTION_HEADERS = re.compile(
    r"\b(?:EDUCATION|EXPERIENCE|SKILLS?|PROJECTS?|LANGUAGES?|CERTIFICATIONS?|"
    r"SUMMARY|PROFILE|STRENGTHS|OBJECTIVE)\b", re.IGNORECASE,
)
_ACTION_BOUNDARIES = re.compile(
    r"(?<!Designed and)(?<=\S)\s+(?=(?:Designed and developed|Developed|Designed|Built|"
    r"Implemented|Created|Applied|Performed|Worked on|Responsibilities include))",
    re.IGNORECASE,
)
_RELATION = re.compile(
    r"\b(?:use|using|uses|used|include|includes|included|consists of|means|refers to|"
    r"is defined as|results in|causes)\b", re.IGNORECASE,
)
_NON_ANSWER_CAPS = {
    "education", "experience", "skills", "skill", "projects", "languages",
    "certifications", "summary", "profile", "strengths", "objective", "designed",
    "developed", "built", "implemented", "created", "applied", "performed",
    "worked", "with", "the", "a", "an",
}
_GENERIC_OPTION_TERMS = {
    "answer", "analyst", "data", "information", "material", "notes",
    "tutorial", "guide", "chapter", "section", "example", "introduction",
    "overview", "summary", "conclusion", "unit", "module", "lesson",
    "page", "figure", "table", "theorem", "lemma", "proof", "definition",
    "exercise", "question",
}
_EDGE_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "of", "on", "or", "that", "the", "to", "was", "were",
    "with",
}


def _words(value):
    return [word.casefold() for word in re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", value)]


def _meaningful_words(value):
    return [word for word in _words(value) if len(word) > 2 and word not in _STOP]


def _normalized(value):
    return " ".join(_words(value))


def _is_clean_ocr_token(token):
    """Reject OCR-corrupted tokens such as 'COPieS' or 'lxyl'."""
    letters = re.sub(r"[^A-Za-z]", "", token)
    if len(letters) < 2:
        return False
    # Reject erratic mixed case like 'COPieS' or 'mIxEd' (allow normal TitleCase, UPPER, lower, or short camelCase).
    if re.search(r"[A-Z]{2,}[a-z]+[A-Z]", letters):
        return False
    if not letters.isupper() and not letters.islower():
        if sum(1 for ch in letters[1:] if ch.isupper()) > 1:
            return False
    # Non-acronyms of length >= 3 must contain a standard vowel (filters 'lxyl', 'bcd', etc.).
    if not letters.isupper() and len(letters) >= 3 and not re.search(r"[aeiouAEIOU]", letters):
        return False
    return True


def _is_good_answer(answer, sentence):
    """Reject headings, OCR noise, and fragments that cannot be useful MCQ options."""
    cleaned = re.sub(r"\s+", " ", str(answer or "")).strip(" ,:;.-")
    raw_tokens = cleaned.split()
    if not raw_tokens:
        return False
    # Reject dangling leading/trailing articles or prepositions like 'COPieS Of'.
    if raw_tokens[0].casefold() in _EDGE_STOPWORDS or raw_tokens[-1].casefold() in _EDGE_STOPWORDS:
        return False
    if any(not _is_clean_ocr_token(re.sub(r"[^A-Za-z]", "", tok)) for tok in raw_tokens if re.search(r"[A-Za-z]", tok)):
        return False

    normalized = _normalized(cleaned)
    terms = _meaningful_words(cleaned)
    if not normalized or not terms or normalized in _NON_ANSWER_CAPS:
        return False
    if len(cleaned) < 3 or len(cleaned) > 80 or len(terms) > 8:
        return False
    if all(term in _GENERIC_OPTION_TERMS for term in terms):
        return False
    # Require multi-word meaningful phrases or all-caps acronyms (reject single TitleCase words like 'Menters', 'Positiy', 'Property').
    if len(raw_tokens) == 1 and not raw_tokens[0].isupper():
        return False
    if len(raw_tokens) == 1 and len(raw_tokens[0]) < 2:
        return False
    return normalized in _normalized(sentence)


def _is_good_question(question, answer, context):
    """Keep only well-formed questions that can be answered clearly from their source sentence."""
    question_terms = _meaningful_words(question)
    answer_key = _normalized(answer)
    context_terms = set(_meaningful_words(context))
    question_key = _normalized(question)
    if not question.endswith("?") or not 5 <= len(_words(question)) <= 28:
        return False
    # Reject questions with stray broken single-letter fragments (e.g. 'w l') or OCR noise.
    if re.search(r"\b[b-hj-zB-HJ-Z]\b", question):
        return False
    if any(not _is_clean_ocr_token(tok) for tok in re.findall(r"[A-Za-z]+", question)):
        return False
    # Definition / meaning questions must pair with descriptive answers, not 1-word fragments.
    if re.search(r"\b(?:mean|defined|definition|stand for)\b", question, re.I) and len(_words(answer)) < 2:
        return False
    # Reject vague single-letter variable prompts like 'what does w mean...'.
    if re.search(r"\b(?:does|is)\s+[a-z]\s+(?:mean|represent|equal)\b", question, re.I) and len(_words(answer)) < 3:
        return False
    # A question that repeats its answer gives it away and is usually malformed.
    if answer_key and answer_key in question_key:
        return False
    if len(question_terms) < 2:
        return False
    # Require at least 2 content words from the question to exist in the source sentence.
    return len(set(question_terms) & context_terms) >= 2


def _compatible_distractors(correct, answers):
    """Choose distinct options of a similar grammatical shape without overlapping meanings."""
    correct_terms = set(_meaningful_words(correct))
    correct_words = _words(correct)
    correct_length = len(correct_words)
    correct_is_acronym = correct.isupper()
    candidates = []
    for value in answers:
        key = _normalized(value)
        value_words = _words(value)
        terms = set(_meaningful_words(value))
        if key == _normalized(correct) or not terms:
            continue
        if correct_terms & terms or key in _normalized(correct) or _normalized(correct) in key:
            continue
        # Keep multi-word answers paired with multi-word options, and acronyms with acronyms/terms.
        if (correct_length >= 2 and len(value_words) < 2) or (correct_length == 1 and len(value_words) > 2):
            continue
        if correct_is_acronym != value.isupper() and correct_length == 1:
            continue
        if abs(len(value_words) - correct_length) > 2:
            continue
        candidates.append(value)
    random.shuffle(candidates)
    chosen = []
    for candidate in candidates:
        candidate_terms = set(_meaningful_words(candidate))
        if any(candidate_terms & set(_meaningful_words(other)) for other in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) == 3:
            break
    return chosen


def _clean_sentences(text):
    text = text.replace("\u2022", ". ").replace("\u25aa", ". ")
    text = _SECTION_HEADERS.sub(lambda m: ". " + m.group(0) + ": ", text)
    text = _ACTION_BOUNDARIES.sub(". ", text)
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?;])\s+|\s+[|]\s+", text)
    result, seen = [], set()
    for part in parts:
        part = re.sub(r"^[\s:–—-]+|[\s:–—-]+$", "", part)
        # Skip page furniture, headings, and long unstructured resume blobs.
        words = re.findall(r"[A-Za-z][A-Za-z0-9+#.-]*", part)
        key = part.casefold()
        # Existing questions generally have no answer key in uploaded notes.
        # Rephrasing them as if an arbitrary word were the answer creates
        # misleading quizzes, so only use declarative facts as source passages.
        looks_like_question = part.endswith("?") or re.match(
            r"^(?:who|what|when|where|why|how|which|using\b.+\bhow\b)", part, re.I
        )
        looks_like_answer_choices = len(re.findall(r"(?:^|\s)[A-D][).]\s*", part)) >= 2
        if (7 <= len(words) <= 38 and len(part) <= 260 and key not in seen
                and not looks_like_question and not looks_like_answer_choices):
            result.append(part)
            seen.add(key)
    return result


def _candidate_answers(sentence):
    answers = []
    for match in _RELATION.finditer(sentence):
        tail = sentence[match.end():].strip(" ,:.-")
        # Keep the fact span short; do not turn an entire paragraph into an answer.
        tail = re.split(r"[,;.]|\b(?:for|to|to ensure|and then)\b", tail, maxsplit=1, flags=re.I)[0]
        tail = re.sub(r"\s+", " ", tail).strip()
        tail_words = [word.casefold().strip(".,:;()") for word in tail.split()]
        if (1 <= len(tail_words) <= 8 and len(tail) >= 3
                and any(len(word) > 2 and word not in _STOP for word in tail_words)
                and _is_good_answer(tail, sentence)):
            answers.append(tail)

    # Capitalized names, acronyms, and technical terms are useful answer spans
    # in resumes and study notes. Require at least one informative token.
    for match in re.finditer(r"\b(?:[A-Z][A-Za-z0-9+#.-]*|[A-Z]{2,})(?:\s+(?:and|&)?\s*(?:[A-Z][A-Za-z0-9+#.-]*|[A-Z]{2,}))*", sentence):
        value = match.group(0).strip()
        value_words = [word.casefold().strip(".,:;()") for word in value.split()]
        # Skip single TitleCase words at sentence start (e.g. 'Menters ...') unless all-caps acronym.
        if match.start() == 0 and len(value_words) == 1 and not value.isupper():
            continue
        looks_like_number_or_currency = bool(re.fullmatch(
            r"(?:rs\.?|₹|\$)?\s*\d+(?:\.\d+)?%?", value, re.I
        ))
        if (value.casefold() not in _NON_ANSWER_CAPS and len(value.split()) <= 5
                and all(len(word) > 1 for word in value_words)
                and not (len(value_words) == 1 and value_words[0] in _STOP)
                and not looks_like_number_or_currency
                and _is_good_answer(value, sentence)):
            answers.append(value)

    cleaned, seen = [], set()
    for answer in answers:
        key = answer.casefold()
        tokens = [word.casefold().strip(".,:;()") for word in answer.split()]
        if (key not in seen and key in sentence.casefold()
                and any(len(word) > 2 and word not in _STOP for word in tokens)):
            seen.add(key)
            cleaned.append(answer)
    return cleaned[:8]


class LocalQuestionGenerator:
    def __init__(self):
        if not MODEL_DIR.exists() or not any(MODEL_DIR.iterdir()):
            raise FileNotFoundError(
                f"Local question model is missing. Run {Path(__file__).parent / 'download_local_qg_model.py'} first."
            )
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # The fast tokenizer converts SentencePiece metadata through protobuf;
        # use the native SentencePiece tokenizer for broader Python compatibility.
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(MODEL_DIR), local_files_only=True, use_fast=False
        )
        # Disable meta-device initialization. On some Windows/PyTorch builds the
        # checkpoint remains on meta tensors and .to('cpu') cannot materialize it.
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            str(MODEL_DIR),
            local_files_only=True,
            use_safetensors=True,
            low_cpu_mem_usage=False,
        )
        self.model.to(self.device).eval()

    def _question(self, answer, context):
        import torch

        template = self._template_question(answer, context)
        if template:
            return template

        prompt = f"<answer> {answer} <context> {context}"
        encoded = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=384)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            output = self.model.generate(**encoded, max_new_tokens=40, num_beams=1, do_sample=False)
        question = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if question:
            question = question[0].upper() + question[1:]
        if not question.endswith("?"):
            question = question.rstrip(".! ") + "?"
        if len(question) > 150 or not _is_good_question(question, answer, context):
            return ""
        return question

    @staticmethod
    def _template_question(answer, context):
        """Make dependable questions for explicit statements in the source."""
        match = _RELATION.search(context)
        if not match:
            return ""
        subject = context[:match.start()].strip(" ,:.-")
        relation = match.group(0).casefold()
        after_relation = context[match.end():].lstrip(" ,:")
        answer_key = _normalized(answer)
        after_key = _normalized(after_relation)
        if not subject or not answer_key or not after_key.startswith(answer_key):
            return ""
        remainder = after_relation[len(answer):].strip().rstrip(".")
        subject_words = _words(subject)
        if not (2 <= len(subject_words) <= 10) or len(subject) < 4:
            return ""
        plural_subject = subject.casefold().endswith("s") or " and " in subject.casefold()
        auxiliary = "do" if plural_subject else "does"
        result = ""
        if relation in {"use", "uses", "used"}:
            tail = f" {remainder}" if remainder else ""
            result = f"What {auxiliary} {subject} use{tail}?"
        elif relation == "using":
            tail = f" {remainder}" if remainder else ""
            result = f"What is {subject} using{tail}?"
        elif relation in {"include", "includes", "included", "consists of"}:
            result = f"What {auxiliary} {subject} include?"
        elif relation == "means":
            result = f"What does {subject} mean?"
        elif relation == "refers to":
            result = f"What does {subject} refer to?"
        elif relation == "is defined as":
            result = f"How is {subject} defined?"
        elif relation == "causes":
            result = f"What does {subject} cause?"
        elif relation == "results in":
            result = f"What does {subject} result in?"
        if result and _is_good_question(result, answer, context):
            return result
        return ""

    def generate(self, text, count):
        sentences = _clean_sentences(text[:30000])
        if not sentences:
            return []

        records, seen_questions = [], set()
        candidate_pairs = [
            (sentence, answer)
            for sentence in sentences
            for answer in _candidate_answers(sentence)
        ]
        if not candidate_pairs:
            return []
        all_answers = [answer for _, answer in candidate_pairs]
        answers = list(dict.fromkeys(all_answers))
        random.shuffle(candidate_pairs)
        for sentence, answer in candidate_pairs[:max(count * 3, 10)]:
            if len(_compatible_distractors(answer, answers)) < 3:
                continue
            question = self._question(answer, sentence)
            key = question.casefold()
            if question and key not in seen_questions:
                records.append({"question": question, "answer": answer, "context": sentence})
                seen_questions.add(key)
            if len(records) >= count + 2:
                break
        if not records:
            return []

        # Prefer distinct facts and vary the order between quiz sessions.
        random.shuffle(records)
        questions = []
        for record in records:
            correct = record["answer"]
            distractors = _compatible_distractors(correct, answers)
            options = [correct] + distractors
            if len(options) != 4:
                continue
            random.shuffle(options)
            questions.append({
                "question": record["question"],
                "options": options,
                "correctAnswer": options.index(correct),
                "explanation": f"This answer is supported by the uploaded text: {record['context']}",
            })
            if len(questions) >= count:
                break
        return questions

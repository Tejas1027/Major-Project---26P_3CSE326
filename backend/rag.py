"""Offline lexical RAG retrieval using BM25 over uploaded study materials."""

import math
import re


TOKEN_RE = re.compile(r"[A-Za-z0-9+#.-]{2,}")
STOP_WORDS = {
    'about', 'after', 'again', 'also', 'and', 'are', 'because', 'been', 'being',
    'but', 'can', 'could', 'did', 'does', 'for', 'from', 'had', 'has', 'have',
    'how', 'into', 'its', 'not', 'our', 'out', 'should', 'that', 'the', 'their',
    'them', 'then', 'there', 'these', 'they', 'this', 'those', 'through', 'was',
    'were', 'what', 'when', 'where', 'which', 'while', 'who', 'will', 'with', 'you',
}
QUERY_FILLER_WORDS = {
    'answer', 'ask', 'based', 'brief', 'briefly', 'clarify', 'define', 'describe',
    'detail', 'details', 'doc', 'docs', 'document', 'documents', 'example', 'examples',
    'explain', 'explanation', 'file', 'files', 'give', 'help', 'material', 'materials',
    'meaning', 'note', 'notes', 'pdf', 'please', 'question', 'saved', 'simple',
    'simply', 'step', 'steps', 'stored', 'study', 'summarize', 'summary', 'teach',
    'tell', 'uploaded', 'using', 'write',
}


def _stem_token(word):
    if len(word) > 4 and word.endswith('ies'):
        return word[:-3] + 'y'
    if len(word) > 4 and word.endswith('es') and not word.endswith(('ses', 'xes', 'zes')):
        return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'):
        return word[:-1]
    if len(word) > 5 and word.endswith('ing'):
        return word[:-3]
    if len(word) > 4 and word.endswith('ed'):
        return word[:-2]
    return word


def tokenize(text, drop_filler=False):
    tokens = []
    for word in TOKEN_RE.findall(str(text or '')):
        lowered = word.casefold()
        if lowered in STOP_WORDS:
            continue
        if drop_filler and lowered in QUERY_FILLER_WORDS:
            continue
        tokens.append(_stem_token(lowered))
    return tokens


def _notes_text_parts(notes):
    if not isinstance(notes, dict):
        return []
    parts = [str(notes.get('title') or ''), str(notes.get('summary') or '')]
    for section in notes.get('sections', []):
        if isinstance(section, dict):
            parts.extend([str(section.get('heading') or ''), str(section.get('content') or '')])
            points = section.get('key_points', [])
            if isinstance(points, list):
                parts.extend(str(point) for point in points if point)
    for term in notes.get('key_terms', []):
        if isinstance(term, dict):
            parts.extend([str(term.get('term') or ''), str(term.get('definition') or '')])
    return [part.strip() for part in parts if str(part or '').strip()]


def _append_chunks(chunks, document, text_source, source_type, chunk_words, overlap, max_chunks):
    filename = str(document.get('filename') or 'Study material')
    filename_terms = tokenize(filename, drop_filler=True)
    words = text_source.split()
    if not words:
        return
    step = max(1, chunk_words - overlap)
    for index, start in enumerate(range(0, len(words), step)):
        text = ' '.join(words[start:start + chunk_words]).strip()
        terms = tokenize(text)
        if len(terms) < 2:
            continue
        chunks.append({
            'document_id': str(document.get('_id', '')),
            'filename': filename,
            'source_type': source_type,
            'chunk_index': index,
            'text': text,
            'terms': terms + filename_terms,
        })
        if len(chunks) >= max_chunks:
            return


def build_chunks(documents, chunk_words=180, overlap=35, max_chunks=2500):
    chunks = []
    for document in documents:
        # Index generated study notes first as dedicated high-signal chunks, then raw material.
        notes_parts = _notes_text_parts(document.get('notes'))
        if notes_parts:
            _append_chunks(chunks, document, '\n'.join(notes_parts), 'notes', chunk_words, overlap, max_chunks)
            if len(chunks) >= max_chunks:
                return chunks
        raw_content = str(document.get('content') or '').strip()
        if raw_content:
            _append_chunks(chunks, document, raw_content, 'content', chunk_words, overlap, max_chunks)
            if len(chunks) >= max_chunks:
                return chunks
    return chunks


def retrieve(query, documents, limit=5):
    query_terms = set(tokenize(query, drop_filler=True)) or set(tokenize(query))
    if not query_terms:
        return []
    chunks = build_chunks(documents)
    if not chunks:
        return []

    document_frequency = {}
    for chunk in chunks:
        for term in set(chunk['terms']):
            document_frequency[term] = document_frequency.get(term, 0) + 1
    average_length = sum(len(chunk['terms']) for chunk in chunks) / len(chunks)
    count = len(chunks)
    scored = []
    for chunk in chunks:
        frequencies = {}
        for term in chunk['terms']:
            frequencies[term] = frequencies.get(term, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            doc_freq = document_frequency.get(term, 0)
            inverse_frequency = math.log(1 + (count - doc_freq + 0.5) / (doc_freq + 0.5))
            denominator = frequency + 1.2 * (1 - 0.75 + 0.75 * len(chunk['terms']) / max(average_length, 1))
            score += inverse_frequency * frequency * 2.2 / denominator
        if score > 0:
            # Prefer structured study notes slightly over raw unedited extractions.
            if chunk.get('source_type') == 'notes':
                score *= 1.15
            scored.append((score, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [
        {key: chunk[key] for key in ('document_id', 'filename', 'source_type', 'chunk_index', 'text')} | {'score': round(score, 4)}
        for score, chunk in scored[:limit]
    ]

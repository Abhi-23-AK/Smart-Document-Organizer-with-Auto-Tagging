"""
nlp_utils.py — Natural Language Processing for tag extraction.

Uses spaCy's Named Entity Recognition to extract:
  • Organizations (ORG)
  • Dates (DATE)
  • People / Skills (PERSON, SKILL via pattern matching)
  • Top keywords (by noun-chunk frequency)

Falls back to a simple regex/frequency-based extractor
when spaCy is not installed.
"""
import re
import logging
from collections import Counter

logger = logging.getLogger(__name__)

# Lazy-loaded spaCy model
_nlp = None


def _load_spacy():
    """Load the spaCy English model (once per process)."""
    global _nlp
    if _nlp is not None:
        return _nlp

    try:
        import spacy
        try:
            _nlp = spacy.load('en_core_web_sm')
            logger.info("spaCy en_core_web_sm model loaded.")
        except OSError:
            logger.warning(
                "spaCy model 'en_core_web_sm' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
            _nlp = None
    except ImportError:
        logger.warning("spaCy not installed. NLP tagging will use fallback.")
        _nlp = None

    return _nlp


def extract_tags_spacy(text: str) -> dict:
    """
    Extract structured tags using spaCy NER + noun chunks.

    Returns a dict with keys:
        entities    — list of {text, label} dicts
        keywords    — top-10 meaningful keywords
        skills      — skill-related terms (heuristic)
        dates       — date entities found
        organizations — organization entities found
    """
    nlp = _load_spacy()
    if nlp is None:
        return extract_tags_fallback(text)

    # Process only the first 100,000 chars to avoid memory issues
    doc = nlp(text[:100_000])

    # ── Named Entities ──
    entities = []
    dates = set()
    organizations = set()
    people = set()

    for ent in doc.ents:
        entities.append({'text': ent.text.strip(), 'label': ent.label_})
        if ent.label_ == 'DATE':
            dates.add(ent.text.strip())
        elif ent.label_ == 'ORG':
            organizations.add(ent.text.strip())
        elif ent.label_ == 'PERSON':
            people.add(ent.text.strip())

    # ── Keywords from noun chunks ──
    stop_words = {
        'the', 'a', 'an', 'this', 'that', 'these', 'those',
        'it', 'its', 'is', 'are', 'was', 'were', 'be', 'been',
        'i', 'we', 'you', 'he', 'she', 'they', 'my', 'our',
    }
    noun_chunks = []
    for chunk in doc.noun_chunks:
        cleaned = chunk.text.strip().lower()
        if len(cleaned) > 2 and cleaned not in stop_words:
            noun_chunks.append(cleaned)

    keyword_counts = Counter(noun_chunks)
    top_keywords = [word for word, _ in keyword_counts.most_common(10)]

    # ── Skills heuristic (common tech/professional terms) ──
    skill_patterns = [
        'python', 'java', 'javascript', 'react', 'django', 'sql',
        'machine learning', 'data analysis', 'project management',
        'communication', 'leadership', 'excel', 'word', 'powerpoint',
        'aws', 'azure', 'docker', 'kubernetes', 'git', 'html', 'css',
        'tensorflow', 'pytorch', 'node.js', 'typescript', 'angular',
        'accounting', 'marketing', 'sales', 'finance', 'engineering',
    ]
    text_lower = text.lower()
    skills = [s for s in skill_patterns if s in text_lower]

    return {
        'entities': entities[:20],  # Cap for display
        'keywords': top_keywords,
        'skills': skills,
        'dates': list(dates)[:10],
        'organizations': list(organizations)[:10],
    }


def extract_tags_fallback(text: str) -> dict:
    """
    Fallback tag extraction using regex and word frequency.
    Used when spaCy is unavailable.
    """
    # ── Simple date extraction ──
    date_pattern = r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b'
    dates = list(set(re.findall(date_pattern, text)))[:10]

    # ── Email-like organization domains ──
    email_pattern = r'@([\w.-]+\.\w+)'
    orgs_from_email = list(set(re.findall(email_pattern, text)))[:10]

    # ── Keyword extraction by word frequency ──
    stop_words = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
        'to', 'for', 'of', 'with', 'by', 'from', 'is', 'are',
        'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
        'do', 'does', 'did', 'will', 'would', 'could', 'should',
        'may', 'might', 'shall', 'can', 'this', 'that', 'these',
        'those', 'it', 'its', 'i', 'we', 'you', 'he', 'she', 'they',
        'my', 'our', 'your', 'his', 'her', 'their', 'not', 'no',
        'if', 'then', 'else', 'when', 'where', 'which', 'who',
        'what', 'how', 'all', 'each', 'every', 'both', 'few',
        'more', 'most', 'other', 'some', 'such', 'than', 'too',
        'very', 'just', 'also', 'so', 'as', 'about', 'up', 'out',
    }

    words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    filtered = [w for w in words if w not in stop_words]
    word_counts = Counter(filtered)
    top_keywords = [w for w, _ in word_counts.most_common(10)]

    # ── Skills heuristic ──
    skill_patterns = [
        'python', 'java', 'javascript', 'react', 'django', 'sql',
        'machine learning', 'data analysis', 'project management',
        'aws', 'azure', 'docker', 'git', 'excel', 'accounting',
    ]
    text_lower = text.lower()
    skills = [s for s in skill_patterns if s in text_lower]

    return {
        'entities': [],
        'keywords': top_keywords,
        'skills': skills,
        'dates': dates,
        'organizations': orgs_from_email,
    }


def get_flat_tags(tags_dict: dict) -> list:
    """
    Flatten the structured tags dict into a simple list
    of unique tag strings (for storage in JSONField).
    """
    flat = set()

    for kw in tags_dict.get('keywords', []):
        flat.add(kw)
    for skill in tags_dict.get('skills', []):
        flat.add(skill)
    for org in tags_dict.get('organizations', []):
        flat.add(org)
    for date in tags_dict.get('dates', []):
        flat.add(date)

    return sorted(flat)

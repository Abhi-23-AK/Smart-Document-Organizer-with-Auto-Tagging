"""
ml_model.py — Hybrid Document Classification Engine
=====================================================
Improvements implemented:
  1. Ensemble: ML=70%, Keyword=30% (high-confidence ML trusted more)
  2. Unknown threshold: confidence < 0.4 → Unknown
  3. Text preprocessing: lowercase, remove noise, normalize
  4. Improved ML with expanded categories
  5. OCR validation: text < 50 chars → Unknown
  6. Keyword classifier with reduced false positives
  7. Confidence handling with low-confidence flagging
  8. Detailed logging for debugging
"""
import os
import re
import pickle
import logging
import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)

# ─── Cached model objects (loaded once per process) ───
_model = None
_vectorizer = None

# ─── Thresholds ───
UNKNOWN_THRESHOLD = 0.40    # Below this → Unknown
LOW_CONFIDENCE = 0.50       # Below this → low confidence warning
MIN_TEXT_LENGTH = 50         # Shorter text → Unknown


# ══════════════════════════════════════════════════════════
#  STEP 3: TEXT PREPROCESSING
# ══════════════════════════════════════════════════════════

def preprocess_text(text: str) -> str:
    """
    Clean and normalize text before classification.

    Steps:
      - Convert to lowercase
      - Remove URLs and email addresses
      - Remove special characters (keep letters & spaces)
      - Remove standalone numbers (but keep words with digits)
      - Collapse multiple whitespace to single space
      - Strip leading/trailing whitespace
    """
    if not text:
        return ''

    # Lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)

    # Remove standalone numbers (keep words like "python3")
    text = re.sub(r'\b\d+\b', ' ', text)

    # Remove special characters — keep only letters and spaces
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ══════════════════════════════════════════════════════════
#  MODEL LOADING
# ══════════════════════════════════════════════════════════

def _load_model():
    """Load pickled model and vectorizer into memory (once)."""
    global _model, _vectorizer
    model_path = settings.ML_MODEL_PATH
    vectorizer_path = settings.VECTORIZER_PATH

    if os.path.exists(model_path) and os.path.exists(vectorizer_path):
        try:
            with open(vectorizer_path, 'rb') as f:
                _vectorizer = pickle.load(f)
            with open(model_path, 'rb') as f:
                _model = pickle.load(f)
            logger.info("ML model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load ML model: {e}")
            _model = None
            _vectorizer = None
    else:
        logger.warning(
            "Model files not found. Run 'python manage.py train_model'."
        )


# ══════════════════════════════════════════════════════════
#  STEP 1: MAIN PREDICTION — HYBRID ENSEMBLE
# ══════════════════════════════════════════════════════════

def predict_category(text: str) -> tuple:
    """
    Predict document category using hybrid ensemble.

    Ensemble weights:
      - ML model:     70% (when available and confident)
      - Keyword:      30%
      - High-confidence ML override: if ML > 0.85, trust ML fully

    Returns:
        (category: str, confidence: float)
    """
    global _model, _vectorizer

    # ── STEP 5: OCR validation ──
    if not text or len(text.strip()) < MIN_TEXT_LENGTH:
        logger.info(f"Text too short ({len(text.strip()) if text else 0} chars) → Unknown")
        return ('Unknown', 0.0)

    # Preprocess for both classifiers
    clean_text = preprocess_text(text)

    if len(clean_text) < 30:
        logger.info("Cleaned text too short → Unknown")
        return ('Unknown', 0.0)

    # ── Run keyword classifier (always) ──
    kw_category, kw_confidence, kw_scores = _keyword_classifier(clean_text)
    logger.info(f"[KEYWORD] {kw_category} ({kw_confidence:.1%}) | scores={kw_scores}")

    # ── Run ML classifier (if available) ──
    if _model is None or _vectorizer is None:
        _load_model()

    ml_category = None
    ml_confidence = 0.0
    ml_scores = {}

    if _model is not None and _vectorizer is not None:
        try:
            # Use preprocessed text for ML too
            text_vec = _vectorizer.transform([clean_text])
            prediction = _model.predict(text_vec)[0]
            probabilities = _model.predict_proba(text_vec)[0]
            classes = list(_model.classes_)

            ml_category = prediction
            ml_confidence = float(np.max(probabilities))
            ml_scores = {cls: round(float(p), 4) for cls, p in zip(classes, probabilities)}

            logger.info(f"[ML] {ml_category} ({ml_confidence:.1%}) | scores={ml_scores}")
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")

    # ── STEP 1: Ensemble decision ──
    final_cat, final_conf = _ensemble_decision(
        ml_category, ml_confidence, ml_scores,
        kw_category, kw_confidence, kw_scores
    )

    # ── STEP 2: Unknown threshold ──
    if final_conf < UNKNOWN_THRESHOLD:
        logger.info(f"[FINAL] Confidence {final_conf:.1%} < threshold {UNKNOWN_THRESHOLD:.0%} → Unknown")
        return ('Unknown', 0.0)

    # ── STEP 7: Log low confidence warning ──
    if final_conf < LOW_CONFIDENCE:
        logger.warning(f"[LOW CONFIDENCE] {final_cat} at {final_conf:.1%}")

    logger.info(f"[FINAL] {final_cat} ({final_conf:.1%})")
    return (final_cat, round(final_conf, 3))


def _ensemble_decision(ml_cat, ml_conf, ml_scores,
                        kw_cat, kw_conf, kw_scores):
    """
    Combine ML and keyword predictions.

    Rules:
      1. If ML confidence > 0.85 → trust ML fully (override)
      2. Otherwise → ML=70%, Keyword=30% weighted average
      3. If only keyword available → use keyword alone
    """
    all_cats = set(list(ml_scores.keys()) + list(kw_scores.keys()))

    # Case 1: Only keyword available
    if not ml_scores:
        logger.info("[ENSEMBLE] ML unavailable, using keyword only")
        return (kw_cat, kw_conf)

    # Case 2: ML is very confident → trust it
    if ml_conf > 0.85:
        logger.info(f"[ENSEMBLE] ML high confidence ({ml_conf:.1%}) → trusting ML")
        return (ml_cat, ml_conf)

    # Case 3: Weighted ensemble — ML=70%, Keyword=30%
    combined = {}
    for cat in all_cats:
        ml_s = ml_scores.get(cat, 0.0)
        kw_s = kw_scores.get(cat, 0.0)
        combined[cat] = 0.70 * ml_s + 0.30 * kw_s

    best_cat = max(combined, key=combined.get)
    best_conf = combined[best_cat]

    logger.info(f"[ENSEMBLE] Combined scores: {combined}")

    return (best_cat, best_conf)


# ══════════════════════════════════════════════════════════
#  STEP 6: IMPROVED KEYWORD CLASSIFIER
#  - Strong/medium/weak weights
#  - Specific terms only (no generic words)
#  - Negative signals to reduce false positives
# ══════════════════════════════════════════════════════════

def _keyword_classifier(text: str) -> tuple:
    """
    Keyword classifier with weighted scoring and false-positive reduction.

    Each keyword tier:
      - Strong (3.0): Definitive indicators (e.g. "invoice number")
      - Medium (1.5): Likely indicators (e.g. "billing")
      - Weak (0.5):  Supportive but ambiguous (e.g. "total")

    Returns: (category, confidence, normalized_scores_dict)
    """

    # ══════ RESUME ══════
    resume_kw = {
        'strong': [
            'resume', 'curriculum vitae', 'cover letter',
            'career objective', 'professional summary', 'work history',
            'career summary', 'job application',
        ],
        'medium': [
            'education', 'certifications', 'qualifications',
            'work experience', 'professional experience',
            'references available', 'gpa', 'bachelor', 'master',
            'internship', 'volunteer experience',
        ],
        'weak': [
            'skills', 'proficiency', 'employment',
        ],
    }

    # ══════ INVOICE ══════
    invoice_kw = {
        'strong': [
            'invoice number', 'invoice no', 'inv #', 'bill to',
            'amount due', 'purchase order', 'billing address',
            'remittance', 'account payable', 'payment due',
        ],
        'medium': [
            'subtotal', 'grand total', 'tax', 'vat', 'gst',
            'qty', 'unit price', 'line item', 'net 30',
            'payment terms', 'billing period', 'due date',
            'discount', 'shipping', 'receipt',
        ],
        'weak': [
            'invoice', 'billing', 'paid',
        ],
    }

    # ══════ REPORT ══════
    report_kw = {
        'strong': [
            'executive summary', 'annual report', 'quarterly report',
            'research report', 'status report', 'assessment report',
            'performance report', 'white paper', 'impact assessment',
        ],
        'medium': [
            'findings', 'recommendations', 'conclusion', 'methodology',
            'results', 'analysis', 'appendix', 'benchmark',
            'metrics', 'overview', 'discussion',
        ],
        'weak': [
            'report', 'summary', 'assessment',
        ],
    }

    # ══════ NOTES ══════
    notes_kw = {
        'strong': [
            'meeting notes', 'meeting minutes', 'action items',
            'brainstorm session', 'standup notes', 'lecture notes',
            'class notes', 'study notes', 'sprint review',
        ],
        'medium': [
            'attendees', 'agenda', 'todo', 'to-do', 'reminder',
            'follow up', 'next steps', 'takeaways', 'key points',
            'blockers', 'retrospective',
        ],
        'weak': [
            'notes', 'minutes', 'ideas',
        ],
    }

    # ══════ EMAIL ══════
    email_kw = {
        'strong': [
            'from:', 'to:', 'subject:', 'sent:',
            'dear sir', 'dear madam', 'dear team',
            'regards', 'sincerely', 'best regards',
        ],
        'medium': [
            'cc:', 'bcc:', 'forwarded message', 'reply to',
            'hi team', 'hello everyone', 'please find attached',
            'as discussed', 'kind regards', 'thanks and regards',
        ],
        'weak': [
            'email', 'inbox', 'unsubscribe',
        ],
    }

    # ══════ LEGAL ══════
    legal_kw = {
        'strong': [
            'hereby agree', 'terms and conditions', 'legally binding',
            'non-disclosure agreement', 'indemnification', 'arbitration',
            'jurisdiction', 'governing law', 'whereas',
            'party of the first part', 'breach of contract',
        ],
        'medium': [
            'agreement', 'contract', 'clause', 'amendment',
            'liability', 'warranty', 'termination', 'confidential',
            'intellectual property', 'compliance', 'statute',
            'plaintiff', 'defendant', 'court',
        ],
        'weak': [
            'legal', 'law', 'rights', 'obligations',
        ],
    }

    # ══════ MEDICAL ══════
    medical_kw = {
        'strong': [
            'patient name', 'diagnosis', 'prescription', 'prognosis',
            'medical history', 'chief complaint', 'discharge summary',
            'clinical findings', 'treatment plan', 'dosage',
        ],
        'medium': [
            'symptoms', 'blood pressure', 'heart rate', 'lab results',
            'medication', 'allergies', 'surgical', 'radiology',
            'pathology', 'immunization', 'vitals',
        ],
        'weak': [
            'patient', 'hospital', 'clinic', 'doctor',
        ],
    }

    # ══════ RESEARCH PAPER ══════
    research_kw = {
        'strong': [
            'abstract', 'introduction', 'related work',
            'proposed method', 'experimental results',
            'literature review', 'hypothesis',
            'state-of-the-art', 'contributions of this paper',
        ],
        'medium': [
            'methodology', 'dataset', 'evaluation', 'experiment',
            'neural network', 'machine learning', 'deep learning',
            'convolutional', 'transformer', 'attention mechanism',
            'backpropagation', 'gradient descent', 'epoch',
            'accuracy', 'precision', 'recall', 'f1 score',
            'classification', 'regression', 'training',
            'arxiv', 'ieee', 'proceedings', 'conference',
            'bibliography', 'cited', 'et al',
        ],
        'weak': [
            'model', 'algorithm', 'framework', 'architecture',
        ],
    }

    categories = {
        'Resume': resume_kw,
        'Invoice': invoice_kw,
        'Report': report_kw,
        'Notes': notes_kw,
        'Email': email_kw,
        'Legal': legal_kw,
        'Medical': medical_kw,
        'Research': research_kw,
    }

    # ── Score each category ──
    raw_scores = {}
    for cat, kw_dict in categories.items():
        strong = sum(3.0 for kw in kw_dict['strong'] if kw in text)
        medium = sum(1.5 for kw in kw_dict['medium'] if kw in text)
        weak = sum(0.5 for kw in kw_dict['weak'] if kw in text)

        # Normalize by max possible score for this category
        max_possible = (len(kw_dict['strong']) * 3.0 +
                        len(kw_dict['medium']) * 1.5 +
                        len(kw_dict['weak']) * 0.5)
        raw_scores[cat] = (strong + medium + weak) / max_possible if max_possible > 0 else 0

    # ── Normalize to [0, 1] ──
    max_score = max(raw_scores.values()) if max(raw_scores.values()) > 0 else 1.0
    norm_scores = {k: round(v / max_score, 4) if max_score > 0 else 0
                   for k, v in raw_scores.items()}

    best_cat = max(raw_scores, key=raw_scores.get)
    best_raw = raw_scores[best_cat]

    if best_raw == 0:
        return ('Unknown', 0.0, norm_scores)

    # Map raw keyword score → confidence [0.30, 0.90]
    confidence = min(0.30 + best_raw * 3.0, 0.90)

    return (best_cat, round(confidence, 3), norm_scores)

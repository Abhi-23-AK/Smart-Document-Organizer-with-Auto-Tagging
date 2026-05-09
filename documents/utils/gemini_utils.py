"""
gemini_utils.py — Multi-Provider & Multi-Modal AI Analysis.

Supports:
  - Text Analysis (Gemini, Groq, OpenRouter)
  - Image/Vision Analysis (Gemini Native)
"""
import json
import logging
import google.generativeai as genai
from groq import Groq
from openai import OpenAI
from django.conf import settings
import PIL.Image
import io

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────
#  PROMPT CONFIGURATION
# ──────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are a document extraction and classification expert. 
Analyze the provided content (text or image) and perform two tasks:

1. OCR: Extract ALL visible text from the document as accurately as possible.
2. CLASSIFY: Categorize the document into EXACTLY ONE category.

Classify into one of these:
- letter, memo, email, invoice, resume, scientific_report, scientific_publication, 
  advertisement, form, budget, presentation, questionnaire, file_folder, 
  handwritten, specification, news_article, unknown

Return ONLY valid JSON:
{
  "category": "invoice",
  "confidence": 0.92,
  "tags": ["billing", "payment"],
  "summary": "Concise 2-sentence summary.",
  "extracted_text": "Full transcribed text goes here..."
}
"""

VALID_CATEGORIES = {
    'letter', 'memo', 'email', 'invoice', 'resume', 'scientific_report',
    'scientific_publication', 'advertisement', 'form', 'budget', 'presentation',
    'questionnaire', 'file_folder', 'handwritten', 'specification', 'news_article', 'unknown'
}

# ──────────────────────────────────────────────────
#  PROVIDER 1: GEMINI (Multi-Modal)
# ──────────────────────────────────────────────────

def _analyze_with_gemini(text: str = None, image_bytes: bytes = None) -> dict:
    api_key = getattr(settings, 'GEMINI_API_KEY', None)
    if not api_key: return None

    # Versioned names are more stable on the free tier
    model_names = [
        'gemini-1.5-flash',
        'gemini-1.5-flash-001',
        'gemini-1.5-flash-002',
        'gemini-2.0-flash-exp',
        'models/gemini-1.5-flash'
    ]
    last_error = ""

    try:
        genai.configure(api_key=api_key)
        content = [CLASSIFICATION_PROMPT]
        if image_bytes:
            img = PIL.Image.open(io.BytesIO(image_bytes))
            content.append(img)
            if text: content.append(f"Additional extracted text: {text[:5000]}")
        else:
            content.append(f"Text to analyze:\n{text[:30000]}")

        for name in model_names:
            try:
                model = genai.GenerativeModel(name)
                response = model.generate_content(content)
                return json.loads(_clean_json(response.text))
            except Exception as e:
                last_error = str(e)
                continue
    except Exception as e:
        logger.warning(f"Gemini critical error: {e}")
    return None

# ──────────────────────────────────────────────────
#  GROQ (Text Only)
# ──────────────────────────────────────────────────

def _analyze_with_groq(text: str) -> dict:
    api_key = getattr(settings, 'GROQ_API_KEY', None)
    if not api_key or api_key == 'your_groq_key_here': return None

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": f"{CLASSIFICATION_PROMPT}\n\nText: {text[:20000]}"}],
            response_format={"type": "json_object"}
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        logger.warning(f"Groq failed: {e}")
    return None

# ──────────────────────────────────────────────────
#  OPENROUTER (Text Only)
# ──────────────────────────────────────────────────

def _analyze_with_openrouter(text: str) -> dict:
    api_key = getattr(settings, 'OPENROUTER_API_KEY', None)
    if not api_key or api_key == 'your_openrouter_key_here': return None

    try:
        client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
        response = client.chat.completions.create(
            model="google/gemini-2.0-flash-exp:free",
            messages=[{"role": "user", "content": f"{CLASSIFICATION_PROMPT}\n\nText: {text[:20000]}"}],
        )
        return json.loads(_clean_json(response.choices[0].message.content))
    except Exception as e:
        logger.warning(f"OpenRouter failed: {e}")
    return None

# ──────────────────────────────────────────────────
#  PROVIDER 4: LOCAL KEYWORD ENGINE
# ──────────────────────────────────────────────────

def _analyze_locally(text: str = "", filename: str = "") -> dict:
    """Basic local analysis using keyword matching in text OR filename."""
    combined_content = (text + " " + filename).lower()
    
    mappings = {
        'invoice': ['invoice', 'bill', 'receipt', 'amount', 'payment'],
        'resume': ['resume', 'cv', 'curriculum', 'experience', 'education'],
        'email': ['subject', 're:', 'fwd:', 'to:', 'from:'],
        'memo': ['memo', 'memorandum', 'note'],
        'scientific_report': ['report', 'study', 'analysis', 'research'],
    }
    
    found_category = 'unknown'
    for category, keywords in mappings.items():
        if any(kw in combined_content for kw in keywords):
            found_category = category
            break
            
    return {
        'category': found_category,
        'confidence': 0.3,
        'tags': ['local-fallback'],
        'summary': f"[Local] Categorized based on {'filename' if not text else 'text keywords'} due to API limits."
    }

# ──────────────────────────────────────────────────
#  MAIN ENTRY POINT
# ──────────────────────────────────────────────────

def analyze_document(text: str = None, image_bytes: bytes = None, filename: str = "") -> dict:
    """
    Analyzes a document using text, image, or both.
    Failover: Gemini -> Groq -> OpenRouter -> Local
    """
    has_text = text and len(text.strip()) >= 5
    has_image = image_bytes is not None

    if not has_text and not has_image:
        return _fallback_result("No content to analyze.")

    # 1. Try Gemini (Vision + Text)
    logger.info("Attempting Gemini...")
    result = _analyze_with_gemini(text, image_bytes)
    if result: return _validate_result(result, "Gemini")

    # 2. Try Groq (Text Only)
    if has_text:
        logger.info("Attempting Groq...")
        result = _analyze_with_groq(text)
        if result: return _validate_result(result, "Groq")

    # 3. Try OpenRouter (Text Only)
    if has_text:
        logger.info("Attempting OpenRouter...")
        result = _analyze_with_openrouter(text)
        if result: return _validate_result(result, "OpenRouter")

    # 4. Final Local Fallback (Never fails)
    if has_text:
        logger.info("All APIs failed. Using Local Keyword Engine...")
        return _analyze_locally(text)

    return _fallback_result("All AI providers exhausted and no text available for local analysis.")

# ──────────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────────

def _clean_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith('```'):
        lines = text.split('\n')
        text = '\n'.join(lines[1:-1]) if lines[-1].startswith('```') else '\n'.join(lines[1:])
    return text.strip()

def _validate_result(result: dict, provider: str) -> dict:
    cat = result.get('category', 'unknown').lower().strip()
    if cat not in VALID_CATEGORIES: cat = 'unknown'
    
    return {
        'category': cat,
        'confidence': float(result.get('confidence', 0.0)),
        'tags': result.get('tags', [])[:8],
        'summary': f"[{provider}] {result.get('summary', '')}",
        'extracted_text': result.get('extracted_text', '')
    }

def _fallback_result(msg: str) -> dict:
    return {'category': 'unknown', 'confidence': 0.0, 'tags': [], 'summary': msg}

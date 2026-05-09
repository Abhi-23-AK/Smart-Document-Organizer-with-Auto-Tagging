# 📄 SmartDoc AI: Multi-Provider Document Organizer

SmartDoc AI is a robust, intelligent document management system that automatically classifies, summarizes, and tags your files using a state-of-the-art **Multi-Provider AI Pipeline**.

## ✨ Key Features
- **Native Vision Analysis**: Automatically performs OCR on images and scanned PDFs using Gemini 1.5. No Tesseract required!
- **4-Layer AI Failover**:
    1. **Google Gemini**: Primary vision and classification.
    2. **Groq (Llama 3.3)**: High-speed text backup.
    3. **OpenRouter (Gemini 2.0)**: Global tertiary fallback.
    4. **Local Keyword Engine**: Offline fallback for instant categorization.
- **Modern Dashboard**: Glassmorphism UI for a premium document management experience.
- **Smart Tagging**: Automatically generates relevant tags and summaries for every document.

## 🛠️ Tech Stack
- **Backend**: Django 4.2+, Python 3.11
- **AI**: Google Generative AI, Groq, OpenAI (OpenRouter)
- **File Processing**: pdfplumber, python-docx, Pillow
- **Frontend**: HTML5, CSS3 (Vanilla), JavaScript

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/smartdoc.git
cd smartdoc
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your API keys:
```bash
cp .env.example .env
```

### 4. Run Migrations
```bash
python manage.py migrate
```

### 5. Start the Server
```bash
python manage.py run server
```

## 🔐 Security
Your API keys are managed via `.env` and are strictly excluded from version control via `.gitignore`. 

## 📝 License
MIT License

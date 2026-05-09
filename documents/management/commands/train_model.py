"""
train_model.py — Train ML classifier with 500+ generated samples.
Uses template-based generation for diverse training data across 8 categories.
"""
import os, pickle, random
from django.core.management.base import BaseCommand
from django.conf import settings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import numpy as np
import re


def preprocess(text):
    text = text.lower()
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)
    text = re.sub(r'\b\d+\b', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def gen_variants(templates, n=60):
    """Generate n samples by randomly combining template sentences."""
    samples = []
    for _ in range(n):
        k = random.randint(3, min(6, len(templates)))
        sample = ' '.join(random.sample(templates, k))
        samples.append(sample)
    return samples


class Command(BaseCommand):
    help = 'Train document classifier with 500+ samples across 8 categories'

    def handle(self, *args, **options):
        random.seed(42)
        self.stdout.write(self.style.NOTICE('Generating 500+ training samples...'))

        texts, labels = [], []

        # ═══ RESUME fragments ═══
        resume_frags = [
            "resume of john smith software engineer",
            "curriculum vitae professional summary",
            "career objective seeking senior developer position",
            "work experience python django react javascript",
            "education bachelor computer science mit university",
            "skills machine learning data analysis project management",
            "certifications aws solutions architect certified",
            "professional experience at google amazon microsoft",
            "references available upon request",
            "employment history three years at startup",
            "internship experience at goldman sachs summer",
            "qualifications include pmp certification agile scrum",
            "master degree data science uc berkeley",
            "proficiency in docker kubernetes terraform cloud",
            "cover letter dear hiring manager applying for position",
            "work history senior data scientist amazon",
            "volunteer experience community teaching mentorship",
            "achievements led team of engineers delivered project",
            "hobbies interests open source contributor speaker",
            "gpa cumulative grade point average honors graduate",
            "technical skills java python typescript sql react angular",
            "career summary ten years in software development",
            "phd research computational biology bioinformatics",
            "portfolio available online github projects showcased",
            "job application for data analyst role at company",
        ]
        texts.extend(gen_variants(resume_frags, 65))
        labels.extend(['Resume'] * 65)

        # ═══ INVOICE fragments ═══
        invoice_frags = [
            "invoice number bill to acme corporation",
            "amount due subtotal tax total payable",
            "payment terms net thirty due date december",
            "purchase order po number ship to address",
            "qty quantity unit price line item description",
            "receipt from amazon web services billing period",
            "account number service charges monthly statement",
            "discount applied volume pricing special rate",
            "bank transfer wire payment accepted methods",
            "vat gst tax identification number taxable value",
            "proforma invoice exporter importer fob price",
            "subscription renewal annual license seats users",
            "late fee applies after fifth of month penalty",
            "credit card statement previous balance new charges",
            "billing address shipping address customer id",
            "freelance invoice services rendered design development",
            "commercial lease rent cam charges property billing",
            "remittance advice payment reference confirmation",
            "utility bill electricity gas water meter reading",
            "medical billing insurance adjustment patient responsibility",
            "contractor invoice materials labor permits total cost",
            "software license enterprise suite per user pricing",
            "auto repair receipt parts labor warranty included",
            "consulting hours rate hourly charge professional fees",
            "refund credit note return merchandise authorization",
        ]
        texts.extend(gen_variants(invoice_frags, 65))
        labels.extend(['Invoice'] * 65)

        # ═══ REPORT fragments ═══
        report_frags = [
            "executive summary quarterly performance report",
            "annual report financial analysis net income revenue",
            "key findings indicate strong growth in market",
            "recommendations for improvement strategy optimization",
            "metrics show customer retention rate percentage",
            "conclusion company well positioned for growth",
            "security assessment vulnerability analysis endpoints",
            "market research consumer survey data projections",
            "environmental impact assessment compliance standards",
            "project status report milestone completion progress",
            "performance benchmarks comparison across platforms",
            "results demonstrate significant improvement over baseline",
            "discussion of limitations and future directions",
            "data analysis methodology statistical significance",
            "quarterly earnings revenue operating expenses margins",
            "risk assessment mitigation strategies probability impact",
            "industry trends forecast market size growth rate",
            "competitive analysis strengths weaknesses opportunities",
            "technical feasibility study evaluation criteria",
            "audit report compliance regulatory requirements findings",
            "database performance optimization query execution plans",
            "system architecture review scalability assessment",
            "user research findings usability testing results",
            "budget analysis cost breakdown allocation variance",
            "operations report efficiency throughput downtime metrics",
        ]
        texts.extend(gen_variants(report_frags, 65))
        labels.extend(['Report'] * 65)

        # ═══ NOTES fragments ═══
        notes_frags = [
            "meeting notes product team standup daily",
            "attendees sarah mike lisa tom jennifer",
            "agenda sprint review roadmap discussion priorities",
            "action items finalize api spec by friday",
            "brainstorm session ideas for new feature chatbot",
            "todo research competitor implementations deadline",
            "reminder design review monday morning standup",
            "lecture notes introduction to algorithms week eight",
            "key concepts formulas definitions study guide",
            "client call notes requirements phase two discussion",
            "workshop notes agile transformation key takeaways",
            "retrospective what went well improvements needed",
            "personal development goals quarterly objectives",
            "follow up next steps decisions made blockers",
            "interview debrief candidate technical assessment",
            "architecture decision record context decision status",
            "phone call notes vendor negotiation pricing",
            "sprint planning story points capacity assignments",
            "book club discussion chapter summary insights",
            "travel planning conference sessions hotel flights",
            "one on one meeting feedback career growth path",
            "daily standup yesterday today blockers updates",
            "team sync notes cross functional alignment priorities",
            "training session notes key learnings exercises",
            "project kickoff notes scope timeline stakeholders",
        ]
        texts.extend(gen_variants(notes_frags, 65))
        labels.extend(['Notes'] * 65)

        # ═══ EMAIL fragments ═══
        email_frags = [
            "from john at company dot com to team subject update",
            "dear hiring manager writing to express interest",
            "hi team quick update on migration project status",
            "please find attached the requested documents report",
            "best regards sincerely thanks and regards yours",
            "forwarded message original sender date subject",
            "cc bcc reply to all forward thread conversation",
            "as discussed in our meeting please proceed with",
            "kind regards looking forward to your response",
            "hello everyone announcing new policy effective monday",
            "unsubscribe from mailing list notification preferences",
            "dear sir madam regarding your inquiry reference",
            "sent from my iphone mobile device disclaimer",
            "action required please review and approve by friday",
            "fyi for your information sharing this update",
            "thank you for your prompt response appreciated",
            "re regarding follow up on previous conversation",
            "invitation meeting calendar event scheduled for",
            "out of office automatic reply returning on date",
            "confidentiality notice intended recipient only",
            "newsletter weekly digest summary of activities",
            "security alert notification credential rotation required",
            "welcome aboard onboarding information new employee",
            "feedback request survey customer satisfaction score",
            "reminder deadline approaching submission required",
        ]
        texts.extend(gen_variants(email_frags, 65))
        labels.extend(['Email'] * 65)

        # ═══ LEGAL fragments ═══
        legal_frags = [
            "hereby agree terms and conditions legally binding",
            "non disclosure agreement confidential information nda",
            "indemnification hold harmless liability limitation",
            "arbitration dispute resolution governing law jurisdiction",
            "whereas party of the first part hereinafter referred",
            "breach of contract remedies damages enforcement",
            "intellectual property rights patent trademark copyright",
            "termination clause notice period effective date",
            "amendment modification supplement to agreement",
            "warranty disclaimer as is without guarantee",
            "compliance regulatory requirements statute law",
            "plaintiff defendant court order judgment ruling",
            "force majeure unforeseeable circumstances beyond control",
            "severability if any provision deemed invalid",
            "assignment transfer rights obligations successor",
            "representations warranties covenants obligations",
            "confidentiality obligations non compete restriction",
            "entire agreement supersedes prior negotiations",
            "executed duplicate counterparts binding upon parties",
            "waiver failure enforce shall not constitute waiver",
            "service level agreement uptime guarantee penalties",
            "lease agreement tenant landlord premises rental",
            "employment contract compensation benefits duties",
            "merger acquisition due diligence closing conditions",
            "power of attorney authorized representative agent",
        ]
        texts.extend(gen_variants(legal_frags, 65))
        labels.extend(['Legal'] * 65)

        # ═══ MEDICAL fragments ═══
        medical_frags = [
            "patient name diagnosis treatment plan prescribed",
            "chief complaint presenting symptoms onset duration",
            "medical history allergies medications current",
            "blood pressure heart rate temperature vitals recorded",
            "lab results complete blood count hemoglobin levels",
            "prescription medication dosage frequency route",
            "discharge summary hospital admission procedures",
            "clinical findings physical examination assessment",
            "radiology report imaging ct scan mri ultrasound",
            "pathology specimen biopsy histological findings",
            "surgical procedure operation anesthesia recovery",
            "immunization vaccination schedule booster dose",
            "prognosis follow up appointment recommended",
            "referral specialist consultation cardiology neurology",
            "nursing notes patient care plan interventions",
            "mental health assessment depression anxiety screening",
            "pharmacy dispensing controlled substance prescription",
            "emergency department triage acute care trauma",
            "rehabilitation physical therapy occupational therapy",
            "dental examination cleaning filling extraction crown",
            "ophthalmology vision test eye exam prescription lenses",
            "dermatology skin examination lesion biopsy treatment",
            "pediatric growth development milestones vaccination",
            "obstetrics prenatal care ultrasound delivery labor",
            "oncology chemotherapy radiation treatment protocol",
        ]
        texts.extend(gen_variants(medical_frags, 65))
        labels.extend(['Medical'] * 65)

        # ═══ RESEARCH PAPER fragments ═══
        research_frags = [
            "abstract this paper presents novel approach method",
            "introduction deep learning revolutionized computer vision",
            "related work previous studies have shown demonstrated",
            "proposed method architecture consists of layers modules",
            "convolutional neural network cnn image classification",
            "transformer attention mechanism self attention multi head",
            "experimental results dataset benchmark evaluation",
            "accuracy precision recall f1 score performance metrics",
            "training validation test split cross validation",
            "gradient descent optimization learning rate scheduler",
            "backpropagation loss function categorical cross entropy",
            "state of the art achieves superior performance compared",
            "literature review survey comprehensive analysis field",
            "hypothesis testing statistical significance p value",
            "dataset collection annotation preprocessing augmentation",
            "batch size epoch iteration convergence training curves",
            "ablation study component contribution analysis",
            "hyperparameter tuning grid search random search",
            "generative adversarial network gan discriminator generator",
            "recurrent neural network lstm gru sequence modeling",
            "natural language processing tokenization embedding",
            "reinforcement learning reward policy agent environment",
            "feature extraction representation learning encoding",
            "arxiv ieee acm conference proceedings publication",
            "contributions of this paper we propose demonstrate show",
            "wave propagation electromagnetic spectrum frequency",
            "fourier transform spectral analysis signal processing",
            "quantum computing qubit entanglement superposition",
            "large language model llm gpt bert tokenizer fine tuning",
            "object detection yolo ssd semantic segmentation",
        ]
        texts.extend(gen_variants(research_frags, 65))
        labels.extend(['Research'] * 65)

        # Preprocess all
        texts = [preprocess(t) for t in texts]

        self.stdout.write(self.style.NOTICE(
            f'Training on {len(texts)} samples across {len(set(labels))} categories...'
        ))

        # ── TF-IDF vectorization ──
        vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.90,
            sublinear_tf=True,
        )
        X = vectorizer.fit_transform(texts)

        # ── Calibrated Linear SVC (better for multi-class text) ──
        base_svm = LinearSVC(C=1.0, max_iter=5000, random_state=42)
        model = CalibratedClassifierCV(base_svm, cv=3)
        model.fit(X, labels)

        # ── Cross-validation ──
        scores = cross_val_score(model, X, labels, cv=5)
        self.stdout.write(self.style.NOTICE(
            f'Cross-validation accuracy: {np.mean(scores):.2%} (+/- {np.std(scores):.2%})'
        ))

        # ── Save ──
        model_dir = settings.MODEL_DIR
        os.makedirs(model_dir, exist_ok=True)
        with open(settings.ML_MODEL_PATH, 'wb') as f:
            pickle.dump(model, f)
        with open(settings.VECTORIZER_PATH, 'wb') as f:
            pickle.dump(vectorizer, f)

        self.stdout.write(self.style.SUCCESS(f'[OK] Model: {settings.ML_MODEL_PATH}'))
        self.stdout.write(self.style.SUCCESS(f'[OK] Vectorizer: {settings.VECTORIZER_PATH}'))
        self.stdout.write(self.style.SUCCESS(
            f'Training complete! {len(texts)} samples, {len(set(labels))} categories.'
        ))

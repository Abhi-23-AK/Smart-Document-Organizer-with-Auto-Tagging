"""Reprocess all existing documents with the latest ML model."""
from django.core.management.base import BaseCommand
from documents.models import Document
from documents.utils.ml_model import predict_category
from documents.utils.nlp_utils import extract_tags_spacy, get_flat_tags
import documents.utils.ml_model as ml_mod


class Command(BaseCommand):
    help = 'Re-classify all documents with the current model'

    def handle(self, *args, **options):
        # Force reload model from disk
        ml_mod._model = None
        ml_mod._vectorizer = None

        docs = Document.objects.all()
        total = docs.count()
        self.stdout.write(self.style.NOTICE(f'Reprocessing {total} documents...'))

        updated = 0
        for doc in docs:
            if not doc.extracted_text:
                self.stdout.write(f'  SKIP: {doc.original_name} (no text)')
                continue

            old_cat = doc.category
            category, confidence = predict_category(doc.extracted_text)
            doc.category = category
            doc.confidence = confidence

            tags_dict = extract_tags_spacy(doc.extracted_text)
            doc.tags = get_flat_tags(tags_dict)
            doc.save()
            updated += 1

            flag = ' [LOW]' if confidence < 0.5 else ''
            status = 'CHANGED' if old_cat != category else 'same'
            self.stdout.write(
                f'  [{status}] {doc.original_name}: '
                f'{old_cat} -> {category} ({confidence:.1%}){flag}'
            )

        self.stdout.write(self.style.SUCCESS(f'[OK] Reprocessed {updated}/{total} documents.'))

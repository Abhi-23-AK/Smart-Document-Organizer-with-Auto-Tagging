"""Admin configuration for the Documents app."""
from django.contrib import admin
from .models import Document


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    """Admin view for Document model."""
    list_display = ('original_name', 'user', 'category', 'confidence', 'uploaded_at')
    list_filter = ('category', 'uploaded_at')
    search_fields = ('original_name', 'extracted_text', 'tags', 'summary')
    readonly_fields = ('extracted_text', 'category', 'confidence', 'tags', 'summary', 'uploaded_at')

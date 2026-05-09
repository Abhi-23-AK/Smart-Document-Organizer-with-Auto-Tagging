"""
Models for the SmartDoc AI application.

The Document model stores uploaded files along with their
Gemini AI-extracted metadata: category, confidence score, tags,
summary, and the raw extracted text.
"""
from django.db import models
from django.contrib.auth.models import User


class Document(models.Model):
    """
    Represents an uploaded document with Gemini AI-generated metadata.

    Fields:
        user            — The owner who uploaded the document.
        file            — The actual uploaded file (PDF, image, DOCX).
        original_name   — Original filename (preserved for display).
        extracted_text  — Full text extracted via OCR / pdfplumber.
        category        — Gemini-predicted document type.
        confidence      — Gemini confidence score (0.0 – 1.0).
        tags            — JSON list of Gemini-extracted tags.
        summary         — Gemini-generated document summary.
        file_size       — Size in bytes (for display purposes).
        uploaded_at     — Timestamp of upload.
    """

    # Category choices — matches Gemini classification prompt
    CATEGORY_CHOICES = [
        ('letter', 'Letter'),
        ('memo', 'Memo'),
        ('email', 'Email'),
        ('invoice', 'Invoice'),
        ('resume', 'Resume'),
        ('scientific_report', 'Scientific Report'),
        ('scientific_publication', 'Scientific Publication'),
        ('advertisement', 'Advertisement'),
        ('form', 'Form'),
        ('budget', 'Budget'),
        ('presentation', 'Presentation'),
        ('questionnaire', 'Questionnaire'),
        ('file_folder', 'File Folder'),
        ('handwritten', 'Handwritten'),
        ('specification', 'Specification'),
        ('news_article', 'News Article'),
        ('unknown', 'Unknown'),
    ]

    user = models.ForeignKey(
        User,
        on_delete=models.CASCADE,
        related_name='documents',
        help_text='Owner of the document',
    )
    file = models.FileField(
        upload_to='documents/%Y/%m/%d/',
        help_text='Uploaded document file',
    )
    original_name = models.CharField(
        max_length=255,
        blank=True,
        help_text='Original filename',
    )
    extracted_text = models.TextField(
        blank=True,
        default='',
        help_text='Text extracted from the document',
    )
    category = models.CharField(
        max_length=50,
        choices=CATEGORY_CHOICES,
        default='unknown',
        help_text='Gemini AI-predicted document category',
    )
    confidence = models.FloatField(
        default=0.0,
        help_text='Gemini prediction confidence (0.0 to 1.0)',
    )
    tags = models.JSONField(
        default=list,
        blank=True,
        help_text='Gemini-extracted tags as a JSON list',
    )
    summary = models.TextField(
        blank=True,
        default='',
        help_text='Gemini-generated document summary',
    )
    file_size = models.PositiveIntegerField(
        default=0,
        help_text='File size in bytes',
    )
    uploaded_at = models.DateTimeField(
        auto_now_add=True,
        help_text='When the document was uploaded',
    )

    class Meta:
        ordering = ['-uploaded_at']
        verbose_name = 'Document'
        verbose_name_plural = 'Documents'

    def __str__(self):
        return f"{self.original_name} ({self.get_category_display()})"

    @property
    def file_size_display(self):
        """Return human-readable file size."""
        size = self.file_size
        if size < 1024:
            return f"{size} B"
        elif size < 1024 * 1024:
            return f"{size / 1024:.1f} KB"
        else:
            return f"{size / (1024 * 1024):.1f} MB"

    @property
    def confidence_percent(self):
        """Return confidence as a percentage string."""
        return f"{self.confidence * 100:.1f}%"

    @property
    def file_extension(self):
        """Return the file extension (e.g. 'pdf', 'png')."""
        if self.original_name:
            return self.original_name.rsplit('.', 1)[-1].lower()
        return ''

    @property
    def category_display_name(self):
        """Return a human-friendly category name."""
        return self.get_category_display()

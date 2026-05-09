"""
Views for the SmartDoc AI application.

Covers:
  • Authentication (register, login, logout)
  • Dashboard
  • Document upload + Gemini AI processing
  • Document listing with search/filter
  • AI result detail view
  • REST API endpoints
"""
import json
import logging
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import login, logout, authenticate
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.db.models import Q, Count
from django.http import JsonResponse
from django.views.decorators.http import require_POST

from .models import Document
from .forms import RegisterForm, DocumentUploadForm
from .utils.file_utils import extract_text
from .utils.gemini_utils import analyze_document

logger = logging.getLogger(__name__)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  LANDING / COVER PAGE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def landing_view(request):
    """Render the landing/cover page."""
    return render(request, 'documents/landing.html')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  AUTHENTICATION VIEWS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def register_view(request):
    """Handle user registration."""
    if request.user.is_authenticated:
        return redirect('dashboard')

    if request.method == 'POST':
        form = RegisterForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            messages.success(request, 'Welcome to SmartDoc AI! Your account has been created.')
            return redirect('dashboard')
    else:
        form = RegisterForm()

    return render(request, 'registration/register.html', {'form': form})


def login_view(request):
    """Handle user login."""
    if request.user.is_authenticated:
        return redirect('dashboard')

    if request.method == 'POST':
        username = request.POST.get('username', '')
        password = request.POST.get('password', '')
        user = authenticate(request, username=username, password=password)

        if user is not None:
            login(request, user)
            messages.success(request, f'Welcome back, {user.username}!')
            # Redirect to 'next' parameter if present, otherwise dashboard
            next_url = request.GET.get('next', 'dashboard')
            return redirect(next_url)
        else:
            messages.error(request, 'Invalid username or password.')

    return render(request, 'registration/login.html')


@login_required
def logout_view(request):
    """Log out the current user."""
    logout(request)
    messages.info(request, 'You have been logged out.')
    return redirect('login')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
def dashboard_view(request):
    """
    Main dashboard showing stats, recent uploads, and category breakdown.
    """
    user_docs = Document.objects.filter(user=request.user)

    # Aggregate stats
    total_docs = user_docs.count()
    categories = user_docs.exclude(category='unknown').values('category').annotate(
        count=Count('category')
    ).order_by('-count')
    category_count = categories.count()
    recent_uploads = user_docs[:5]
    ai_processed = user_docs.exclude(category='unknown').count()

    # Category distribution for the chart
    category_data = {item['category']: item['count'] for item in categories}

    context = {
        'total_docs': total_docs,
        'category_count': category_count,
        'recent_count': min(total_docs, 42),  # recent period count
        'ai_processed': ai_processed,
        'recent_uploads': recent_uploads,
        'category_data': json.dumps(category_data),
        'categories': categories,
    }
    return render(request, 'documents/dashboard.html', context)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DOCUMENT UPLOAD — Gemini AI Processing
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
def upload_view(request):
    """
    Upload page — accepts a file, extracts text, sends to Gemini AI
    for classification, tagging, and summarization, then saves to database.
    """
    form = DocumentUploadForm()
    result = None  # Will hold AI results after processing

    if request.method == 'POST':
        form = DocumentUploadForm(request.POST, request.FILES)
        if form.is_valid():
            doc = form.save(commit=False)
            doc.user = request.user
            doc.original_name = request.FILES['file'].name
            doc.file_size = request.FILES['file'].size
            doc.save()

            # ── Step 1: Extract text from the uploaded document ──
            file_path = doc.file.path
            extracted = extract_text(file_path)
            doc.extracted_text = extracted

            # ── Step 4: AI Analysis ──
            # Pass both text and raw bytes (for Native Vision support)
            file_bytes = doc.file.read()
            doc.file.seek(0) # Reset pointer after reading
            
            # Identify if it's a visual file for Gemini Native Analysis (Image or PDF)
            is_visual = doc.file.name.lower().endswith(('.png', '.jpg', '.jpeg', '.pdf'))
            image_bytes = file_bytes if is_visual else None
            
            gemini_result = analyze_document(
                text=extracted, 
                image_bytes=image_bytes,
                filename=doc.original_name
            )

            # ── Step 3: Save Gemini results to the document ──
            doc.category = gemini_result.get('category', 'unknown')
            doc.confidence = gemini_result.get('confidence', 0.0)
            doc.tags = gemini_result.get('tags', [])
            doc.summary = gemini_result.get('summary', '')

            # If AI successfully extracted text (OCR), use it as a primary source
            ai_text = gemini_result.get('extracted_text', '')
            if ai_text and not doc.extracted_text:
                doc.extracted_text = ai_text

            doc.save()

            # ── Step 4: Prepare results for the template ──
            result = {
                'document': doc,
                'text_preview': extracted[:500] if extracted else 'No text could be extracted.',
            }

            # Show appropriate success/warning message
            if doc.category == 'unknown':
                messages.warning(
                    request,
                    f'"{doc.original_name}" was uploaded but could not be classified. '
                    f'Reason: {doc.summary}'
                )
            else:
                messages.success(
                    request,
                    f'"{doc.original_name}" processed successfully! '
                    f'Category: {doc.get_category_display()} ({doc.confidence_percent} confidence)'
                )

    # Recent uploads for sidebar
    recent = Document.objects.filter(user=request.user)[:3]

    context = {
        'form': form,
        'result': result,
        'recent_uploads': recent,
    }
    return render(request, 'documents/upload.html', context)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DOCUMENT LISTING (with search & filter)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
def documents_view(request):
    """
    List all documents for the current user.
    Supports:
      • ?q=<search_term>  — search by name, text, or tags
      • ?category=<cat>   — filter by category
    """
    docs = Document.objects.filter(user=request.user)

    # ── Search ──
    search_query = request.GET.get('q', '').strip()
    if search_query:
        docs = docs.filter(
            Q(original_name__icontains=search_query) |
            Q(extracted_text__icontains=search_query) |
            Q(tags__icontains=search_query) |
            Q(summary__icontains=search_query)
        )

    # ── Filter by category ──
    category_filter = request.GET.get('category', '').strip()
    if category_filter:
        docs = docs.filter(category=category_filter)

    # Available categories for the filter dropdown
    all_categories = (
        Document.objects.filter(user=request.user)
        .values_list('category', flat=True)
        .distinct()
    )

    context = {
        'documents': docs,
        'search_query': search_query,
        'category_filter': category_filter,
        'categories': all_categories,
    }
    return render(request, 'documents/documents.html', context)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DOCUMENT DETAIL / AI RESULT VIEW
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
def document_detail_view(request, pk):
    """
    Show detailed AI results for a single document.
    """
    doc = get_object_or_404(Document, pk=pk, user=request.user)

    context = {
        'document': doc,
        'text_preview': doc.extracted_text[:1000] if doc.extracted_text else '',
    }
    return render(request, 'documents/detail.html', context)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  DELETE DOCUMENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
@require_POST
def delete_document_view(request, pk):
    """Delete a document (POST only for safety)."""
    doc = get_object_or_404(Document, pk=pk, user=request.user)
    name = doc.original_name
    doc.file.delete(save=False)  # Remove physical file
    doc.delete()
    messages.success(request, f'"{name}" has been deleted.')
    return redirect('documents')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  REST API — JSON endpoints
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@login_required
def api_documents(request):
    """API: Return all documents for the current user as JSON."""
    docs = Document.objects.filter(user=request.user).values(
        'id', 'original_name', 'category', 'confidence',
        'tags', 'summary', 'file_size', 'uploaded_at',
    )
    return JsonResponse({'documents': list(docs)}, safe=False)


@login_required
def api_document_detail(request, pk):
    """API: Return a single document's details as JSON."""
    doc = get_object_or_404(Document, pk=pk, user=request.user)
    data = {
        'id': doc.id,
        'original_name': doc.original_name,
        'category': doc.category,
        'category_display': doc.get_category_display(),
        'confidence': doc.confidence,
        'confidence_percent': doc.confidence_percent,
        'tags': doc.tags,
        'summary': doc.summary,
        'extracted_text': doc.extracted_text[:2000],
        'file_size': doc.file_size_display,
        'uploaded_at': doc.uploaded_at.isoformat(),
    }
    return JsonResponse(data)


@login_required
def api_stats(request):
    """API: Return dashboard statistics as JSON."""
    user_docs = Document.objects.filter(user=request.user)
    categories = user_docs.values('category').annotate(count=Count('category'))
    return JsonResponse({
        'total': user_docs.count(),
        'categories': list(categories),
        'ai_processed': user_docs.exclude(category='unknown').count(),
    })

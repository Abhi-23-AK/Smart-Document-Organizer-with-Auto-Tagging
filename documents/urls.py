"""
URL patterns for the SmartDoc AI documents app.
"""
from django.urls import path
from . import views

urlpatterns = [
    # ── Authentication ──
    path('register/', views.register_view, name='register'),
    path('login/', views.login_view, name='login'),
    path('logout/', views.logout_view, name='logout'),

    # ── Main pages ──
    path('', views.landing_view, name='landing'),
    path('dashboard/', views.dashboard_view, name='dashboard'),
    path('upload/', views.upload_view, name='upload'),
    path('documents/', views.documents_view, name='documents'),
    path('documents/<int:pk>/', views.document_detail_view, name='document_detail'),
    path('documents/<int:pk>/delete/', views.delete_document_view, name='document_delete'),

    # ── REST API ──
    path('api/documents/', views.api_documents, name='api_documents'),
    path('api/documents/<int:pk>/', views.api_document_detail, name='api_document_detail'),
    path('api/stats/', views.api_stats, name='api_stats'),
]

"""
Forms for the SmartDoc AI application.
Includes user registration and document upload forms.
"""
from django import forms
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.models import User
from .models import Document


class RegisterForm(UserCreationForm):
    """
    Extended registration form with email field.
    Uses the Stitch design-system styling via widget attrs.
    """
    email = forms.EmailField(
        required=True,
        widget=forms.EmailInput(attrs={
            'class': 'form-input',
            'placeholder': 'you@example.com',
            'id': 'register-email',
        }),
    )

    class Meta:
        model = User
        fields = ('username', 'email', 'password1', 'password2')

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Remove help texts
        self.fields['username'].help_text = ""
        self.fields['password1'].help_text = ""
        self.fields['password2'].help_text = ""
        
        # Apply consistent styling to all fields
        self.fields['username'].widget.attrs.update({
            'class': 'form-input',
            'placeholder': 'Choose a username',
            'id': 'register-username',
        })
        self.fields['password1'].widget.attrs.update({
            'class': 'form-input',
            'placeholder': 'Create a password',
            'id': 'register-password1',
        })
        self.fields['password2'].widget.attrs.update({
            'class': 'form-input',
            'placeholder': 'Confirm your password',
            'id': 'register-password2',
        })


class DocumentUploadForm(forms.ModelForm):
    """
    Form for uploading a document.
    Accepts PDF, DOCX, and image files.
    """
    ALLOWED_EXTENSIONS = ['pdf', 'png', 'jpg', 'jpeg', 'tiff', 'bmp', 'docx']

    class Meta:
        model = Document
        fields = ('file',)
        widgets = {
            'file': forms.FileInput(attrs={
                'class': 'file-input',
                'id': 'document-file-input',
                'accept': '.pdf,.png,.jpg,.jpeg,.tiff,.bmp,.docx',
            }),
        }

    def clean_file(self):
        """Validate that the uploaded file has an allowed extension."""
        uploaded_file = self.cleaned_data.get('file')
        if uploaded_file:
            ext = uploaded_file.name.rsplit('.', 1)[-1].lower()
            if ext not in self.ALLOWED_EXTENSIONS:
                raise forms.ValidationError(
                    f"Unsupported file type '.{ext}'. "
                    f"Allowed: {', '.join(self.ALLOWED_EXTENSIONS)}"
                )
            # Cap at 50 MB
            if uploaded_file.size > 50 * 1024 * 1024:
                raise forms.ValidationError("File size must be under 50 MB.")
        return uploaded_file

/**
 * SmartDoc AI — Main JavaScript
 * Handles: drag-drop upload, spinner, sidebar toggle, animations
 */
document.addEventListener('DOMContentLoaded', () => {
  initSidebar();
  initUploadZone();
  initAnimations();
});

/* ── Sidebar mobile toggle ── */
function initSidebar() {
  const toggle = document.querySelector('.mobile-toggle');
  const sidebar = document.querySelector('.sidebar');
  if (toggle && sidebar) {
    toggle.addEventListener('click', () => sidebar.classList.toggle('open'));
    document.addEventListener('click', (e) => {
      if (sidebar.classList.contains('open') && !sidebar.contains(e.target) && !toggle.contains(e.target)) {
        sidebar.classList.remove('open');
      }
    });
  }
}

/* ── Drag & Drop Upload ── */
function initUploadZone() {
  const zone = document.querySelector('.upload-zone');
  const input = document.getElementById('document-file-input');
  const form = document.getElementById('upload-form');
  const nameDisplay = document.getElementById('selected-file-name');
  if (!zone || !input) return;

  zone.addEventListener('click', () => input.click());

  ['dragenter','dragover'].forEach(evt => {
    zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  });
  ['dragleave','drop'].forEach(evt => {
    zone.addEventListener(evt, (e) => { e.preventDefault(); zone.classList.remove('dragover'); });
  });
  zone.addEventListener('drop', (e) => {
    const files = e.dataTransfer.files;
    if (files.length) { input.files = files; showFileName(files[0].name); }
  });
  input.addEventListener('change', () => {
    if (input.files.length) showFileName(input.files[0].name);
  });

  function showFileName(name) {
    if (nameDisplay) {
      nameDisplay.textContent = name;
      nameDisplay.style.display = 'block';
    }
  }

  // Show spinner on form submit
  if (form) {
    form.addEventListener('submit', () => {
      const spinner = document.getElementById('processing-spinner');
      if (spinner) spinner.classList.add('active');
    });
  }
}

/* ── Scroll-based fade-in animations ── */
function initAnimations() {
  const cards = document.querySelectorAll('.glass-card, .stat-card, .doc-item');
  if (!cards.length) return;
  const obs = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.style.opacity = '1';
        entry.target.style.transform = 'translateY(0)';
        obs.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1 });
  cards.forEach(card => {
    card.style.opacity = '0';
    card.style.transform = 'translateY(16px)';
    card.style.transition = 'opacity 0.5s ease, transform 0.5s ease';
    obs.observe(card);
  });
}

/* ── Auto-dismiss alerts after 5s ── */
document.querySelectorAll('.alert').forEach(alert => {
  setTimeout(() => {
    alert.style.opacity = '0';
    alert.style.transform = 'translateY(-8px)';
    setTimeout(() => alert.remove(), 300);
  }, 5000);
});

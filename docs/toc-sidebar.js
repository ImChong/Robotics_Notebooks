(function () {
  'use strict';
  var toggle = document.getElementById('sidebarToggle');
  var overlay = document.getElementById('sidebarOverlay');
  var sidebar = document.querySelector('.detail-toc-panel');
  if (!toggle || !sidebar) {
    if (toggle) toggle.style.display = 'none';
    return;
  }

  function syncToggle() {
    toggle.hidden = sidebar.hasAttribute('hidden');
  }
  syncToggle();
  if (typeof MutationObserver === 'function') {
    new MutationObserver(syncToggle).observe(sidebar, {
      attributes: true,
      attributeFilter: ['hidden']
    });
  }

  function open() {
    sidebar.classList.add('open');
    if (overlay) overlay.classList.add('show');
    document.body.style.overflow = 'hidden';
  }

  function close() {
    sidebar.classList.remove('open');
    if (overlay) overlay.classList.remove('show');
    if (document.body.style.overflow === 'hidden') {
      document.body.style.overflow = '';
    }
  }

  toggle.addEventListener('click', function (e) {
    e.stopPropagation();
    if (sidebar.classList.contains('open')) {
      close();
    } else {
      open();
    }
  });
  if (overlay) {
    overlay.addEventListener('click', close);
  }
  window.addEventListener('resize', function () {
    if (window.innerWidth > 1632 && sidebar.classList.contains('open')) {
      close();
    }
  });
  sidebar.addEventListener('click', function (e) {
    if (e.target && (e.target.tagName === 'A' || (e.target.closest && e.target.closest('a')))) {
      close();
    }
  });
})();

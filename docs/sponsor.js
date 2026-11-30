(function () {
  'use strict';

  var script = document.getElementById('sponsor-js') || document.currentScript;
  if (!script || !script.src) return;
  var assetBase = script.src.replace(/[^/]*$/, '');

  function notifyI18n(target) {
    if (typeof CustomEvent !== 'function') return;
    document.dispatchEvent(new CustomEvent('rn:i18n-refresh', { detail: target }));
  }

  function isDialogOpen(dialog) {
    return Boolean(dialog && (dialog.open || dialog.hasAttribute('open')));
  }

  function syncClosedHidden(dialog) {
    if (!dialog || dialog.hidden || isDialogOpen(dialog)) return;
    if (typeof window.getComputedStyle === 'function') {
      void window.getComputedStyle(dialog).opacity;
    }
    var anims = typeof dialog.getAnimations === 'function' ? dialog.getAnimations() : [];
    if (!anims.length || typeof Promise === 'undefined' || typeof Promise.allSettled !== 'function') {
      dialog.hidden = true;
      return;
    }
    Promise.allSettled(
      anims.map(function (anim) {
        return anim.finished;
      })
    ).then(function () {
      if (!isDialogOpen(dialog)) dialog.hidden = true;
    });
  }

  function isPointerOutsideDialog(dialog, event) {
    var rect = dialog.getBoundingClientRect();
    return (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    );
  }

  function openDialog(dialog) {
    if (!dialog) return;
    dialog.hidden = false;
    var qr = dialog.querySelector('.sponsor-qr');
    if (qr && !qr.getAttribute('src') && qr.getAttribute('data-src')) {
      qr.setAttribute('src', qr.getAttribute('data-src'));
    }
    if (!isDialogOpen(dialog)) {
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    }
    var closeBtn = dialog.querySelector('.sponsor-dialog-close');
    if (closeBtn) closeBtn.focus();
  }

  function closeDialog(dialog) {
    if (!dialog) return;
    if (isDialogOpen(dialog)) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
        syncClosedHidden(dialog);
      }
    }
    if (typeof dialog.showModal !== 'function') {
      var toggle = document.getElementById('sponsorToggle');
      if (toggle) toggle.focus();
    }
  }

  function ensureDialog() {
    var existing = document.getElementById('sponsorDialog');
    if (existing) return existing;

    var dialog = document.createElement('dialog');
    dialog.id = 'sponsorDialog';
    dialog.className = 'sponsor-dialog';
    dialog.setAttribute('closedby', 'any');
    dialog.setAttribute('aria-labelledby', 'sponsorDialogTitle');
    dialog.hidden = true;
    dialog.innerHTML =
      '<div class="sponsor-dialog-card">' +
        '<div class="sponsor-dialog-header">' +
          '<h2 id="sponsorDialogTitle" class="sponsor-dialog-title">赞助我</h2>' +
          '<p class="sponsor-dialog-hint">微信扫一扫，赞助支持作者</p>' +
        '</div>' +
        '<div class="sponsor-dialog-body">' +
          // 二维码 206 KB，弹窗默认关闭：点开时再赋 src，不随每个页面首屏下载
          '<img class="sponsor-qr" data-src="' + assetBase + 'sponsor/wechat-pay.png" alt="微信收款码" width="260" height="352" />' +
        '</div>' +
        '<div class="sponsor-dialog-actions">' +
          '<button type="button" class="btn-secondary sponsor-dialog-close" data-sponsor-close autofocus>关闭</button>' +
        '</div>' +
      '</div>';
    document.body.appendChild(dialog);
    notifyI18n(dialog);

    dialog.addEventListener('click', function (event) {
      if (event.target.closest('[data-sponsor-close]')) {
        closeDialog(dialog);
      }
    });

    if (!('closedBy' in dialog)) {
      var pressedOutside = false;
      dialog.addEventListener('pointerdown', function (event) {
        pressedOutside = isPointerOutsideDialog(dialog, event);
      });
      dialog.addEventListener('pointerup', function (event) {
        var releasedOutside = pressedOutside && isPointerOutsideDialog(dialog, event);
        pressedOutside = false;
        if (releasedOutside) {
          closeDialog(dialog);
        }
      });
      dialog.addEventListener('pointercancel', function () {
        pressedOutside = false;
      });
    }

    dialog.addEventListener('close', function () {
      syncClosedHidden(dialog);
    });
    if (typeof MutationObserver === 'function') {
      var mo = new MutationObserver(function () {
        if (!isDialogOpen(dialog)) syncClosedHidden(dialog);
      });
      mo.observe(dialog, { attributes: true, attributeFilter: ['open'] });
    }

    return dialog;
  }

  function init() {
    var headerRight = document.querySelector('.header-right');
    if (!headerRight || headerRight.querySelector('.sponsor-toggle')) return;

    var toggle = document.createElement('button');
    toggle.type = 'button';
    toggle.className = 'sponsor-toggle';
    toggle.id = 'sponsorToggle';
    toggle.setAttribute('aria-label', '赞助我');
    toggle.setAttribute('title', '赞助我');
    toggle.setAttribute('aria-haspopup', 'dialog');
    var coffeeSvg =
      (window.RNIcons && window.RNIcons.svg && window.RNIcons.svg('coffee')) ||
      '<svg class="ui-icon" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">' +
      '<path d="M3 6.2h7.6v3.9a3 3 0 0 1-3 3H6a3 3 0 0 1-3-3V6.2Z"/>' +
      '<path d="M10.6 7.3h1.3a1.7 1.7 0 0 1 0 3.4h-1.3M5.3 3.2c0 .7.6 1 .6 1.6M8.3 3.2c0 .7.6 1 .6 1.6"/>' +
      '</svg>';
    toggle.innerHTML = '<span class="sponsor-icon" aria-hidden="true">' + coffeeSvg + '</span>';

    headerRight.appendChild(toggle);
    notifyI18n(toggle);

    toggle.addEventListener('click', function () {
      openDialog(ensureDialog());
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();

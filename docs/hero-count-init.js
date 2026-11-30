/* 解析到数字后、首屏绘制前归零，避免「终值 → 0」闪跳；reduced-motion 保留终值 */
(function () {
  'use strict';
  try {
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  } catch (_err) { /* ignore */ }
  var ids = ['heroNodeCount', 'heroEdgeCount', 'heroMainRouteCount', 'heroDepthRouteCount', 'heroCompanyCount', 'heroLabCount'];
  for (var i = 0; i < ids.length; i += 1) {
    var el = document.getElementById(ids[i]);
    if (!el) continue;
    if (!el.getAttribute('data-fallback')) {
      el.setAttribute('data-fallback', String(el.textContent || '').trim());
    }
    el.textContent = '0';
    el.classList.add('is-count-pending');
  }
})();

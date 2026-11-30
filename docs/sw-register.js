(function () {
  'use strict';
  if (!('serviceWorker' in navigator)) return;

  var currentScript = document.currentScript;
  var mode = currentScript && currentScript.getAttribute('data-sw-mode');
  var swRegistered = false;

  function registerServiceWorker() {
    if (swRegistered) return;
    swRegistered = true;
    navigator.serviceWorker.register('sw.js').catch(function () {});
  }

  if (mode === 'deferred') {
    // 图谱页首屏要下载 1 MB 以上的数据：推迟到首屏就绪或 load 后 15s 再注册 SW，避免抢占带宽
    window.__rnRegisterSW = registerServiceWorker;
    window.addEventListener('load', function () {
      window.setTimeout(registerServiceWorker, 15000);
    }, { once: true });
    return;
  }

  if (document.readyState === 'complete') {
    registerServiceWorker();
  } else {
    window.addEventListener('load', registerServiceWorker, { once: true });
  }
})();

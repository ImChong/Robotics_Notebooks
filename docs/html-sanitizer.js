/* 统一 Markdown/UGC HTML 清理层：优先使用浏览器原生 Element.prototype.setHTML + Sanitizer API，
   其余环境回退到 DOMParser + 白名单树克隆，并注册 rn-html Trusted Types 策略。 */
(function (global) {
  'use strict';

  var ALLOWED_TAGS = new Set([
    'a', 'abbr', 'b', 'blockquote', 'br', 'caption', 'code', 'col', 'colgroup',
    'dd', 'del', 'details', 'div', 'dl', 'dt', 'em', 'figcaption', 'figure',
    'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'hr', 'i', 'img', 'input', 'kbd',
    'label', 'li', 'mark', 'ol', 'p', 'pre', 's', 'samp', 'section', 'aside',
    'small', 'source', 'span', 'strong', 'sub', 'summary', 'sup', 'table',
    'tbody', 'td', 'tfoot', 'th', 'thead', 'tr', 'u', 'ul', 'var', 'video', 'wbr'
  ]);

  var GLOBAL_ATTRS = new Set([
    'id', 'class', 'title', 'dir', 'lang', 'hidden', 'open', 'role', 'tabindex',
    'aria-label', 'aria-labelledby', 'aria-describedby', 'aria-hidden',
    'aria-readonly', 'aria-expanded', 'aria-controls', 'aria-current'
  ]);

  var ELEMENT_ATTRS = {
    a: new Set(['href', 'target', 'rel', 'download']),
    img: new Set(['src', 'srcset', 'alt', 'width', 'height', 'loading', 'decoding']),
    video: new Set(['src', 'poster', 'controls', 'autoplay', 'loop', 'muted', 'playsinline', 'preload', 'width', 'height']),
    source: new Set(['src', 'type', 'media']),
    th: new Set(['scope', 'colspan', 'rowspan', 'headers']),
    td: new Set(['colspan', 'rowspan', 'headers']),
    col: new Set(['span']),
    colgroup: new Set(['span']),
    ol: new Set(['start', 'reversed', 'type']),
    input: new Set(['type', 'checked', 'disabled'])
  };

  var URL_ATTRS = new Set(['href', 'src', 'poster']);
  var DANGEROUS_SCHEME_RE = /^(?:javascript|vbscript|data):/i;
  var SAFE_DATA_IMAGE_RE = /^data:image\/(?:png|jpeg|jpg|gif|webp|avif);base64,/i;
  var ENTITY_DECODE_RE = /&#x([0-9a-f]+);|&#(\d+);/gi;

  var cachedNativeSanitizer = null;
  var trustedPolicy = null;

  function decodeControlAndEntities(value) {
    var decoded = String(value || '').replace(ENTITY_DECODE_RE, function (_, hex, dec) {
      var code = hex ? parseInt(hex, 16) : parseInt(dec, 10);
      return Number.isFinite(code) && code > 0 ? String.fromCodePoint(code) : '';
    });
    var compact = '';
    for (var i = 0; i < decoded.length; i += 1) {
      if (decoded.charCodeAt(i) > 32) compact += decoded.charAt(i);
    }
    return compact;
  }

  function isSafeUrl(attrName, value, tagName) {
    var raw = String(value || '').trim();
    if (!raw) return true;
    var normalized = decodeControlAndEntities(raw);
    if (!DANGEROUS_SCHEME_RE.test(normalized)) return true;
    if (attrName === 'src' && tagName === 'img' && SAFE_DATA_IMAGE_RE.test(normalized)) {
      return true;
    }
    return false;
  }

  function isAllowedAttr(tagName, attrName, attrValue) {
    var lower = String(attrName || '').toLowerCase();
    if (!lower || lower.indexOf('on') === 0 || lower === 'srcdoc' || lower === 'style') {
      return false;
    }
    if (lower.indexOf('data-') === 0) {
      return true;
    }
    var allowed = GLOBAL_ATTRS.has(lower);
    if (!allowed && ELEMENT_ATTRS[tagName]) {
      allowed = ELEMENT_ATTRS[tagName].has(lower);
    }
    if (!allowed) return false;
    if (URL_ATTRS.has(lower)) {
      return isSafeUrl(lower, attrValue, tagName);
    }
    if (tagName === 'input' && lower === 'type') {
      return String(attrValue || '').toLowerCase() === 'checkbox';
    }
    return true;
  }

  function getNativeSanitizer() {
    if (cachedNativeSanitizer) return cachedNativeSanitizer;
    if (typeof global.Sanitizer !== 'function') return null;
    try {
      var sanitizer = new global.Sanitizer();
      ALLOWED_TAGS.forEach(function (tag) {
        try {
          sanitizer.allowElement(tag);
        } catch (_err) { /* ignore unsupported config shape */ }
      });
      GLOBAL_ATTRS.forEach(function (attr) {
        try {
          sanitizer.allowAttribute(attr);
        } catch (_err) { /* ignore */ }
      });
      Object.keys(ELEMENT_ATTRS).forEach(function (tag) {
        ELEMENT_ATTRS[tag].forEach(function (attr) {
          try {
            sanitizer.allowAttribute(attr);
          } catch (_err) { /* ignore */ }
        });
      });
      if (typeof sanitizer.removeElement === 'function') {
        ['script', 'style', 'iframe', 'object', 'embed', 'svg', 'math', 'form', 'base', 'meta', 'link'].forEach(function (tag) {
          try {
            sanitizer.removeElement(tag);
          } catch (_err) { /* ignore */ }
        });
      }
      if (typeof sanitizer.removeAttribute === 'function') {
        try {
          sanitizer.removeAttribute('style');
          sanitizer.removeAttribute('srcdoc');
        } catch (_err) { /* ignore */ }
      }
      if (typeof sanitizer.setDataAttributes === 'function') {
        sanitizer.setDataAttributes(true);
      }
      if (typeof sanitizer.removeUnsafe === 'function') {
        sanitizer.removeUnsafe();
      }
      cachedNativeSanitizer = sanitizer;
      return sanitizer;
    } catch (_err) {
      return null;
    }
  }

  function scrubElementTree(root) {
    if (!root || typeof root.querySelectorAll !== 'function') return;
    var dangerous = root.querySelectorAll('script, style, iframe, object, embed, svg, math, form, base, meta, link');
    for (var d = 0; d < dangerous.length; d += 1) {
      dangerous[d].remove();
    }
    var inputs = root.querySelectorAll('input');
    for (var i = 0; i < inputs.length; i += 1) {
      var input = inputs[i];
      if (String(input.getAttribute('type') || '').toLowerCase() !== 'checkbox') {
        input.remove();
        continue;
      }
      input.disabled = true;
    }
    var urlEls = root.querySelectorAll('[href], [src], [poster]');
    for (var j = 0; j < urlEls.length; j += 1) {
      var node = urlEls[j];
      var tag = node.tagName ? node.tagName.toLowerCase() : '';
      ['href', 'src', 'poster'].forEach(function (attr) {
        if (node.hasAttribute(attr) && !isSafeUrl(attr, node.getAttribute(attr), tag)) {
          node.removeAttribute(attr);
        }
      });
    }
  }

  function appendSanitizedNodes(sourceParent, targetParent, doc) {
    var children = sourceParent && sourceParent.childNodes ? sourceParent.childNodes : [];
    for (var i = 0; i < children.length; i += 1) {
      var node = children[i];
      if (!node) continue;
      if (node.nodeType === 3) {
        targetParent.appendChild(doc.createTextNode(node.nodeValue || ''));
        continue;
      }
      if (node.nodeType !== 1) continue;
      var tag = String(node.tagName || '').toLowerCase();
      if (!ALLOWED_TAGS.has(tag)) {
        if (tag === 'script' || tag === 'style' || tag === 'iframe' || tag === 'object' || tag === 'embed' || tag === 'svg' || tag === 'math') {
          continue;
        }
        appendSanitizedNodes(node, targetParent, doc);
        continue;
      }
      if (tag === 'input' && String(node.getAttribute('type') || '').toLowerCase() !== 'checkbox') {
        continue;
      }
      var cleanEl = doc.createElement(tag);
      var attrs = node.attributes || [];
      for (var j = 0; j < attrs.length; j += 1) {
        var attr = attrs[j];
        if (!attr) continue;
        if (isAllowedAttr(tag, attr.name, attr.value)) {
          cleanEl.setAttribute(attr.name.toLowerCase(), attr.value);
        }
      }
      if (tag === 'a' && cleanEl.getAttribute('target') === '_blank') {
        var rel = String(cleanEl.getAttribute('rel') || '').trim();
        var tokens = rel ? rel.split(/\s+/) : [];
        if (tokens.indexOf('noopener') === -1) tokens.push('noopener');
        if (tokens.indexOf('noreferrer') === -1) tokens.push('noreferrer');
        cleanEl.setAttribute('rel', tokens.join(' '));
      }
      appendSanitizedNodes(node, cleanEl, doc);
      targetParent.appendChild(cleanEl);
    }
  }

  function setWithDomParserFallback(el, html) {
    var doc = el && el.ownerDocument ? el.ownerDocument : document;
    var parsedDoc = null;
    if (typeof global.DOMParser === 'function') {
      parsedDoc = new global.DOMParser().parseFromString(String(html || ''), 'text/html');
    }
    var frag = doc.createDocumentFragment();
    if (parsedDoc && parsedDoc.body) {
      appendSanitizedNodes(parsedDoc.body, frag, doc);
    } else {
      frag.appendChild(doc.createTextNode(String(html || '')));
    }
    if (typeof el.replaceChildren === 'function') {
      el.replaceChildren(frag);
    } else {
      while (el.firstChild) el.removeChild(el.firstChild);
      el.appendChild(frag);
    }
  }

  function serializeElementInner(el) {
    if (!el) return '';
    return typeof el.innerHTML === 'string' ? el.innerHTML : '';
  }

  function sanitizeHtmlToString(html) {
    var raw = String(html == null ? '' : html);
    if (typeof document === 'undefined') return raw;
    var scratch = document.createElement('div');
    setMarkdownHtml(scratch, raw);
    return serializeElementInner(scratch);
  }

  function ensureTrustedTypesPolicy() {
    if (trustedPolicy) return trustedPolicy;
    if (!global.trustedTypes || typeof global.trustedTypes.createPolicy !== 'function') {
      return null;
    }
    try {
      trustedPolicy = global.trustedTypes.createPolicy('rn-html', {
        createHTML: function (input) {
          return sanitizeHtmlToString(input);
        }
      });
    } catch (_err) {
      trustedPolicy = null;
    }
    return trustedPolicy;
  }

  function adoptCleanedChildren(sourceRoot, el) {
    var doc = el && el.ownerDocument ? el.ownerDocument : document;
    var frag = doc.createDocumentFragment();
    while (sourceRoot && sourceRoot.firstChild) {
      var child = sourceRoot.firstChild;
      frag.appendChild(typeof doc.adoptNode === 'function' ? doc.adoptNode(child) : child);
    }
    if (typeof el.replaceChildren === 'function') {
      el.replaceChildren(frag);
    } else {
      while (el.firstChild) el.removeChild(el.firstChild);
      el.appendChild(frag);
    }
  }

  function setMarkdownHtml(el, html) {
    if (!el) return el;
    var raw = String(html == null ? '' : html);
    var sanitizer = getNativeSanitizer();
    if (sanitizer) {
      if (typeof global.Document !== 'undefined' && typeof global.Document.parseHTML === 'function') {
        try {
          // Document.parseHTML 在独立惰性文档中执行原生 Sanitizer，不会触发当前文档 CSP 对脏串中 on* 的误报
          var parsed = global.Document.parseHTML(raw, { sanitizer: sanitizer });
          if (parsed && parsed.body) {
            scrubElementTree(parsed.body);
            adoptCleanedChildren(parsed.body, el);
            return el;
          }
        } catch (_err) { /* fall through */ }
      }
      if (typeof el.setHTML === 'function') {
        try {
          if (typeof global.DOMParser === 'function') {
            var inertDoc = new global.DOMParser().parseFromString('', 'text/html');
            if (inertDoc && inertDoc.body && typeof inertDoc.body.setHTML === 'function') {
              inertDoc.body.setHTML(raw, { sanitizer: sanitizer });
              scrubElementTree(inertDoc.body);
              adoptCleanedChildren(inertDoc.body, el);
              return el;
            }
          }
          el.setHTML(raw, { sanitizer: sanitizer });
          scrubElementTree(el);
          return el;
        } catch (_err) { /* fall through to DOMParser sanitizer */ }
      }
    }
    setWithDomParserFallback(el, raw);
    return el;
  }

  function toTrustedHtml(html) {
    var policy = ensureTrustedTypesPolicy();
    if (policy && typeof policy.createHTML === 'function') {
      return policy.createHTML(String(html == null ? '' : html));
    }
    return sanitizeHtmlToString(html);
  }

  ensureTrustedTypesPolicy();

  global.RNSanitize = {
    setMarkdownHtml: setMarkdownHtml,
    sanitizeHtml: sanitizeHtmlToString,
    toTrustedHtml: toTrustedHtml,
    policy: trustedPolicy,
    supportsNativeSanitizer: typeof Element !== 'undefined' && typeof Element.prototype.setHTML === 'function' && typeof global.Sanitizer === 'function'
  };

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = global.RNSanitize;
  }
})(typeof window !== 'undefined' ? window : globalThis);

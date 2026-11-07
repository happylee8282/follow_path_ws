/*
 * dc-runtime.js — runs the dashboard's ".dc.html" components in a plain browser.
 *
 * Each dc/<Name>.dc.html file holds
 *   - a template inside <x-dc> … </x-dc>  ({{ path }} holes, <sc-if>, <sc-for>, <dc-import>)
 *   - <helmet> styles / font links
 *   - a logic class:  class Component extends DCLogic { renderVals() { … } }
 * This runtime parses those files and renders them with Preact (vendor/preact.min.js).
 * The .dc.html files are used as-is, so they can be swapped for newer exports.
 *
 * Pages:  #/Main (작업자 화면) · #/Status (장비 상태) · #/Debug (개발자 모드)
 * Props (demo switches) can be passed in the hash:  #/Main?scenario=작업 완료
 */
(function () {
  'use strict';

  var P = window.preact;
  var h = P.h;
  var PAGES = ['Main', 'Status', 'Debug'];
  var DEFAULT_PAGE = 'Main';

  // ---------------------------------------------------------------- loading
  var bundlePromise = null;
  function loadBundle() {
    if (window.DC_SOURCES) return Promise.resolve(window.DC_SOURCES);
    if (!bundlePromise) {
      bundlePromise = new Promise(function (resolve, reject) {
        var s = document.createElement('script');
        s.src = 'js/dc-bundle.js';
        s.onload = function () { resolve(window.DC_SOURCES || {}); };
        s.onerror = function () { reject(new Error('js/dc-bundle.js를 불러오지 못했어요')); };
        document.head.appendChild(s);
      });
    }
    return bundlePromise;
  }

  // served over http(s): read dc/<Name>.dc.html directly (edits show up on reload);
  // opened as a file (file://): fall back to the pre-built bundle
  function loadSource(name) {
    var viaFile = location.protocol === 'file:';
    var fromBundle = function () {
      return loadBundle().then(function (all) {
        if (all[name]) return all[name];
        throw new Error(name + '.dc.html 을 찾을 수 없어요');
      });
    };
    if (viaFile) return fromBundle();
    return fetch('dc/' + name + '.dc.html', { cache: 'no-store' })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.text(); })
      .catch(fromBundle);
  }

  // ---------------------------------------------------------------- parsing
  function decodeEntities(s) {
    return s.replace(/&#39;/g, "'").replace(/&quot;/g, '"').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
  }

  function parseFile(src) {
    var title = (src.match(/<title>([\s\S]*?)<\/title>/) || [])[1] || '';
    var sm = src.match(/<script type="text\/x-dc" data-dc-script([^>]*)>([\s\S]*?)<\/script>/);
    var dpm = sm && sm[1].match(/data-props='([^']*)'/);
    var props = {};
    if (dpm) props = JSON.parse(decodeEntities(dpm[1]));
    var a = src.indexOf('<x-dc>');
    var b = src.lastIndexOf('</x-dc>');
    var tpl = a >= 0 && b > a ? src.slice(a + 6, b) : '';
    var hm = tpl.match(/<helmet>([\s\S]*?)<\/helmet>/);
    tpl = tpl.replace(/<helmet>[\s\S]*?<\/helmet>/, '');
    return { title: title.trim(), script: sm ? sm[2] : '', props: props, helmet: hm ? hm[1] : '', tpl: tpl };
  }

  // {{ path }} → value lookup (dotted path, or a literal)
  function lookupFn(expr) {
    expr = expr.trim();
    if (expr === 'true') return function () { return true; };
    if (expr === 'false') return function () { return false; };
    if (expr === 'null') return function () { return null; };
    if (/^-?\d+(\.\d+)?$/.test(expr)) { var n = +expr; return function () { return n; }; }
    if (/^'[^']*'$|^"[^"]*"$/.test(expr)) { var lit = expr.slice(1, -1); return function () { return lit; }; }
    var path = expr.split('.');
    return function (ctx) {
      var v = ctx;
      for (var i = 0; i < path.length; i++) { if (v == null) return undefined; v = v[path[i]]; }
      return v;
    };
  }

  var HOLE = /\{\{\s*([^}]*?)\s*\}\}/g;
  var WHOLE = /^\{\{\s*([^}]*?)\s*\}\}$/;
  var str = function (v) { return v == null ? '' : String(v); };

  // attribute / text value: a whole-value hole keeps its raw type (function, number, boolean …); mixed text becomes a string
  function compileValue(text, keepRaw) {
    var whole = keepRaw && text.match(WHOLE);
    if (whole) return lookupFn(whole[1]);
    if (text.indexOf('{{') < 0) return function () { return text; };
    var parts = [];
    var last = 0;
    var m;
    HOLE.lastIndex = 0;
    while ((m = HOLE.exec(text))) {
      if (m.index > last) parts.push(text.slice(last, m.index));
      parts.push(lookupFn(m[1]));
      last = HOLE.lastIndex;
    }
    if (last < text.length) parts.push(text.slice(last));
    return function (ctx) {
      var out = '';
      for (var i = 0; i < parts.length; i++) out += typeof parts[i] === 'function' ? str(parts[i](ctx)) : parts[i];
      return out;
    };
  }

  function camel(s) { return s.replace(/-([a-z])/g, function (_, c) { return c.toUpperCase(); }); }

  // artboard links (Main.dc.html) become hash routes (#/Main)
  function routeHref(v) {
    if (typeof v !== 'string') return v;
    var m = v.match(/^(?:\.\/)?(?:[^#?]*\/)?([A-Za-z0-9_-]+)\.dc\.html(?:[?#].*)?$/);
    return m ? '#/' + m[1] : v;
  }

  function attrSpec(tag, el, name, value) {
    var lower = name.toLowerCase();
    if (lower.indexOf('on') === 0) {
      var ev = lower;
      // React-style onChange on text-like inputs fires on every keystroke → use the input event
      if (ev === 'onchange' && tag === 'input') {
        var type = (el.getAttribute('type') || 'text').toLowerCase();
        if (type !== 'checkbox' && type !== 'radio' && type !== 'file') ev = 'oninput';
      }
      if (ev === 'onchange' && tag === 'textarea') ev = 'oninput';
      return { name: ev, get: compileValue(value, true) };
    }
    if (lower === 'href') {
      var hf = compileValue(value, true);
      return { name: 'href', get: function (ctx) { return routeHref(hf(ctx)); } };
    }
    if ((lower === 'spellcheck' || lower === 'draggable') && !WHOLE.test(value)) {
      var b = value !== 'false';
      return { name: lower, get: function () { return b; } };
    }
    if (lower === 'readonly') return { name: 'readOnly', get: WHOLE.test(value) ? compileValue(value, true) : function () { return true; } };
    return { name: name, get: compileValue(value, true) };
  }

  // DOM (parsed template) → small render tree
  function build(parent) {
    var out = [];
    var kids = parent.childNodes;
    for (var i = 0; i < kids.length; i++) {
      var n = kids[i];
      if (n.nodeType === 3) {
        out.push({ k: 'text', get: compileValue(n.nodeValue, false) });
        continue;
      }
      if (n.nodeType !== 1) continue;
      var tag = n.localName;
      if (tag === 'sc-if') {
        out.push({ k: 'if', get: compileValue(n.getAttribute('value') || '', true), c: build(n) });
        continue;
      }
      if (tag === 'sc-for') {
        out.push({ k: 'for', get: compileValue(n.getAttribute('list') || '', true), as: n.getAttribute('as') || 'item', c: build(n) });
        continue;
      }
      if (tag === 'dc-import') {
        var props = [];
        for (var a = 0; a < n.attributes.length; a++) {
          var at = n.attributes[a];
          if (at.name === 'name' || at.name.indexOf('hint-') === 0) continue;
          props.push({ name: camel(at.name), get: compileValue(at.value, true) });
        }
        out.push({ k: 'import', name: n.getAttribute('name'), props: props });
        continue;
      }
      var attrs = [];
      for (var j = 0; j < n.attributes.length; j++) attrs.push(attrSpec(tag, n, n.attributes[j].name, n.attributes[j].value));
      out.push({ k: 'el', tag: tag, attrs: attrs, c: build(tag === 'template' ? n.content : n) });
    }
    return out;
  }

  function collectImports(nodes, acc) {
    acc = acc || [];
    nodes.forEach(function (n) {
      if (n.k === 'import' && acc.indexOf(n.name) < 0) acc.push(n.name);
      if (n.c) collectImports(n.c, acc);
    });
    return acc;
  }

  // ---------------------------------------------------------------- rendering
  var registry = {};

  function renderNodes(nodes, ctx, out) {
    for (var i = 0; i < nodes.length; i++) {
      var n = nodes[i];
      if (n.k === 'text') { out.push(n.get(ctx)); continue; }
      if (n.k === 'if') { if (n.get(ctx)) renderNodes(n.c, ctx, out); continue; }
      if (n.k === 'for') {
        var list = n.get(ctx);
        if (list && list.length) {
          for (var j = 0; j < list.length; j++) {
            var c = Object.create(ctx);
            c[n.as] = list[j];
            c.$index = j;
            renderNodes(n.c, c, out);
          }
        }
        continue;
      }
      if (n.k === 'import') {
        var C = registry[n.name];
        var props = {};
        n.props.forEach(function (p) { props[p.name] = p.get(ctx); });
        out.push(C ? h(C, props) : h('div', { style: 'padding:12px;color:#B42318' }, n.name + ' 컴포넌트를 불러오지 못했어요'));
        continue;
      }
      var attrs = {};
      for (var a = 0; a < n.attrs.length; a++) attrs[n.attrs[a].name] = n.attrs[a].get(ctx);
      var kids = [];
      renderNodes(n.c, ctx, kids);
      out.push(h(n.tag, attrs, kids));
    }
    return out;
  }

  var helmets = {};
  function injectHelmet(name, html) {
    if (helmets[name] || !html.trim()) return;
    helmets[name] = true;
    var box = document.createElement('template');
    box.innerHTML = html;
    Array.prototype.slice.call(box.content.childNodes).forEach(function (n) {
      if (n.nodeType !== 1) return;
      n.setAttribute('data-dc', name);
      document.head.appendChild(n);
    });
  }

  var loading = {};
  function loadComponent(name) {
    if (registry[name]) return Promise.resolve(registry[name]);
    if (loading[name]) return loading[name];
    loading[name] = loadSource(name).then(function (src) {
      var f = parseFile(src);
      injectHelmet(name, f.helmet);
      var holder = document.createElement('template');
      holder.innerHTML = f.tpl;
      var tree = build(holder.content);
      return Promise.all(collectImports(tree).map(loadComponent)).then(function () {
        function DCLogic(props, context) {
          P.Component.call(this, props, context);
          if (!this.state) this.state = {};
        }
        DCLogic.prototype = Object.create(P.Component.prototype);
        DCLogic.prototype.constructor = DCLogic;
        DCLogic.prototype.render = function () {
          var vals = typeof this.renderVals === 'function' ? this.renderVals() || {} : {};
          return h(P.Fragment, null, renderNodes(tree, vals, []));
        };
        var Comp = new Function('DCLogic', f.script + '\nreturn Component;')(DCLogic);
        var defaults = {};
        Object.keys(f.props).forEach(function (k) {
          if (f.props[k] && Object.prototype.hasOwnProperty.call(f.props[k], 'default')) defaults[k] = f.props[k].default;
        });
        Comp.defaultProps = defaults;
        Comp.dcTitle = f.title;
        Comp.dcProps = f.props;
        // js/live.js: 실데이터로 바꾸는 층 (dc 파일은 그대로, 여기서 상태·값·버튼을 감싼다)
        if (window.DCLive && window.DCLive.install) window.DCLive.install(name, Comp);
        registry[name] = Comp;
        return Comp;
      });
    });
    return loading[name];
  }

  // ---------------------------------------------------------------- pages
  function coerce(spec, v) {
    if (!spec) return v;
    if (spec.editor === 'boolean') return v === 'true' || v === '1';
    if (spec.editor === 'int' || spec.editor === 'float' || spec.editor === 'range') return Number(v);
    return v;
  }

  var root = document.getElementById('app');
  var current = '';

  function showError(err) {
    P.render(h('div', { style: 'max-width:640px;margin:48px auto;padding:24px;border-radius:16px;background:#FFF6F5;border:1px solid #E3A8A3;color:#7A1A12;font:16px/1.6 system-ui,sans-serif' },
      h('strong', null, '화면을 불러오지 못했어요'), h('div', null, String(err && err.message || err)),
      h('div', { style: 'margin-top:8px;font-size:14px;color:#4A5565' }, 'serve.py로 띄웠는지, dc 폴더에 .dc.html 파일이 있는지 확인해 주세요.')), root);
    if (window.console) console.error(err);
  }

  function route() {
    var hash = decodeURIComponent(location.hash.replace(/^#\/?/, ''));
    var q = hash.indexOf('?');
    var page = (q >= 0 ? hash.slice(0, q) : hash) || DEFAULT_PAGE;
    var query = q >= 0 ? hash.slice(q + 1) : '';
    var name = PAGES.filter(function (p) { return p.toLowerCase() === page.toLowerCase(); })[0] || DEFAULT_PAGE;
    var key = name + '?' + query;
    if (key === current) return;
    loadComponent(name).then(function (C) {
      var props = { key: key };
      new URLSearchParams(query).forEach(function (v, k) { props[k] = coerce(C.dcProps[k], v); });
      document.title = (C.dcTitle || '본딩 대시보드') + ' · 스마트 글라스 본딩';
      current = key;
      P.render(h(C, props), root);
      window.scrollTo(0, 0);
    }).catch(showError);
  }

  window.addEventListener('hashchange', route);
  route();
  // warm the other pages so switching is instant
  setTimeout(function () { PAGES.forEach(function (p) { loadComponent(p).catch(function () {}); }); }, 800);
})();

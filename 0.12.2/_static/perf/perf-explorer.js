/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Interactive TensorRT Edge-LLM performance explorer.
 *
 * Loads window.EDGELLM_PERF (perf-data.js, built by docs/perf/tools/build_site_data.py) and renders faceted filters
 * (model, precision, dataset, batch size first), a sortable table, a configuration comparison chart and an
 * across-releases trend chart. With no filter selected every result is shown. Filter state lives in the URL hash so a
 * view can be shared. No dependencies.
 */
(function () {
  'use strict';

  // ---------------------------------------------------------------- definitions
  var FILTERS = [
    {key: 'model', label: 'Model', field: 'model', primary: true},
    {key: 'precision', label: 'Precision', field: 'precision_primary', primary: true},
    {key: 'dataset', label: 'Dataset', field: 'dataset', primary: true},
    {key: 'batch', label: 'Batch size', field: 'batch', primary: true, numeric: true},
    {key: 'release', label: 'Release', field: 'release', versions: true},
    {key: 'hardware', label: 'Hardware', field: 'hardware', order: ['Jetson AGX Thor', 'Jetson AGX Orin 64GB', 'Jetson Orin NX 16GB',
      'Jetson Orin Nano 8GB', 'DGX Spark 128GB', 'DGX Spark 64GB', 'DGX Spark (GB10)']},
    {key: 'run_mode', label: 'Run mode', field: 'run_mode', order: ['Offline', 'Server']},
    {key: 'mode', label: 'Decoding mode', field: 'mode'},
    {key: 'bench', label: 'Benchmark', field: 'bench', names: {
      runtime: 'Runtime (llm_inference)', llm_bench: 'Component (llm_bench)', serving: 'Serving (AIPerf)',
      specdec: 'Speculative decoding sweep', vit: 'Visual encoder (llm_bench)'}},
    {key: 'kind', label: 'Kind', field: 'kind'}
  ];

  // Metric columns: higher = better unless lower is true.
  var BENCH_NAMES = FILTERS.filter(function (f) { return f.key === 'bench'; })[0].names;
  var METRICS = [
    {k: 'decode_tps', l: 'Decode (tok/s)', d: 1, tip: 'Generated tokens per second. Vanilla decoding: generation throughput. Speculative decoding: overall accepted-token throughput. Serving: 1000 / mean inter-token latency.'},
    {k: 'e2e_tps', l: 'E2E (tok/s)', d: 1, tip: 'End-to-end output throughput: all generated tokens divided by wall-clock time.'},
    {k: 'accept_len', l: 'AL', d: 2, tip: 'Acceptance length: average tokens accepted per speculative-decoding verify step (includes the bonus token). Higher is better.'},
    {k: 'accept_ratio', l: 'Acceptance rate', d: 3, tip: 'Fraction of the proposed draft tokens that were accepted.'},
    {k: 'prefill_tps', l: 'Prefill (tok/s)', d: 1, tip: 'Prompt tokens processed per second during prefill.'},
    {k: 'prefill_ms', l: 'Prefill (ms)', d: 1, lower: true, tip: 'Time to prefill the prompt of the listed number of tokens.'},
    {k: 'prefill_e2e_ms', l: 'Prefill E2E (ms)', d: 1, lower: true, tip: 'llm_bench prefill end-to-end time for the fixed sequence length.'},
    {k: 'ttft_ms', l: 'TTFT (ms)', d: 1, lower: true, tip: 'Serving only: mean time to first token measured by AIPerf for the listed input tokens. Includes request handling, so it is not pure prefill time.'},
    {k: 'gpu_mem_mb', l: 'GPU mem (MB)', d: 0, lower: true, tip: 'Peak GPU memory during inference.'}
  ];
  function metric(k) { return METRICS.filter(function (m) { return m.k === k; })[0]; }
  function mcol(k) { var m = metric(k); return {k: k, l: m.l, d: m.d, num: true, tip: m.tip, metric: true}; }
  var COLS = [
    {k: 'model', l: 'Model', core: true}, {k: 'hardware', l: 'Hardware', core: true}, {k: 'release', l: 'Release', core: true},
    {k: 'run_mode', l: 'Run mode', core: true},
    {k: 'mode', l: 'Mode', core: true}, {k: 'draft_config', l: 'Drafting config', tip: 'Speculative decoding settings of this run: tree top-K, draft steps and tokens verified per step. Top-K 1 is a linear chain.'},
    {k: 'precision', l: 'Precision', core: true}, {k: 'dataset', l: 'Dataset', core: true},
    {k: 'batch', l: 'Batch', core: true, num: true},
    mcol('decode_tps'), mcol('e2e_tps'), mcol('accept_len'), mcol('accept_ratio'),
    {k: 'prefill_tokens', l: 'Prefill tokens', d: 0, num: true, prefill: true, tip: 'Prompt length the prefill time refers to: the average over the dataset requests (avg), or the fixed sequence length of llm_bench (fixed).'},
    mcol('prefill_ms'), mcol('prefill_e2e_ms'), mcol('ttft_ms'), mcol('prefill_tps'), mcol('gpu_mem_mb'),
    {k: 'decode_past_kv', l: 'Past KV', d: 0, num: true, tip: 'llm_bench decode: KV cache length when decoding starts.'}
  ];
  // Fields shown only in the expanded row.
  var EXTRA_FIELDS = [
    {k: 'vit_tokens', l: 'Image tokens per run', d: 0}, {k: 'speedup', l: 'Speedup vs vanilla (×)', d: 2},
    {k: 'requests', l: 'Requests', d: 0}, {k: 'max_new_tokens', l: 'Max new tokens', d: 0}
  ];
  // Visual-encoder tab: llm_bench "visual" mode on one fixed image size per model.
  var VIT_COLS = [
    {k: 'model', l: 'Model', core: true}, {k: 'hardware', l: 'Hardware', core: true}, {k: 'release', l: 'Release', core: true},
    {k: 'precision', l: 'Precision', core: true}, {k: 'batch', l: 'Batch', core: true, num: true},
    {k: 'image_size', l: 'Image size (px)', core: true, tip: 'Height x width of the fixed benchmark image.'},
    {k: 'vit_images', l: 'Images', d: 0, num: true, core: true, tip: 'Images encoded per run (batch size x images per sample).'},
    {k: 'vit_tokens', l: 'Image tokens', d: 0, num: true, core: true, tip: 'Visual tokens produced per run at the fixed image size.'},
    {k: 'vit_ms', l: 'ViT time (ms)', d: 1, num: true, core: true, tip: 'End-to-end visual encoder time per run.'},
    {k: 'vit_tps', l: 'ViT (tok/s)', d: 1, num: true, core: true, metric: true, tip: 'Image tokens per second: image tokens / ViT time.'}
  ];
  // COCO runs of the runtime benchmark: the images differ in size, so the token count is an average per run.
  var VIT_COCO_COLS = [
    {k: 'model', l: 'Model', core: true}, {k: 'hardware', l: 'Hardware', core: true}, {k: 'release', l: 'Release', core: true},
    {k: 'precision', l: 'Precision', core: true}, {k: 'dataset', l: 'Dataset', core: true}, {k: 'batch', l: 'Batch', core: true, num: true},
    {k: 'vit_tokens', l: 'Image tokens (avg per run)', d: 0, num: true, core: true, tip: 'Average number of visual tokens the encoder processed per run on the COCO images.'},
    {k: 'vit_ms', l: 'ViT time (ms, avg)', d: 1, num: true, core: true, tip: 'Average visual encoder time per run.'},
    {k: 'vit_tps', l: 'ViT (tok/s)', d: 1, num: true, core: true, metric: true, tip: 'Image tokens per second: average image tokens / average ViT time.'}
  ];
  var HW_COLORS = {
    'Jetson AGX Thor': '#76b900', 'Jetson AGX Orin 64GB': '#2f7fd1', 'Jetson Orin NX 16GB': '#e0803a',
    'Jetson Orin Nano 8GB': '#9b5fc0', 'DGX Spark 128GB': '#d4478f', 'DGX Spark 64GB': '#17a2a2',
    'DGX Spark (GB10)': '#c9a400'
  };
  var SERIES_COLORS = ['#76b900', '#2f7fd1', '#e0803a', '#9b5fc0', '#d4478f', '#17a2a2', '#c9a400', '#8a948a',
    '#d9534f', '#5b8def', '#3ba776', '#a56b3f'];
  var PAGE = 50;
  var BAR_LIMIT = 30;
  var SERIES_LIMIT = 12;

  // ---------------------------------------------------------------- helpers
  function h(tag, attrs) {
    var el = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        var v = attrs[k];
        if (v === null || v === undefined || v === false) { return; }
        if (k === 'class') { el.className = v; }
        else if (k === 'text') { el.textContent = v; }
        else if (k.slice(0, 2) === 'on') { el.addEventListener(k.slice(2), v); }
        else { el.setAttribute(k, v === true ? '' : v); }
      });
    }
    for (var i = 2; i < arguments.length; i++) {
      var c = arguments[i];
      if (c === null || c === undefined || c === false) { continue; }
      el.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
    }
    return el;
  }
  function svg(tag, attrs) {
    var el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    Object.keys(attrs || {}).forEach(function (k) { el.setAttribute(k, attrs[k]); });
    for (var i = 2; i < arguments.length; i++) { if (arguments[i]) { el.appendChild(arguments[i]); } }
    return el;
  }
  function plural(n, w) { return n + ' ' + w + (n === 1 ? '' : 's'); }
  function vkey(v) { return (String(v).match(/\d+/g) || []).map(Number); }
  function vcmp(a, b) {
    var x = vkey(a), y = vkey(b);
    for (var i = 0; i < Math.max(x.length, y.length); i++) {
      var d = (x[i] || 0) - (y[i] || 0);
      if (d) { return d; }
    }
    return 0;
  }
  function fmt(v, d) {
    if (v === null || v === undefined) { return '–'; }
    return Number(v).toLocaleString('en-US', {minimumFractionDigits: d || 0, maximumFractionDigits: d || 0});
  }
  function decode(P) {
    var isStr = {};
    P.strings.forEach(function (f) { isStr[f] = true; });
    return P.rows.map(function (r, n) {
      var o = {_id: n};
      P.fields.forEach(function (f, i) {
        var v = r[i];
        o[f] = isStr[f] ? (v < 0 ? null : P.dicts[f][v]) : (v === undefined ? null : v);
      });
      return o;
    });
  }

  // ---------------------------------------------------------------- app
  function init(root, P, options) {
    options = options || {};
    var ROWS = decode(P);
    var state = {sel: {}, view: 'table', metric: 'decode_tps', sort: {k: null, dir: 1}, limit: PAGE, open: {}};
    FILTERS.forEach(function (f) { state.sel[f.key] = {}; });

    // distinct values per filter
    var values = {};
    FILTERS.forEach(function (f) {
      var seen = {};
      ROWS.forEach(function (r) { if (r[f.field] !== null) { seen[String(r[f.field])] = true; } });
      var list = Object.keys(seen);
      if (f.versions) { list.sort(function (a, b) { return vcmp(b, a); }); }
      else if (f.numeric) { list.sort(function (a, b) { return a - b; }); }
      else if (f.order) { list.sort(function (a, b) {
        var i = f.order.indexOf(a), j = f.order.indexOf(b);
        return (i < 0 ? 99 : i) - (j < 0 ? 99 : j) || a.localeCompare(b); }); }
      else { list.sort(function (a, b) { return a.toLowerCase() < b.toLowerCase() ? -1 : 1; }); }
      values[f.key] = list;
    });

    function label(f, v) { return f.names && f.names[v] ? f.names[v] : v; }
    function selected(f) { return Object.keys(state.sel[f.key]); }
    // The visual-encoder results have their own tab; every other tab shows the rest.
    function inScope(r) {
      if (state.view === 'vit') { return r.bench === 'vit' || (r.bench === 'runtime' && r.vit_ms !== null); }
      return r.bench !== 'vit';
    }
    function matches(r, skip) {
      if (!inScope(r)) { return false; }
      for (var i = 0; i < FILTERS.length; i++) {
        var f = FILTERS[i];
        if (f.key === skip) { continue; }
        var s = state.sel[f.key];
        if (Object.keys(s).length && !s[String(r[f.field])]) { return false; }
      }
      return true;
    }
    function results() { return ROWS.filter(function (r) { return matches(r, null); }); }

    // ---- URL hash
    function writeHash() {
      var parts = [];
      FILTERS.forEach(function (f) {
        var v = selected(f);
        if (v.length) { parts.push(f.key + '=' + v.map(encodeURIComponent).join('~')); }
      });
      if (state.view !== 'table') { parts.push('view=' + state.view); }
      if (state.metric !== 'decode_tps') { parts.push('metric=' + state.metric); }
      var hash = parts.length ? '#' + parts.join('&') : '';
      try { history.replaceState(null, '', location.pathname + location.search + hash); } catch (e) { /* ignore */ }
    }
    function readHash() {
      FILTERS.forEach(function (f) { state.sel[f.key] = {}; });
      var raw = (location.hash || '').replace(/^#/, '');
      if (raw.indexOf('=') < 0) { return; }
      raw.split('&').forEach(function (p) {
        var kv = p.split('='), k = kv[0], v = kv.slice(1).join('=');
        var f = FILTERS.filter(function (x) { return x.key === k; })[0];
        if (f) { v.split('~').forEach(function (x) { x = decodeURIComponent(x); if (values[f.key].indexOf(x) >= 0) { state.sel[f.key][x] = true; } }); }
        else if (k === 'view' && /^(table|compare|trend|vit)$/.test(v)) { state.view = v; }
        else if (k === 'metric' && METRICS.some(function (m) { return m.k === v; })) { state.metric = v; }
      });
    }

    // ---- skeleton
    root.textContent = '';
    root.classList.add('pf');
    var article = root.closest && root.closest('.bd-article-container');   // the theme limits article width; tables need the room
    if (article) { article.style.maxWidth = 'none'; article.style.width = '100%'; article.style.flex = '1 1 100%'; }
    var aside = document.querySelector('.bd-sidebar-secondary');   // empty when the page removes the secondary sidebar
    if (aside && !aside.textContent.trim()) { aside.style.display = 'none'; }
    var filterBox = h('div', {class: 'pf-filters', role: 'group', 'aria-label': 'Query'});
    var primaryRow = h('div', {class: 'pf-row pf-primary'});
    var moreRow = h('div', {class: 'pf-row pf-secondary'});
    filterBox.appendChild(primaryRow);
    filterBox.appendChild(moreRow);
    var chips = h('div', {class: 'pf-chips', 'aria-live': 'polite'});
    var summary = h('div', {class: 'pf-summary', role: 'status'});
    var tabs = h('div', {class: 'pf-tabs', role: 'tablist'});
    var metricSel = h('select', {'aria-label': 'Metric', onchange: function () { state.metric = this.value; render(); }});
    var toolbar = h('div', {class: 'pf-toolbar'}, tabs, h('label', {class: 'pf-metric'}, 'Metric ', metricSel));
    var view = h('div', {class: 'pf-view'});
    root.appendChild(filterBox);
    root.appendChild(chips);
    root.appendChild(summary);
    root.appendChild(toolbar);
    root.appendChild(view);

    // ---- filter dropdowns
    var panels = {};
    function closeAll(except) {
      Object.keys(panels).forEach(function (k) {
        if (panels[k] !== except) { panels[k].wrap.classList.remove('open'); panels[k].btn.setAttribute('aria-expanded', 'false'); }
      });
    }
    document.addEventListener('click', function (e) { if (!root.contains(e.target)) { closeAll(null); } });
    root.addEventListener('keydown', function (e) { if (e.key === 'Escape') { closeAll(null); } });

    FILTERS.forEach(function (f) {
      var btn = h('button', {type: 'button', class: 'pf-btn', 'aria-haspopup': 'listbox', 'aria-expanded': 'false'});
      var list = h('div', {class: 'pf-list', role: 'listbox', 'aria-multiselectable': 'true', 'aria-label': f.label});
      var search = values[f.key].length > 8 ? h('input', {type: 'search', class: 'pf-search', placeholder: 'Search ' + f.label.toLowerCase(),
        'aria-label': 'Search ' + f.label, oninput: function () {
          var q = this.value.toLowerCase();
          Array.prototype.forEach.call(list.children, function (li) { li.hidden = q && li.dataset.text.indexOf(q) < 0; });
        }}) : null;
      var items = {};
      values[f.key].forEach(function (v) {
        var cb = h('input', {type: 'checkbox', onchange: function () {
          if (this.checked) { state.sel[f.key][v] = true; } else { delete state.sel[f.key][v]; }
          state.limit = PAGE;
          render();
        }});
        var count = h('span', {class: 'pf-count'});
        var li = h('label', {class: 'pf-item', role: 'option', 'data-text': label(f, v).toLowerCase()}, cb, h('span', {class: 'pf-name', text: label(f, v)}), count);
        items[v] = {cb: cb, count: count, li: li};
        list.appendChild(li);
      });
      var wrap = h('div', {class: 'pf-filter' + (f.primary ? ' primary' : '')}, btn, h('div', {class: 'pf-panel'}, search, list,
        h('button', {type: 'button', class: 'pf-link', text: 'Clear ' + f.label.toLowerCase(), onclick: function () {
          state.sel[f.key] = {}; render(); }})));
      btn.addEventListener('click', function () {
        var open = !wrap.classList.contains('open');
        closeAll(wrap);
        wrap.classList.toggle('open', open);
        btn.setAttribute('aria-expanded', open ? 'true' : 'false');
        if (open && search) { search.focus(); }
      });
      panels[f.key] = {wrap: wrap, btn: btn, items: items, f: f};
      (f.primary ? primaryRow : moreRow).appendChild(wrap);
    });
    var clearAll = h('button', {type: 'button', class: 'pf-clear', text: 'Clear all', onclick: function () {
      FILTERS.forEach(function (f) { state.sel[f.key] = {}; });
      state.limit = PAGE; render(); }});
    moreRow.appendChild(clearAll);

    function updateFilters() {
      FILTERS.forEach(function (f) {
        var p = panels[f.key], counts = {};
        ROWS.forEach(function (r) { if (matches(r, f.key)) { var v = String(r[f.field]); counts[v] = (counts[v] || 0) + 1; } });
        Object.keys(p.items).forEach(function (v) {
          var it = p.items[v];
          it.cb.checked = !!state.sel[f.key][v];
          it.count.textContent = (counts[v] || 0).toLocaleString('en-US');
          it.li.classList.toggle('zero', !counts[v]);
        });
        var n = selected(f).length;
        p.btn.textContent = '';
        p.btn.appendChild(h('span', {class: 'pf-label', text: f.label}));
        p.btn.appendChild(h('span', {class: 'pf-value', text: n === 0 ? 'All' : (n === 1 ? label(f, selected(f)[0]) : n + ' selected')}));
        p.btn.classList.toggle('active', n > 0);
      });
    }
    function updateChips() {
      chips.textContent = '';
      FILTERS.forEach(function (f) {
        selected(f).forEach(function (v) {
          chips.appendChild(h('button', {type: 'button', class: 'pf-chip', title: 'Remove filter', 'aria-label': 'Remove ' + f.label + ' ' + label(f, v),
            onclick: function () { delete state.sel[f.key][v]; render(); }}, h('span', {class: 'pf-chip-k', text: f.label + ': '}), label(f, v), h('span', {'aria-hidden': 'true', text: ' ×'})));
        });
      });
    }

    // ---- views
    function metricsIn(rows) { return METRICS.filter(function (m) { return rows.some(function (r) { return r[m.k] !== null; }); }); }
    function sorted(rows) {
      var s = state.sort, out = rows.slice();
      var key = s.k;
      if (!key) {
        return out.sort(function (a, b) {
          return vcmp(b.release, a.release) || a.hardware.localeCompare(b.hardware) || a.model.localeCompare(b.model) ||
            a.mode.localeCompare(b.mode) || a.precision.localeCompare(b.precision) || a.dataset.localeCompare(b.dataset) || a.batch - b.batch;
        });
      }
      return out.sort(function (a, b) {
        var x = a[key], y = b[key];
        if (x === null && y === null) { return 0; }
        if (x === null) { return 1; }
        if (y === null) { return -1; }
        var c = key === 'release' ? vcmp(x, y) : (typeof x === 'number' ? x - y : String(x).localeCompare(String(y), undefined, {numeric: true}));
        return c * s.dir;
      });
    }
    function detailGrid(r) {
      var items = [['Release', r.release], ['Hardware', r.hardware], ['Model', r.model], ['Kind', r.kind], ['Mode', r.mode],
        ['Precision (base / draft / visual)', r.precision], ['Dataset', r.dataset], ['Run mode', r.run_mode], ['Drafting config', r.draft_config], ['Image size', r.image_size], ['Batch size', r.batch],
        ['Benchmark', BENCH_NAMES[r.bench] || r.bench], ['Source', r.source], ['Draft model', r.draft_model]];
      COLS.forEach(function (c) { if (c.d !== undefined && r[c.k] !== null) { items.push([c.l, fmt(r[c.k], c.d)]); } });
      EXTRA_FIELDS.forEach(function (c) { if (r[c.k] !== null && r[c.k] !== undefined) { items.push([c.l, fmt(r[c.k], c.d)]); } });
      var dl = h('dl', {class: 'pf-dl'});
      items.forEach(function (it) { if (it[1] !== null && it[1] !== undefined && it[1] !== '') { dl.appendChild(h('div', null, h('dt', {text: it[0]}), h('dd', {text: String(it[1])}))); } });
      return dl;
    }
    function detailRow(r, span) {
      return h('tr', {class: 'pf-detail'}, h('td', {colspan: String(span)}, detailGrid(r), options.detailExtra ? options.detailExtra(r, h) : null));
    }
    // Expand or collapse one row without re-rendering the table, so scroll position and keyboard focus stay put.
    function toggleRow(tr, r, span) {
      var open = !state.open[r._id];
      state.open[r._id] = open;
      tr.classList.toggle('open', open);
      tr.setAttribute('aria-expanded', open ? 'true' : 'false');
      if (open) { tr.parentNode.insertBefore(detailRow(r, span), tr.nextSibling); }
      else if (tr.nextSibling && tr.nextSibling.classList.contains('pf-detail')) { tr.parentNode.removeChild(tr.nextSibling); }
    }
    function renderVit(rows) {
      var fixed = rows.filter(function (r) { return r.bench === 'vit'; });
      var coco = rows.filter(function (r) { return r.bench !== 'vit'; });
      var out = h('div', null);
      if (fixed.length) {
        out.appendChild(h('h4', {class: 'pf-subtitle', text: 'Fixed image size (llm_bench visual mode)'}));
        out.appendChild(h('p', {class: 'pf-hint', text: 'One fixed image per model, so every row of a model encodes the same number of image tokens: 2,048 per image for Qwen3-VL, Qwen3.5 and Qwen3.6 at 1024x2048, 280 for Gemma 4 at 672x960, 768 for Nemotron Omni at 1024x2048. At batch size N the run encodes N images.'}));
        out.appendChild(renderTable(fixed, VIT_COLS));
      }
      if (coco.length) {
        out.appendChild(h('h4', {class: 'pf-subtitle', text: 'COCO images (runtime benchmark)'}));
        out.appendChild(h('p', {class: 'pf-hint', text: 'Visual encoder time measured inside the runtime benchmark on the COCO images. Image sizes vary, so image tokens are an average per run; compare rows of the same dataset only.'}));
        out.appendChild(renderTable(coco, VIT_COCO_COLS));
      }
      return out;
    }
    function renderTable(rows, colsDef) {
      var cols = (colsDef || COLS).filter(function (c) {
        return c.core || rows.some(function (r) { return r[c.k] !== null; });
      });
      var data = sorted(rows);
      var thead = h('tr');
      cols.forEach(function (c) {
        var active = state.sort.k === c.k;
        thead.appendChild(h('th', {scope: 'col', class: (c.num ? 'num' : '') + (active ? ' sorted' : ''), title: c.tip, 'aria-sort': active ? (state.sort.dir > 0 ? 'ascending' : 'descending') : 'none'},
          h('button', {type: 'button', class: 'pf-th', onclick: function () {
            if (state.sort.k === c.k) { state.sort.dir = -state.sort.dir; } else { state.sort = {k: c.k, dir: c.metric && !(METRICS.filter(function (m) { return m.k === c.k; })[0] || {}).lower ? -1 : 1}; }
            render(); }}, c.l, h('span', {class: 'pf-arrow', 'aria-hidden': 'true', text: active ? (state.sort.dir > 0 ? ' ▲' : ' ▼') : ''}))));
      });
      var tbody = h('tbody');
      data.slice(0, state.limit).forEach(function (r) {
        var open = !!state.open[r._id];
        var tr = h('tr', {class: 'pf-row-data' + (open ? ' open' : ''), tabindex: '0', 'aria-expanded': open ? 'true' : 'false',
          onclick: function () { toggleRow(tr, r, cols.length); },
          onkeydown: function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleRow(tr, r, cols.length); } }});
        cols.forEach(function (c) {
          var v = r[c.k];
          var td = h('td', {class: c.num ? 'num' : ''});
          if (c.k === 'hardware') { td.appendChild(h('span', {class: 'pf-dot', style: 'background:' + (HW_COLORS[v] || '#8a948a')})); td.appendChild(document.createTextNode(v)); }
          else if (c.prefill && v !== null) { td.textContent = fmt(v, 0) + (r.bench === 'llm_bench' ? ' (fixed)' : ' (avg)'); }
          else if (c.d !== undefined) { td.textContent = fmt(v, c.d); }
          else { td.textContent = v === null ? '–' : String(v); }
          tr.appendChild(td);
        });
        tbody.appendChild(tr);
        if (open) { tbody.appendChild(detailRow(r, cols.length)); }
      });
      var wrap = h('div', {class: 'pf-tablewrap'}, h('table', {class: 'pf-table'}, h('thead', null, thead), tbody));
      var out = h('div', null, wrap);
      if (data.length > state.limit) {
        out.appendChild(h('div', {class: 'pf-more'}, 'Showing ' + state.limit.toLocaleString('en-US') + ' of ' + data.length.toLocaleString('en-US') + ' results. ',
          h('button', {type: 'button', class: 'pf-link', text: 'Show ' + Math.min(PAGE, data.length - state.limit) + ' more', onclick: function () { state.limit += PAGE; render(); }}),
          ' ', h('button', {type: 'button', class: 'pf-link', text: 'Show all', onclick: function () { state.limit = data.length; render(); }})));
      }
      out.appendChild(h('p', {class: 'pf-hint', text: 'Select a row for all of its fields. Select a column heading to sort. Empty columns are hidden for the current query.'}));
      return out;
    }
    function metricDef() { return METRICS.filter(function (m) { return m.k === state.metric; })[0]; }
    function legendFor(hws) {
      var l = h('div', {class: 'pf-legend'});
      hws.forEach(function (s) { l.appendChild(h('span', {class: 'pf-leg'}, h('span', {class: 'pf-dot', style: 'background:' + (HW_COLORS[s] || '#8a948a')}), s)); });
      return l;
    }
    function renderCompare(rows) {
      var m = metricDef();
      var pool = rows.filter(function (r) { return r[m.k] !== null; });
      if (!pool.length) { return h('p', {class: 'pf-empty', text: 'No results with this metric. Pick another metric or loosen the query.'}); }
      pool.sort(function (a, b) { return m.lower ? a[m.k] - b[m.k] : b[m.k] - a[m.k]; });
      var shown = pool.slice(0, BAR_LIMIT), max = Math.max.apply(null, shown.map(function (r) { return r[m.k]; }));
      var hws = [];
      shown.forEach(function (r) { if (hws.indexOf(r.hardware) < 0) { hws.push(r.hardware); } });
      var list = h('ol', {class: 'pf-bars'});
      shown.forEach(function (r) {
        list.appendChild(h('li', null,
          h('div', {class: 'pf-bar-label'}, h('strong', {text: r.model}), h('span', {text: ' · ' + r.precision + ' · ' + r.mode + ' · batch ' + r.batch}),
            h('span', {class: 'pf-bar-sub', text: r.hardware + ' · ' + r.release + ' · ' + r.dataset + (r.prefill_tokens ? ' (' + r.prefill_tokens + '-token prompts)' : '')})),
          h('div', {class: 'pf-track'}, h('div', {class: 'pf-fill', style: 'width:' + Math.max(1, 100 * r[m.k] / max) + '%;background:' + (HW_COLORS[r.hardware] || '#8a948a')})),
          h('div', {class: 'pf-val', text: fmt(r[m.k], m.d)})));
      });
      return h('div', null,
        h('p', {class: 'pf-chart-title'}, m.l + (m.lower ? ' · lower is better' : ' · higher is better') + ' · ' + (pool.length > BAR_LIMIT ? 'top ' + BAR_LIMIT + ' of ' + pool.length.toLocaleString('en-US') : pool.length) + ' configurations'),
        legendFor(hws), list,
        pool.length > BAR_LIMIT ? h('p', {class: 'pf-hint', text: 'Narrow the query (model, precision, dataset, batch size) to compare a specific set of configurations.'}) : null);
    }
    function renderTrend(rows) {
      var m = metricDef();
      var groups = {}, collided = false;
      rows.forEach(function (r) {
        if (r[m.k] === null) { return; }
        var key = [r.hardware, r.model, r.precision, r.mode, r.batch, r.bench].join('|');
        var g = groups[key] = groups[key] || {rows: {}, ds: {}, pt: {}, r: r};
        if (g.rows[r.release] !== undefined) {   // same release measured with several prompt sets: keep the longest-prompt run
          collided = true;
          if ((r.prefill_tokens || 0) <= (g.pt[r.release] || 0)) { return; }
        }
        g.pt[r.release] = r.prefill_tokens || 0;
        g.rows[r.release] = r[m.k];
        g.ds[r.release] = r.dataset;
      });
      var all = Object.keys(groups).map(function (k) { return groups[k]; }).filter(function (g) { return Object.keys(g.rows).length >= 2; });
      var rels = [];
      all.forEach(function (g) { Object.keys(g.rows).forEach(function (rel) { if (rels.indexOf(rel) < 0) { rels.push(rel); } }); });
      rels.sort(vcmp);
      if (!all.length) {
        return h('p', {class: 'pf-empty', text: 'No configuration in the current query was measured in more than one release. Select a model, precision, hardware and batch size that exist in several releases, or choose a different metric.'});
      }
      all.sort(function (a, b) { return Object.keys(b.rows).length - Object.keys(a.rows).length || Math.max.apply(null, Object.keys(b.rows).map(function (x) { return b.rows[x]; })) - Math.max.apply(null, Object.keys(a.rows).map(function (x) { return a.rows[x]; })); });
      var capped = all.length > SERIES_LIMIT;
      all = all.slice(0, SERIES_LIMIT);
      var W = 760, H = 320, L = 64, R = 40, T = 16, B = 40;
      var ys = [];
      all.forEach(function (g) { Object.keys(g.rows).forEach(function (rel) { ys.push(g.rows[rel]); }); });
      var ymax = Math.max.apply(null, ys) * 1.08, ymin = 0;
      var step = Math.pow(10, Math.floor(Math.log10(ymax))), ticks = [];
      var nice = [1, 2, 2.5, 5, 10].map(function (x) { return x * step / 2; }).filter(function (x) { return ymax / x <= 6; })[0] || step;
      for (var t = 0; t <= ymax; t += nice) { ticks.push(t); }
      var X = function (i) { return L + (rels.length === 1 ? 0.5 : i / (rels.length - 1)) * (W - L - R); };
      var Y = function (v) { return T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B); };
      var s = svg('svg', {viewBox: '0 0 ' + W + ' ' + H, class: 'pf-svg', role: 'img', 'aria-label': m.l + ' across releases'});
      ticks.forEach(function (tv) {
        s.appendChild(svg('line', {x1: L, x2: W - R, y1: Y(tv), y2: Y(tv), class: 'pf-grid'}));
        var tx = svg('text', {x: L - 8, y: Y(tv) + 4, class: 'pf-axis', 'text-anchor': 'end'}); tx.textContent = fmt(tv, tv < 10 && tv % 1 ? 1 : 0); s.appendChild(tx);
      });
      rels.forEach(function (rel, i) {
        var tx = svg('text', {x: X(i), y: H - 14, class: 'pf-axis', 'text-anchor': 'middle'}); tx.textContent = rel; s.appendChild(tx);
      });
      var legend = h('ul', {class: 'pf-series'});
      all.forEach(function (g, gi) {
        var color = SERIES_COLORS[gi % SERIES_COLORS.length], pts = [];
        rels.forEach(function (rel, i) { if (g.rows[rel] !== undefined) { pts.push([X(i), Y(g.rows[rel]), rel, g.rows[rel]]); } });
        s.appendChild(svg('polyline', {points: pts.map(function (p) { return p[0] + ',' + p[1]; }).join(' '), fill: 'none', stroke: color, 'stroke-width': 2}));
        pts.forEach(function (p) {
          var c = svg('circle', {cx: p[0], cy: p[1], r: 4, fill: color});
          var title = svg('title'); title.textContent = g.r.model + ' · ' + g.r.precision + ' · ' + g.r.mode + ' · ' + g.r.hardware + ' · ' + p[2] + ' · ' + (g.ds[p[2]] || '') + ': ' + fmt(p[3], m.d) + ' ' + m.l;
          c.appendChild(title); s.appendChild(c);
        });
        legend.appendChild(h('li', null, h('span', {class: 'pf-dot', style: 'background:' + color}),
          h('strong', {text: g.r.model}), ' ' + g.r.precision + ' · ' + g.r.mode + ' · batch ' + g.r.batch + ' · ' + g.r.hardware));
      });
      return h('div', null, h('p', {class: 'pf-chart-title', text: m.l + ' by release' + (m.lower ? ' · lower is better' : ' · higher is better')}),
        h('div', {class: 'pf-svgwrap'}, s), legend,
        collided ? h('p', {class: 'pf-hint', text: 'Some releases measured a configuration with more than one prompt set (different prompt lengths). This chart uses the longest-prompt run for those releases; the table lists every run.'}) : null,
        capped ? h('p', {class: 'pf-hint', text: 'Showing ' + SERIES_LIMIT + ' of the configurations that span several releases. Narrow the query to see a specific set.'}) : null,
        h('p', {class: 'pf-hint', text: 'Releases ran on different software stacks. Treat differences across releases as indicative, not as a controlled comparison.'}));
    }


    function render() {
      var rows = results();
      updateFilters();
      updateChips();
      var models = {}, hws = {}, rels = {};
      rows.forEach(function (r) { models[r.model] = 1; hws[r.hardware] = 1; rels[r.release] = 1; });
      var active = FILTERS.some(function (f) { return selected(f).length; });
      summary.textContent = '';
      summary.appendChild(h('strong', {text: rows.length.toLocaleString('en-US')}));
      summary.appendChild(document.createTextNode(' of ' + ROWS.filter(inScope).length.toLocaleString('en-US') + ' results · ' + plural(Object.keys(models).length, 'model') + ' · ' +
        Object.keys(hws).length + ' hardware platform' + (Object.keys(hws).length === 1 ? '' : 's') + ' · ' + plural(Object.keys(rels).length, 'release') + (active ? '' : ' (no query: showing everything)')));
      // metric select
      var ms = metricsIn(rows.length ? rows : ROWS.filter(inScope));
      if (!ms.some(function (m) { return m.k === state.metric; }) && ms.length) { state.metric = ms[0].k; }
      metricSel.textContent = '';
      ms.forEach(function (m) { metricSel.appendChild(h('option', {value: m.k, selected: m.k === state.metric, text: m.l})); });
      // tabs
      tabs.textContent = '';
      [['table', 'Table'], ['compare', 'Compare configurations'], ['trend', 'Across releases'], ['vit', 'Visual encoder']].forEach(function (t) {
        tabs.appendChild(h('button', {type: 'button', role: 'tab', class: 'pf-tab' + (state.view === t[0] ? ' on' : ''), 'aria-selected': state.view === t[0] ? 'true' : 'false',
          onclick: function () { state.view = t[0]; render(); }, text: t[1]}));
      });
      toolbar.classList.toggle('no-metric', state.view === 'table' || state.view === 'vit');
      view.textContent = '';
      if (!rows.length) {
        view.appendChild(h('p', {class: 'pf-empty'}, 'No results match this query. ', h('button', {type: 'button', class: 'pf-link', text: 'Clear all filters', onclick: function () { clearAll.click(); }})));
      } else if (state.view === 'table') { view.appendChild(renderTable(rows)); }
      else if (state.view === 'vit') { view.appendChild(renderVit(rows)); }
      else if (state.view === 'compare') { view.appendChild(renderCompare(rows)); }
      else { view.appendChild(renderTrend(rows)); }
      writeHash();
    }

    readHash();
    window.addEventListener('hashchange', function () { readHash(); render(); });
    render();
    return {state: state, rows: ROWS, results: results, render: render};
  }

  function boot() {
    var root = document.getElementById('perf-explorer');
    if (!root || !window.EDGELLM_PERF) { return; }
    window.EdgeLLMPerf = init(root, window.EDGELLM_PERF, window.EDGELLM_PERF_OPTIONS);
  }
  if (typeof module !== 'undefined' && module.exports) { module.exports = {init: init, decode: decode, h: h}; }
  if (typeof window !== 'undefined') { window.EdgeLLMPerfBoot = boot; }   // for hosts that load the data asynchronously
  if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') { document.addEventListener('DOMContentLoaded', boot); } else { boot(); }
  }
})();

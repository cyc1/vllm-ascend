/* vLLM-Ascend KV Connector report interactions */
(function () {
  'use strict';

  /* ---------- Mermaid ---------- */
  function normalizeSvgSizes() {
    var svgs = document.querySelectorAll('.diagram .mermaid svg');
    Array.prototype.forEach.call(svgs, function (svg) {
      var viewBox = svg.viewBox && svg.viewBox.baseVal;
      if (!viewBox || !viewBox.width) return;

      /* Keep the diagram close to its natural size, but never wider than the
         card on desktop. Narrow screens keep a readable minimum and scroll. */
      var width = Math.ceil(viewBox.width);
      var container = svg.parentElement;
      var available = container ? container.clientWidth : 900;
      var maxWidth = Math.max(720, available);
      if (width > maxWidth) width = maxWidth;

      svg.setAttribute('width', String(width));
      svg.removeAttribute('height');
      svg.style.width = width + 'px';
      svg.style.maxWidth = 'none';
      svg.style.height = 'auto';
    });
  }

  function initMermaid() {
    if (typeof window.mermaid === 'undefined') return;

    window.mermaid.initialize({
      startOnLoad: false,
      theme: 'base',
      securityLevel: 'loose',
      fontFamily: "'Instrument Sans', 'PingFang SC', 'Microsoft YaHei', sans-serif",
      /* Keep the SVG at its natural size; the card scrolls horizontally
         instead of shrinking complex diagrams into unreadable text. */
      flowchart: { useMaxWidth: false, htmlLabels: true, curve: 'basis' },
      sequence: { useMaxWidth: false, wrap: true },
      class: { useMaxWidth: false },
      state: { useMaxWidth: false },
      er: { useMaxWidth: false },
      themeVariables: {
        primaryColor: '#16243a',
        primaryTextColor: '#e6edf7',
        primaryBorderColor: '#5aa9ff',
        secondaryColor: '#12302d',
        secondaryTextColor: '#e6edf7',
        secondaryBorderColor: '#4fd1c5',
        tertiaryColor: '#101826',
        tertiaryTextColor: '#e6edf7',
        tertiaryBorderColor: '#2a3a52',
        lineColor: '#7c8da6',
        textColor: '#e6edf7',
        mainBkg: '#121a28',
        nodeBorder: '#5aa9ff',
        clusterBkg: '#0f1724',
        clusterBorder: '#2a3a52',
        edgeLabelBackground: '#121a28',
        actorBkg: '#16243a',
        actorBorder: '#5aa9ff',
        actorTextColor: '#e6edf7',
        actorLineColor: '#5b6b82',
        signalColor: '#a9b8cc',
        signalTextColor: '#e6edf7',
        labelBoxBkgColor: '#16243a',
        labelBoxBorderColor: '#5aa9ff',
        labelTextColor: '#e6edf7',
        loopTextColor: '#e6edf7',
        noteBkgColor: '#2a2118',
        noteBorderColor: '#f0b35b',
        noteTextColor: '#f3e3c8',
        activationBkgColor: '#12302d',
        activationBorderColor: '#4fd1c5',
        sequenceNumberColor: '#ffffff',
        fontSize: '14px'
      }
    });

    var nodes = Array.prototype.slice.call(document.querySelectorAll('.mermaid'));
    if (!nodes.length) return;

    try {
      if (typeof window.mermaid.run === 'function') {
        var rendered = window.mermaid.run({ nodes: nodes });
        if (rendered && typeof rendered.then === 'function') {
          rendered.then(function () {
            normalizeSvgSizes();
          }).catch(function (error) {
            nodes.forEach(function (node) { node.classList.add('mermaid-error'); });
            if (window.console) console.warn('Mermaid render failed:', error);
          });
        } else {
          normalizeSvgSizes();
        }
      } else if (typeof window.mermaid.init === 'function') {
        window.mermaid.init(undefined, nodes);
        window.setTimeout(normalizeSvgSizes, 100);
      }
    } catch (error) {
      /* Keep the source visible if a diagram cannot be rendered. */
      nodes.forEach(function (node) { node.classList.add('mermaid-error'); });
      if (window.console) console.warn('Mermaid render failed:', error);
    }
  }

  /* ---------- Reading progress ---------- */
  function initProgress() {
    var bar = document.getElementById('progress');
    var topButton = document.getElementById('toTop');
    if (!bar) return;

    function update() {
      var scrollTop = window.scrollY || document.documentElement.scrollTop;
      var height = document.documentElement.scrollHeight - window.innerHeight;
      var ratio = height > 0 ? Math.min(1, Math.max(0, scrollTop / height)) : 0;
      bar.style.width = (ratio * 100).toFixed(2) + '%';

      if (topButton) {
        if (scrollTop > 640) topButton.classList.add('show');
        else topButton.classList.remove('show');
      }
    }

    window.addEventListener('scroll', update, { passive: true });
    window.addEventListener('resize', update);
    update();

    if (topButton) {
      topButton.addEventListener('click', function () {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });
    }
  }

  /* ---------- TOC active state ---------- */
  function initToc() {
    var links = Array.prototype.slice.call(document.querySelectorAll('#toc a'));
    if (!links.length || !('IntersectionObserver' in window)) return;

    var byId = {};
    links.forEach(function (link) {
      var id = link.getAttribute('href').replace('#', '');
      byId[id] = link;
    });

    var sections = Array.prototype.slice.call(document.querySelectorAll('section.chapter[id]'));
    if (!sections.length) return;

    function setActive(id) {
      links.forEach(function (link) { link.classList.remove('active'); });
      if (byId[id]) byId[id].classList.add('active');
    }

    var observer = new IntersectionObserver(function (entries) {
      var visible = entries
        .filter(function (entry) { return entry.isIntersecting; })
        .sort(function (a, b) { return a.boundingClientRect.top - b.boundingClientRect.top; });
      if (visible.length) setActive(visible[0].target.id);
    }, {
      rootMargin: '-18% 0px -68% 0px',
      threshold: 0
    });

    sections.forEach(function (section) { observer.observe(section); });

    /* Ensure the hash target is marked active on load. */
    if (window.location.hash) {
      var id = window.location.hash.replace('#', '');
      if (byId[id]) setActive(id);
    }
  }

  /* ---------- Diagram caption numbering fallback ---------- */
  function initFigureNumbers() {
    /* Captions already include explicit numbers; this keeps them in sync
       if figures are reordered during editing. */
    var figures = document.querySelectorAll('figure.diagram');
    figures.forEach(function (figure, index) {
      var caption = figure.querySelector('figcaption');
      if (!caption) return;
      var text = caption.textContent.trim();
      if (/^图\s*\d+/.test(text)) return;
      caption.textContent = '图 ' + (index + 1) + ' · ' + text;
    });
  }

  /* ---------- Lightweight JSON syntax highlighting ---------- */
  function escapeHtml(text) {
    return text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function highlightJson(text) {
    var re = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|([{}\[\],:])/g;
    var out = '';
    var last = 0;
    var match;
    while ((match = re.exec(text))) {
      out += escapeHtml(text.slice(last, match.index));
      if (match[1] !== undefined) {
        var isKey = !!match[2];
        out += '<span class="' + (isKey ? 'tok-key' : 'tok-str') + '">' + escapeHtml(match[1]) + '</span>';
        if (match[2]) out += '<span class="tok-punc">' + escapeHtml(match[2]) + '</span>';
      } else if (match[3] !== undefined) {
        out += '<span class="tok-bool">' + match[3] + '</span>';
      } else if (match[4] !== undefined) {
        out += '<span class="tok-num">' + match[4] + '</span>';
      } else if (match[5] !== undefined) {
        out += '<span class="tok-punc">' + match[5] + '</span>';
      }
      last = re.lastIndex;
    }
    out += escapeHtml(text.slice(last));
    return out;
  }

  function initCodeHighlight() {
    var blocks = document.querySelectorAll('pre.code-block[data-lang="json"]');
    Array.prototype.forEach.call(blocks, function (block) {
      if (block.dataset.highlighted === '1') return;
      block.innerHTML = '<code>' + highlightJson(block.textContent) + '</code>';
      block.dataset.highlighted = '1';
    });
  }

  function boot() {
    initMermaid();
    initCodeHighlight();
    initProgress();
    initToc();
    initFigureNumbers();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();

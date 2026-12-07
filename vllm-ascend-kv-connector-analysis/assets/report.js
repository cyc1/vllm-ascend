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
        primaryColor: '#e8f1fb',
        primaryTextColor: '#111827',
        primaryBorderColor: '#0b63c5',
        secondaryColor: '#e6f5f2',
        secondaryTextColor: '#111827',
        secondaryBorderColor: '#0b8f7d',
        tertiaryColor: '#f6f8fb',
        tertiaryTextColor: '#111827',
        tertiaryBorderColor: '#dfe4ec',
        lineColor: '#6b7a90',
        textColor: '#111827',
        mainBkg: '#ffffff',
        nodeBorder: '#0b63c5',
        clusterBkg: '#f8fafc',
        clusterBorder: '#dfe4ec',
        edgeLabelBackground: '#ffffff',
        actorBkg: '#e8f1fb',
        actorBorder: '#0b63c5',
        actorTextColor: '#111827',
        actorLineColor: '#8a99ad',
        signalColor: '#4b5a70',
        signalTextColor: '#111827',
        labelBoxBkgColor: '#e8f1fb',
        labelBoxBorderColor: '#0b63c5',
        labelTextColor: '#111827',
        loopTextColor: '#111827',
        noteBkgColor: '#fff8ed',
        noteBorderColor: '#a15c07',
        noteTextColor: '#111827',
        activationBkgColor: '#e6f5f2',
        activationBorderColor: '#0b8f7d',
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

  function boot() {
    initMermaid();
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

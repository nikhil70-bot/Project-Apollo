/**
 * SourceViewer.js
 * ---------------
 * Renders the full text content of a selected document with optional
 * character-offset highlighting.
 *
 * The content is displayed in a monospace pre-formatted block so that
 * tables, indentation, and line structure in source documents are
 * preserved exactly.
 *
 * Highlighting
 * ------------
 * ``highlightSpans(spans, focusIndex)`` accepts an array of
 * ``{ start, end, label }`` objects (character offsets into the raw
 * content) and re-renders the <pre> block with ``<mark>`` elements
 * wrapping each span.  ``scrollToSpan(focusIndex)`` smoothly scrolls
 * to the requested span.
 *
 * Multiple spans are supported simultaneously.  Overlapping spans are
 * handled by advancing past already-consumed characters.
 *
 * Usage
 * -----
 *   const viewer = new SourceViewer(
 *     document.getElementById('viewer-body'),
 *     document.getElementById('viewer-meta')
 *   );
 *   viewer.showDocument({ filename, content, character_count });
 *
 *   // Highlight several spans and scroll to the second one:
 *   viewer.highlightSpans(
 *     [{ start: 200, end: 450, label: 'E1' },
 *      { start: 800, end: 1100, label: 'E2' }],
 *     1          // scroll to E2
 *   );
 *
 *   viewer.clearHighlights();
 *   viewer.showLoading('report.txt');
 *   viewer.showEmpty();
 *   viewer.showError('Document not found.');
 */

export default class SourceViewer {
  /**
   * @param {HTMLElement} body    - The scrollable panel body.
   * @param {HTMLElement} metaEl  - Header subtitle element.
   */
  constructor(body, metaEl) {
    this.body = body;
    this.metaEl = metaEl;

    /** @type {string|null}  Raw document text for the currently displayed doc. */
    this._rawContent = null;

    /**
     * Active highlight spans.
     * Each entry: { start: number, end: number, label: string }
     * @type {Array<{start:number, end:number, label:string}>}
     */
    this._highlights = [];

    this.showEmpty();
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Render the full text of a document.  Clears any existing highlights.
   * @param {{ filename: string, content: string, character_count: number }} doc
   */
  showDocument(doc) {
    this._rawContent = doc.content;
    this._highlights = [];
    this._setMeta(doc.filename);

    this.body.innerHTML = `
      <div class="source-viewer">
        <div class="source-viewer__toolbar">
          <span class="source-viewer__filename">${this._esc(doc.filename)}</span>
          <span class="source-viewer__char-count">
            ${doc.character_count.toLocaleString()} chars
          </span>
        </div>
        <pre class="source-viewer__content" id="viewer-pre"></pre>
      </div>
    `;

    this._renderContent();
  }

  /**
   * Apply character-offset highlights to the currently displayed document
   * and smoothly scroll to the requested span.
   *
   * May be called immediately after ``showDocument`` or at any later time
   * (e.g. when new evidence is clicked without reloading the document).
   *
   * @param {Array<{start:number, end:number, label:string}>} spans
   *   Character-offset ranges to highlight.  Spans are sorted internally;
   *   caller order does not matter.
   * @param {number} [focusIndex=0]
   *   Index into ``spans`` identifying which highlight to scroll into view.
   */
  highlightSpans(spans, focusIndex = 0) {
    if (!this._rawContent) return;
    this._highlights = spans || [];
    this._renderContent();
    this._scrollToHighlight(focusIndex);
  }

  /**
   * Remove all highlights and re-render the plain document text.
   * No-op if no document is currently displayed.
   */
  clearHighlights() {
    if (!this._rawContent) return;
    this._highlights = [];
    this._renderContent();
  }

  /**
   * Show a loading state while a document is being fetched.
   * Clears raw content so stale highlights cannot be applied.
   * @param {string} [filename]  - Optional filename to display in the header.
   */
  showLoading(filename) {
    this._rawContent = null;
    this._highlights = [];
    this._setMeta(filename || '');
    this.body.innerHTML = `
      <div class="source-viewer">
        <div class="source-viewer__toolbar">
          <span class="source-viewer__filename">
            ${filename ? this._esc(filename) : 'Loading\u2026'}
          </span>
        </div>
        <div style="padding:16px">
          <div class="skeleton skeleton--line skeleton--full"></div>
          <div class="skeleton skeleton--line skeleton--full"></div>
          <div class="skeleton skeleton--line skeleton--mid"></div>
          <div class="skeleton skeleton--line skeleton--full"></div>
          <div class="skeleton skeleton--line skeleton--short"></div>
        </div>
      </div>
    `;
  }

  /** Show the default empty / no selection state. */
  showEmpty() {
    this._rawContent = null;
    this._highlights = [];
    this._setMeta('');
    this.body.innerHTML = `
      <div class="empty-state">
        <div class="empty-state__label">No document selected</div>
        <div class="empty-state__hint">
          Select a document from the index panel on the left
          to view its full content here.
        </div>
      </div>
    `;
  }

  /**
   * Show an error message inside the viewer body.
   * @param {string} message
   */
  showError(message) {
    this._rawContent = null;
    this._highlights = [];
    this._setMeta('');
    this.body.innerHTML = `
      <div style="padding:16px">
        <div class="alert alert--error">${this._esc(message)}</div>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // Private: content rendering
  // -------------------------------------------------------------------------

  /**
   * (Re-)populate the #viewer-pre element from _rawContent + _highlights.
   */
  _renderContent() {
    const pre = this.body.querySelector('#viewer-pre');
    if (!pre || this._rawContent === null) return;
    pre.innerHTML = this._buildHighlightedHtml(this._rawContent, this._highlights);
  }

  /**
   * Build an HTML string from ``content`` where each span in ``highlights``
   * is wrapped in a ``<mark class="src-highlight">`` element.
   *
   * Algorithm
   * ---------
   * 1. Sort spans by start position (ascending).
   * 2. Walk through the content character by character via a "cursor".
   * 3. Before each span: emit escaped plain text up to span.start.
   * 4. For the span itself: emit a <mark> with escaped span text.
   * 5. Advance cursor to span.end (skipping any overlap with previous span).
   * 6. After all spans: emit any remaining plain text.
   *
   * @param {string} content
   * @param {Array<{start:number, end:number, label:string}>} highlights
   * @returns {string} HTML string safe for innerHTML.
   */
  _buildHighlightedHtml(content, highlights) {
    if (!highlights || highlights.length === 0) {
      return this._esc(content);
    }

    const len = content.length;

    // Sort a copy so we don't mutate the caller's array.
    const sorted = [...highlights]
      .map((s, i) => ({ ...s, _idx: i }))         // preserve original index
      .sort((a, b) => a.start - b.start);

    let html = '';
    let cursor = 0;

    for (const span of sorted) {
      const spanStart = Math.max(0, Math.min(span.start, len));
      const spanEnd   = Math.max(spanStart, Math.min(span.end, len));

      // Skip spans entirely behind the cursor (absorbed by a previous span).
      if (spanEnd <= cursor) continue;

      // Plain text between cursor and this span.
      if (spanStart > cursor) {
        html += this._esc(content.slice(cursor, spanStart));
      }

      // The highlighted segment.
      const effectiveStart = Math.max(cursor, spanStart);
      const spanText = content.slice(effectiveStart, spanEnd);
      const label    = span.label ? this._esc(span.label) : '';

      html += `<mark class="src-highlight" data-label="${label}" data-idx="${span._idx}">` +
              this._esc(spanText) +
              `</mark>`;

      cursor = spanEnd;
    }

    // Remaining text after the last span.
    if (cursor < len) {
      html += this._esc(content.slice(cursor));
    }

    return html;
  }

  /**
   * Scroll the highlight whose ``data-idx`` matches ``focusIndex`` into
   * the centre of the viewer.
   *
   * Marks are rendered in start-position order (sorted inside
   * ``_buildHighlightedHtml``), but ``focusIndex`` is an index into the
   * *original* spans array before sorting.  The ``data-idx`` attribute
   * on each ``<mark>`` preserves that original index so the lookup is
   * order-independent.
   *
   * Uses requestAnimationFrame so the DOM is guaranteed to be updated
   * before the scroll is attempted.
   *
   * @param {number} focusIndex - Index in the original (unsorted) spans array.
   */
  _scrollToHighlight(focusIndex) {
    requestAnimationFrame(() => {
      const pre = this.body.querySelector('#viewer-pre');
      if (!pre) return;

      // Look up the mark by its original-array index stored in data-idx.
      const target =
        pre.querySelector(`.src-highlight[data-idx="${focusIndex}"]`) ||
        pre.querySelector('.src-highlight');   // fallback: first mark visible

      if (!target) return;
      target.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  }

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------

  _setMeta(text) {
    if (this.metaEl) this.metaEl.textContent = text;
  }

  /**
   * Escape HTML special characters.
   * @param {string} str
   * @returns {string}
   */
  _esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }
}

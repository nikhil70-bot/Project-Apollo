/**
 * DocumentExplorer.js
 * -------------------
 * Displays the list of documents currently held in the vector index.
 *
 * Each row shows:
 *   extension badge  |  filename  |  chunk count
 *
 * Clicking a row fires the onSelect callback so the SourceViewer
 * can load the full document text.
 *
 * Usage
 * -----
 *   const explorer = new DocumentExplorer(
 *     document.getElementById('explorer-body'),
 *     document.getElementById('explorer-meta')
 *   );
 *   explorer.onSelect = (filename) => { ... };
 *   explorer.update(documents);          // documents = [{filename, chunk_count}, ...]
 *   explorer.setActive('report.txt');    // highlight a specific row
 */

export default class DocumentExplorer {
  /**
   * @param {HTMLElement} body    - The scrollable panel body.
   * @param {HTMLElement} metaEl  - Header subtitle element.
   */
  constructor(body, metaEl) {
    this.body = body;
    this.metaEl = metaEl;
    /** @type {string|null} */
    this._activeFilename = null;
    /** @type {function(string): void} */
    this.onSelect = null;

    this._showEmpty();
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Render the document list.
   * @param {Array<{document_id: string, filename: string, chunk_count: number}>} documents
   */
  update(documents) {
    if (!documents || documents.length === 0) {
      this._showEmpty();
      return;
    }

    this._documents = documents;
    this._setMeta(`${documents.length} document${documents.length !== 1 ? 's' : ''}`);

    const items = documents
      .map(doc => this._renderItem(doc))
      .join('');

    this.body.innerHTML = `<ul class="doc-list" role="listbox" aria-label="Indexed documents">${items}</ul>`;

    // Attach click handlers
    this.body.querySelectorAll('.doc-list__item').forEach(el => {
      el.addEventListener('click', () => {
        const fn = el.dataset.filename;
        this.setActive(fn);
        if (typeof this.onSelect === 'function') {
          this.onSelect(fn);
        }
      });
    });
  }

  /**
   * Highlight the row for the given filename.
   * @param {string} filename
   */
  setActive(filename) {
    this._activeFilename = filename;
    this.body.querySelectorAll('.doc-list__item').forEach(el => {
      el.classList.toggle(
        'doc-list__item--active',
        el.dataset.filename === filename
      );
    });
  }

  /** Show a loading skeleton for the document list. */
  showLoading() {
    this._setMeta('');
    this.body.innerHTML = [1, 2].map(() => `
      <div style="display:flex;gap:8px;padding:8px 12px;align-items:center">
        <div class="skeleton" style="width:32px;height:18px;border-radius:3px"></div>
        <div class="skeleton skeleton--line" style="flex:1;height:13px"></div>
        <div class="skeleton" style="width:40px;height:13px"></div>
      </div>
    `).join('');
  }

  // -------------------------------------------------------------------------
  // Private: render helpers
  // -------------------------------------------------------------------------

  /**
   * Render a single document list item.
   * @param {{document_id: string, filename: string, chunk_count: number}} doc
   * @returns {string} HTML string.
   */
  _renderItem(doc) {
    const ext = this._extension(doc.filename);
    const isActive = doc.filename === this._activeFilename;
    const activeClass = isActive ? ' doc-list__item--active' : '';

    return `
      <li class="doc-list__item${activeClass}"
          data-filename="${this._esc(doc.filename)}"
          role="option"
          aria-selected="${isActive}"
          tabindex="0"
          title="${this._esc(doc.filename)}">
        <span class="doc-list__ext-badge ext-${this._esc(ext)}">${this._esc(ext)}</span>
        <span class="doc-list__name">${this._esc(doc.filename)}</span>
        <span class="doc-list__chunks">${doc.chunk_count} chunk${doc.chunk_count !== 1 ? 's' : ''}</span>
      </li>
    `;
  }

  _showEmpty() {
    this._setMeta('');
    this.body.innerHTML = `
      <div class="empty-state">
        <div class="empty-state__label">No documents indexed</div>
        <div class="empty-state__hint">
          Run the ingestion and indexing pipeline to populate
          the document index.
        </div>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // Utilities
  // -------------------------------------------------------------------------

  _setMeta(text) {
    if (this.metaEl) this.metaEl.textContent = text;
  }

  /**
   * Extract the lowercase file extension from a filename.
   * Returns 'txt' as the fallback.
   * @param {string} filename
   * @returns {string}
   */
  _extension(filename) {
    const match = filename.match(/\.([a-z0-9]+)$/i);
    return match ? match[1].toLowerCase() : 'txt';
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

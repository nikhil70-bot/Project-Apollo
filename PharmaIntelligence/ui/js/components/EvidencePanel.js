/**
 * EvidencePanel.js
 * ----------------
 * Displays the ranked evidence chunks that were retrieved before answer
 * generation.  Each card shows:
 *
 *   [E1] label  |  filename  |  score badge  |  char range
 *   excerpt text (full chunk)
 *
 * Score colouring
 * ---------------
 *   >= 0.45  → green  (high relevance)
 *   >= 0.25  → amber  (moderate)
 *   <  0.25  → grey   (low / marginal)
 *
 * Usage
 * -----
 *   const panel = new EvidencePanel(
 *     document.getElementById('evidence-body'),
 *     document.getElementById('evidence-meta')
 *   );
 *   panel.onEvidenceClick = (item, index) => { ... };
 *   panel.update(answerResponse.supporting_evidence);
 *   panel.setActiveCard(0);   // mark the first card as active
 *   panel.showLoading();
 *   panel.showEmpty();
 */

export default class EvidencePanel {
  /**
   * @param {HTMLElement} body    - The scrollable panel body.
   * @param {HTMLElement} metaEl  - Header subtitle element.
   */
  constructor(body, metaEl) {
    this.body = body;
    this.metaEl = metaEl;

    /**
     * Called when the user clicks an evidence card.
     * Receives the full evidence item object and its 0-based index.
     * @type {function(object, number): void}
     */
    this.onEvidenceClick = null;

    /** @type {Array<object>} Internal copy of the current evidence list. */
    this._evidence = [];

    this.showEmpty();
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Render a list of evidence items from the API response.
   * @param {Array<object>} evidence  - supporting_evidence array from /ask.
   */
  update(evidence) {
    if (!evidence || evidence.length === 0) {
      this._evidence = [];
      this.showEmpty();
      return;
    }

    this._evidence = evidence;
    this._setMeta(`${evidence.length} chunk${evidence.length !== 1 ? 's' : ''}`);

    const cards = evidence
      .map((item, idx) => this._renderCard(item, idx + 1))
      .join('');

    this.body.innerHTML = `<div class="evidence-list" id="evidence-list">${cards}</div>`;

    // Single delegated click handler on the list container.
    const list = this.body.querySelector('#evidence-list');
    list.addEventListener('click', (e) => {
      const card = e.target.closest('.evidence-card');
      if (!card) return;
      const idx = parseInt(card.dataset.idx, 10);
      if (isNaN(idx)) return;
      this.setActiveCard(idx);
      if (typeof this.onEvidenceClick === 'function') {
        this.onEvidenceClick(this._evidence[idx], idx);
      }
    });

    // Keyboard: Enter / Space activates the focused card.
    list.addEventListener('keydown', (e) => {
      if (e.key !== 'Enter' && e.key !== ' ') return;
      const card = e.target.closest('.evidence-card');
      if (!card) return;
      e.preventDefault();
      const idx = parseInt(card.dataset.idx, 10);
      if (isNaN(idx)) return;
      this.setActiveCard(idx);
      if (typeof this.onEvidenceClick === 'function') {
        this.onEvidenceClick(this._evidence[idx], idx);
      }
    });
  }

  /**
   * Mark a card as the active / selected item.
   * Removes the active class from any previously active card.
   * @param {number} idx  0-based index into the evidence list.
   */
  setActiveCard(idx) {
    this.body.querySelectorAll('.evidence-card').forEach(el => {
      el.classList.toggle('evidence-card--active', parseInt(el.dataset.idx, 10) === idx);
    });
  }

  /** Show the skeleton loading state. */
  showLoading() {
    this._evidence = [];
    this._setMeta('');
    this.body.innerHTML = [1, 2, 3].map(() => `
      <div class="evidence-card" style="margin-bottom:12px">
        <div class="evidence-card__header">
          <div class="skeleton skeleton--line" style="width:30px;height:18px"></div>
          <div class="skeleton skeleton--line" style="flex:1;height:14px"></div>
          <div class="skeleton skeleton--line" style="width:50px;height:18px"></div>
        </div>
        <div style="padding:12px">
          <div class="skeleton skeleton--line skeleton--full"></div>
          <div class="skeleton skeleton--line skeleton--full"></div>
          <div class="skeleton skeleton--line skeleton--mid"></div>
        </div>
      </div>
    `).join('');
  }

  /** Show the default empty state. */
  showEmpty() {
    this._evidence = [];
    this._setMeta('');
    this.body.innerHTML = `
      <div class="empty-state">
        <div class="empty-state__label">No evidence retrieved</div>
        <div class="empty-state__hint">
          Evidence chunks appear here after a query is submitted.
          Each card corresponds to a document passage ranked by
          semantic similarity.
        </div>
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // Private: render one evidence card
  // -------------------------------------------------------------------------

  /**
   * @param {object} item  - EvidenceItem from the API.
   * @param {number} rank  - 1-based display rank.
   * @returns {string} HTML string.
   */
  _renderCard(item, rank) {
    const idx        = rank - 1;
    const scoreClass = this._scoreClass(item.relevance_score);
    const scoreText  = item.relevance_score.toFixed(4);
    const posText    = `chars ${item.start_position}\u2013${item.end_position}`;

    return `
      <div class="evidence-card evidence-card--clickable"
           data-idx="${idx}"
           role="button"
           tabindex="0"
           title="Click to view in source document">
        <div class="evidence-card__header">
          <span class="evidence-card__label">[E${rank}]</span>
          <span class="evidence-card__filename"
                title="${this._esc(item.document_filename)}">
            ${this._esc(item.document_filename)}
          </span>
          <div class="evidence-card__meta">
            <span class="score-badge score-badge--${scoreClass}"
                  title="Cosine similarity: ${scoreText}">
              ${scoreText}
            </span>
            <span class="chunk-pos">${this._esc(posText)}</span>
          </div>
        </div>
        <pre class="evidence-card__excerpt">${this._esc(item.excerpt)}</pre>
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
   * Map a relevance score to a CSS modifier class.
   * @param {number} score
   * @returns {'high'|'mid'|'low'}
   */
  _scoreClass(score) {
    if (score >= 0.45) return 'high';
    if (score >= 0.25) return 'mid';
    return 'low';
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

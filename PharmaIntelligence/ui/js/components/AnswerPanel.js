/**
 * AnswerPanel.js
 * --------------
 * Displays the structured answer returned by the /ask endpoint.
 *
 * Sections rendered
 * -----------------
 *   Summary     – LLM answer_summary paragraph
 *   Key Findings – numbered list derived from key_findings[]
 *   Sources      – deduplicated document references
 *
 * Usage
 * -----
 *   const panel = new AnswerPanel(
 *     document.getElementById('answer-body'),
 *     document.getElementById('answer-meta')
 *   );
 *   panel.showLoading();
 *   panel.update(answerResponse);
 *   panel.showEmpty();
 *   panel.showError('Something went wrong.');
 */

export default class AnswerPanel {
  /**
   * @param {HTMLElement} body    - The scrollable panel body.
   * @param {HTMLElement} metaEl  - The subtitle element in the panel header.
   */
  constructor(body, metaEl) {
    this.body = body;
    this.metaEl = metaEl;
    this.showEmpty();
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Render a complete AnswerResponse from the API.
   * @param {object} data  - Parsed /ask JSON response.
   */
  update(data) {
    this._setMeta(
      `${data.retrieval_count} chunk(s) retrieved \u00b7 ${data.model_name} \u00b7 ${this._formatTime(data.generated_at)}`
    );

    this.body.innerHTML = `
      <div class="answer-panel">

        ${this._renderSummary(data.answer_summary)}

        ${data.key_findings && data.key_findings.length
          ? this._renderFindings(data.key_findings)
          : ''}

        ${data.supporting_sources && data.supporting_sources.length
          ? this._renderSources(data.supporting_sources)
          : ''}

      </div>
    `;
  }

  /** Show the skeleton loading state. */
  showLoading() {
    this._setMeta('');
    this.body.innerHTML = `
      <div class="answer-panel">
        <div class="answer-section-heading">Summary</div>
        <div class="skeleton skeleton--line skeleton--full"></div>
        <div class="skeleton skeleton--line skeleton--full"></div>
        <div class="skeleton skeleton--line skeleton--mid" style="margin-bottom:20px"></div>
        <div class="answer-section-heading">Key Findings</div>
        <div class="skeleton skeleton--line skeleton--full"></div>
        <div class="skeleton skeleton--line skeleton--full"></div>
        <div class="skeleton skeleton--line skeleton--short"></div>
      </div>
    `;
  }

  /** Show the default empty / awaiting state. */
  showEmpty() {
    this._setMeta('');
    this.body.innerHTML = `
      <div class="empty-state">
        <div class="empty-state__label">No analysis yet</div>
        <div class="empty-state__hint">
          Submit a query above to generate an evidence-backed answer
          from the indexed document collection.
        </div>
      </div>
    `;
  }

  /**
   * Show an error message inside the panel body.
   * @param {string} message
   */
  showError(message) {
    this._setMeta('');
    this.body.innerHTML = `
      <div class="alert alert--error">${this._esc(message)}</div>
    `;
  }

  // -------------------------------------------------------------------------
  // Private: render helpers
  // -------------------------------------------------------------------------

  _renderSummary(text) {
    return `
      <div>
        <div class="answer-section-heading">Summary</div>
        <p class="answer-summary">${this._esc(text)}</p>
      </div>
    `;
  }

  _renderFindings(findings) {
    const items = findings
      .map((f, i) => `
        <li class="findings-list__item">
          <span class="findings-list__num">${i + 1}.</span>
          <span>${this._esc(f)}</span>
        </li>
      `)
      .join('');

    return `
      <div>
        <div class="answer-section-heading">Key Findings</div>
        <ul class="findings-list">${items}</ul>
      </div>
    `;
  }

  _renderSources(sources) {
    const items = sources
      .map(s => `
        <li class="sources-list__item">
          <span class="sources-list__filename">${this._esc(s.document_filename)}</span>
          <span class="sources-list__chunks">${s.chunk_count} passage${s.chunk_count !== 1 ? 's' : ''} cited</span>
        </li>
      `)
      .join('');

    return `
      <div>
        <div class="answer-section-heading">Sources</div>
        <ul class="sources-list">${items}</ul>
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
   * Escape HTML special characters to prevent XSS.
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

  /**
   * Format an ISO timestamp to a short local time string.
   * @param {string} iso
   * @returns {string}
   */
  _formatTime(iso) {
    if (!iso) return '';
    try {
      return new Date(iso).toLocaleTimeString([], {
        hour: '2-digit', minute: '2-digit', second: '2-digit',
      });
    } catch (_) {
      return iso;
    }
  }
}

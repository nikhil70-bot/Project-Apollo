/**
 * QueryBar.js
 * -----------
 * Full-width natural language search bar.
 *
 * Usage
 * -----
 *   const bar = new QueryBar(document.getElementById('query-section'));
 *   bar.onSubmit = (query, k) => { ... };
 *   bar.setLoading(true);
 *   bar.setLoading(false);
 */

export default class QueryBar {
  /**
   * @param {HTMLElement} container  - The element to mount into.
   */
  constructor(container) {
    this.container = container;
    /** @type {function(string, number): void} */
    this.onSubmit = null;

    this._render();
    this._bindEvents();
  }

  // -------------------------------------------------------------------------
  // Private: render
  // -------------------------------------------------------------------------

  _render() {
    this.container.innerHTML = `
      <div class="query-bar" role="search">
        <input
          class="query-bar__input"
          id="query-input"
          type="text"
          autocomplete="off"
          spellcheck="false"
          placeholder="Enter a research question — e.g. What adverse events occurred in the clinical trial?"
          aria-label="Research query"
        />
        <label class="query-bar__k-label" for="k-select">Evidence chunks</label>
        <select class="query-bar__k-select" id="k-select" aria-label="Number of evidence chunks">
          <option value="3">3</option>
          <option value="5" selected>5</option>
          <option value="8">8</option>
          <option value="10">10</option>
        </select>
        <button class="query-bar__button" id="query-submit" type="button" aria-label="Submit query">
          <span class="query-bar__spinner" aria-hidden="true"></span>
          <span class="query-bar__btn-text">Run Query</span>
        </button>
      </div>
    `;

    this._input = this.container.querySelector('#query-input');
    this._kSelect = this.container.querySelector('#k-select');
    this._button = this.container.querySelector('#query-submit');
  }

  // -------------------------------------------------------------------------
  // Private: event binding
  // -------------------------------------------------------------------------

  _bindEvents() {
    this._button.addEventListener('click', () => this._submit());

    this._input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        this._submit();
      }
    });
  }

  _submit() {
    const query = this._input.value.trim();
    if (!query || this._loading) return;

    const k = parseInt(this._kSelect.value, 10);

    if (typeof this.onSubmit === 'function') {
      this.onSubmit(query, k);
    }
  }

  // -------------------------------------------------------------------------
  // Public API
  // -------------------------------------------------------------------------

  /**
   * Show or hide the loading state on the submit button.
   * @param {boolean} loading
   */
  setLoading(loading) {
    this._loading = loading;
    this._button.disabled = loading;
    this._button.classList.toggle('query-bar__button--loading', loading);
    this._input.disabled = loading;
  }

  /**
   * Programmatically set the query text (e.g. from history).
   * @param {string} text
   */
  setValue(text) {
    this._input.value = text;
  }

  /** Focus the text input. */
  focus() {
    this._input.focus();
  }
}

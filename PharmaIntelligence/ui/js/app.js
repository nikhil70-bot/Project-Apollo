/**
 * app.js
 * ------
 * Main application controller for the PharmaIntelligence research platform.
 *
 * Responsibilities
 * ----------------
 *   1. Mount all UI components into their DOM containers.
 *   2. Fetch initial health / status on load.
 *   3. Load the document index into the DocumentExplorer.
 *   4. Wire the QueryBar submit event to the /ask API.
 *   5. Propagate API responses to the AnswerPanel and EvidencePanel.
 *   6. Connect DocumentExplorer selection to the SourceViewer.
 *   7. Update the header status dot and footer metadata.
 *
 * Component wiring diagram
 * ------------------------
 *   QueryBar  ──onSubmit──►  askQuestion()
 *                                │
 *                    ┌───────────┴───────────┐
 *                    ▼                       ▼
 *              AnswerPanel            EvidencePanel
 *                                          │
 *                               onEvidenceClick
 *                                          │
 *                               ┌──────────┴──────────────┐
 *                               ▼                         ▼
 *                    fetchDocumentContent()      SourceViewer.highlightSpans()
 *
 *   DocumentExplorer  ──onSelect──►  fetchDocumentContent()
 *                                          │
 *                                          ▼
 *                                     SourceViewer (plain, no highlights)
 */

import { fetchHealth, askQuestion, fetchDocuments, fetchDocumentContent, ApiError }
  from '/ui/js/api.js';

import QueryBar          from '/ui/js/components/QueryBar.js';
import AnswerPanel       from '/ui/js/components/AnswerPanel.js';
import EvidencePanel     from '/ui/js/components/EvidencePanel.js';
import DocumentExplorer  from '/ui/js/components/DocumentExplorer.js';
import SourceViewer      from '/ui/js/components/SourceViewer.js';


// ---------------------------------------------------------------------------
// Bootstrap once the DOM is ready
// ---------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
  const app = new App();
  app.init();
});


// ---------------------------------------------------------------------------
// App controller
// ---------------------------------------------------------------------------

class App {
  constructor() {
    // DOM refs – header / footer
    this._statusDot     = document.getElementById('status-dot');
    this._statusLabel   = document.getElementById('status-label');
    this._footerMsg     = document.getElementById('footer-message');
    this._footerModel   = document.getElementById('footer-model');
    this._footerIndex   = document.getElementById('footer-index');

    // Instantiate components
    this._queryBar = new QueryBar(
      document.getElementById('query-section')
    );

    this._answerPanel = new AnswerPanel(
      document.getElementById('answer-body'),
      document.getElementById('answer-meta')
    );

    this._evidencePanel = new EvidencePanel(
      document.getElementById('evidence-body'),
      document.getElementById('evidence-meta')
    );

    this._docExplorer = new DocumentExplorer(
      document.getElementById('explorer-body'),
      document.getElementById('explorer-meta')
    );

    this._sourceViewer = new SourceViewer(
      document.getElementById('viewer-body'),
      document.getElementById('viewer-meta')
    );

    /**
     * Filename of the document currently loaded in SourceViewer.
     * Null means SourceViewer is empty/loading.
     * @type {string|null}
     */
    this._currentDocFilename = null;

    /**
     * All evidence items from the most recent query response.
     * Used to build highlight spans when an evidence card is clicked.
     * @type {Array<object>}
     */
    this._lastQueryEvidence = [];

    // Diagnostics DOM refs (footer row 2)
    this._diagRow      = document.getElementById('diag-row');
    this._diagModel    = document.getElementById('diag-model');
    this._diagChunks   = document.getElementById('diag-chunks');
    this._diagLatency  = document.getElementById('diag-latency');
    this._diagAvgScore = document.getElementById('diag-avgscore');
  }

  // -------------------------------------------------------------------------
  // Initialisation
  // -------------------------------------------------------------------------

  async init() {
    this._setStatus('loading', 'Connecting\u2026');

    // Wire events
    this._queryBar.onSubmit = (query, k) => this._handleQuery(query, k);
    this._docExplorer.onSelect = (filename) => this._handleDocSelect(filename);
    this._evidencePanel.onEvidenceClick = (item, idx) => this._handleEvidenceClick(item, idx);

    // Load health and documents in parallel
    await Promise.all([
      this._loadHealth(),
      this._loadDocuments(),
    ]);

    this._queryBar.focus();
  }

  // -------------------------------------------------------------------------
  // Health check
  // -------------------------------------------------------------------------

  async _loadHealth() {
    try {
      const health = await fetchHealth();

      if (health.ollama_available) {
        this._setStatus('ready', `Ready \u00b7 ${health.model_name}`);
      } else {
        this._setStatus('error', 'Ollama not available');
      }

      this._footerModel.textContent = health.model_name;
      this._footerIndex.textContent = health.index_size;
      this._setFooter(`Index loaded \u00b7 ${health.index_size} chunks`);

    } catch (err) {
      this._setStatus('error', 'API unreachable');
      this._setFooter(`Connection error: ${err.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // Document list
  // -------------------------------------------------------------------------

  async _loadDocuments() {
    this._docExplorer.showLoading();
    try {
      const result = await fetchDocuments();
      this._docExplorer.update(result.documents);
    } catch (err) {
      this._docExplorer.update([]);
      console.error('Failed to load documents:', err);
    }
  }

  // -------------------------------------------------------------------------
  // Query → Answer + Evidence
  // -------------------------------------------------------------------------

  /**
   * @param {string} query
   * @param {number} k
   */
  async _handleQuery(query, k) {
    this._queryBar.setLoading(true);
    this._answerPanel.showLoading();
    this._evidencePanel.showLoading();
    this._setStatus('loading', 'Running query\u2026');
    this._setFooter(`Querying: "${this._truncate(query, 60)}"\u2026`);

    const queryStart = performance.now();

    try {
      const response = await askQuestion(query, k);
      const latencyMs = performance.now() - queryStart;

      this._answerPanel.update(response);
      this._evidencePanel.update(response.supporting_evidence);

      // Store evidence for use when cards are clicked later.
      this._lastQueryEvidence = response.supporting_evidence || [];

      // Clear any stale highlights in the source viewer now that results changed.
      this._sourceViewer.clearHighlights();
      this._currentDocFilename = null;

      const srcCount = response.supporting_sources.length;
      const evCount  = response.supporting_evidence.length;
      this._setStatus('ready', `Ready \u00b7 ${response.model_name}`);
      this._setFooter(
        `Answer generated \u00b7 ${evCount} evidence chunk${evCount !== 1 ? 's' : ''} \u00b7 ` +
        `${srcCount} source document${srcCount !== 1 ? 's' : ''}`
      );
      this._updateDiagnostics(response, latencyMs);

    } catch (err) {
      const msg = err instanceof ApiError
        ? `API error ${err.status}: ${err.message}`
        : `Unexpected error: ${err.message}`;

      this._answerPanel.showError(msg);
      this._evidencePanel.showEmpty();
      this._setStatus('error', 'Query failed');
      this._setFooter(msg);

    } finally {
      this._queryBar.setLoading(false);
    }
  }

  // -------------------------------------------------------------------------
  // Document selection → Source Viewer  (plain, no highlights)
  // -------------------------------------------------------------------------

  /**
   * @param {string} filename
   */
  async _handleDocSelect(filename) {
    this._sourceViewer.showLoading(filename);
    this._currentDocFilename = null;
    this._setFooter(`Loading document: ${filename}\u2026`);

    try {
      const doc = await fetchDocumentContent(filename);
      this._sourceViewer.showDocument(doc);
      this._currentDocFilename = filename;
      this._setFooter(`Viewing: ${filename} \u00b7 ${doc.character_count.toLocaleString()} chars`);
    } catch (err) {
      const msg = err instanceof ApiError
        ? `Could not load document: ${err.message}`
        : `Error: ${err.message}`;
      this._sourceViewer.showError(msg);
      this._setFooter(msg);
    }
  }

  // -------------------------------------------------------------------------
  // Evidence click → highlight in Source Viewer
  // -------------------------------------------------------------------------

  /**
   * Handle a click on an evidence card.
   *
   * Steps
   * -----
   * 1. Collect all evidence items for the same document so all their spans
   *    are shown simultaneously.
   * 2. If the document is not already visible, load it first.
   * 3. Build highlight spans from start_position / end_position.
   * 4. Pass spans to SourceViewer, scrolling to the clicked span.
   * 5. Sync the DocumentExplorer active state.
   *
   * @param {object} item  - The clicked EvidenceItem from the API.
   * @param {number} idx   - 0-based index of the clicked item in the full list.
   */
  async _handleEvidenceClick(item, idx) {
    const filename = item.document_filename;

    // --- Build spans for ALL evidence from this document -----------------
    // Include every evidence item that belongs to the same file so they are
    // all highlighted at once, and the user can see context.
    const docsEvidence = this._lastQueryEvidence
      .map((ev, i) => ({ ev, originalIdx: i }))
      .filter(({ ev }) => ev.document_filename === filename);

    const spans = docsEvidence.map(({ ev, originalIdx }) => ({
      start: ev.start_position,
      end:   ev.end_position,
      label: `E${originalIdx + 1}`,
    }));

    // 0-based index within the sorted spans for the clicked item.
    // We sort spans by start position inside SourceViewer, so match by start.
    const focusIndex = docsEvidence.findIndex(({ ev }) =>
      ev.start_position === item.start_position &&
      ev.end_position   === item.end_position
    );

    // --- Load document if not already showing ----------------------------
    if (this._currentDocFilename !== filename) {
      this._sourceViewer.showLoading(filename);
      this._currentDocFilename = null;
      this._setFooter(`Loading ${filename}\u2026`);

      try {
        const doc = await fetchDocumentContent(filename);
        this._sourceViewer.showDocument(doc);
        this._currentDocFilename = filename;
      } catch (err) {
        const msg = err instanceof ApiError
          ? `Could not load document: ${err.message}`
          : `Error: ${err.message}`;
        this._sourceViewer.showError(msg);
        this._setFooter(msg);
        return;
      }
    }

    // --- Apply highlights + scroll ---------------------------------------
    this._sourceViewer.highlightSpans(spans, Math.max(0, focusIndex));

    // Sync the explorer list so it marks the document row as active.
    this._docExplorer.setActive(filename);

    this._setFooter(
      `Viewing: ${filename} \u00b7 ` +
      `${spans.length} passage${spans.length !== 1 ? 's' : ''} highlighted \u00b7 ` +
      `scrolled to E${idx + 1}`
    );
  }

  // -------------------------------------------------------------------------
  // Status / footer helpers
  // -------------------------------------------------------------------------

  /**
   * Update the header status indicator.
   * @param {'idle'|'ready'|'loading'|'error'} state
   * @param {string} label
   */
  _setStatus(state, label) {
    this._statusDot.className = `status-dot status-dot--${state}`;
    this._statusLabel.textContent = label;
  }

  /**
   * Update the footer message text.
   * @param {string} msg
   */
  _setFooter(msg) {
    if (this._footerMsg) {
      this._footerMsg.textContent = msg;
    }
  }

  /**
   * Truncate a string to maxLen characters.
   * @param {string} str
   * @param {number} maxLen
   * @returns {string}
   */
  _truncate(str, maxLen) {
    return str.length <= maxLen ? str : str.slice(0, maxLen) + '\u2026';
  }

  // -------------------------------------------------------------------------
  // Query diagnostics
  // -------------------------------------------------------------------------

  /**
   * Populate the footer diagnostics row after a successful query.
   * @param {object} response  - The /ask API response object.
   * @param {number} latencyMs - Elapsed time in milliseconds (from performance.now()).
   */
  _updateDiagnostics(response, latencyMs) {
    if (!this._diagRow) return;

    // Model name
    this._diagModel.textContent = response.model_name || '\u2014';

    // Chunks retrieved (number of evidence items returned)
    const chunks = Array.isArray(response.supporting_evidence)
      ? response.supporting_evidence.length
      : (response.retrieval_count ?? '\u2014');
    this._diagChunks.textContent = chunks;

    // Latency formatted as e.g. "1 234 ms" or "12.3 s"
    if (latencyMs >= 10_000) {
      this._diagLatency.textContent = `${(latencyMs / 1000).toFixed(1)} s`;
    } else {
      this._diagLatency.textContent = `${Math.round(latencyMs).toLocaleString()} ms`;
    }

    // Average similarity score across retrieved evidence
    const scores = (response.supporting_evidence || [])
      .map(e => e.relevance_score)
      .filter(s => typeof s === 'number' && isFinite(s));
    if (scores.length > 0) {
      const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
      this._diagAvgScore.textContent = avg.toFixed(3);
    } else {
      this._diagAvgScore.textContent = '\u2014';
    }

    // Reveal the diagnostics row
    this._diagRow.removeAttribute('hidden');
  }
}

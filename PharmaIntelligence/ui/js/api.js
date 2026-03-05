/**
 * api.js
 * ------
 * Typed fetch wrapper for the PharmaIntelligence backend API.
 *
 * All functions return parsed JSON or throw an ApiError on failure.
 * Callers should catch ApiError to display user-facing messages.
 */

// ---------------------------------------------------------------------------
// API base URL – same origin when served by FastAPI
// ---------------------------------------------------------------------------

const BASE_URL = '';   // relative – works whether served at / or localhost:8000


// ---------------------------------------------------------------------------
// Error type
// ---------------------------------------------------------------------------

export class ApiError extends Error {
  /**
   * @param {string} message  - Human-readable description.
   * @param {number} status   - HTTP status code (0 = network error).
   */
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}


// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/**
 * Perform a GET request and return parsed JSON.
 * @param {string} path         - URL path, e.g. '/ask'.
 * @param {Record<string,any>}  - Query parameters.
 * @returns {Promise<any>}
 */
async function get(path, params = {}) {
  const url = new URL(BASE_URL + path, window.location.origin);
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null) {
      url.searchParams.set(key, String(value));
    }
  }

  let response;
  try {
    response = await fetch(url.toString());
  } catch (networkErr) {
    throw new ApiError(`Network error: ${networkErr.message}`, 0);
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const body = await response.json();
      if (body?.detail) detail = body.detail;
    } catch (_) {
      /* ignore parse errors on error bodies */
    }
    throw new ApiError(detail, response.status);
  }

  return response.json();
}


// ---------------------------------------------------------------------------
// Public API functions
// ---------------------------------------------------------------------------

/**
 * Check API / engine health.
 *
 * @returns {Promise<{
 *   status: string,
 *   model_name: string,
 *   index_size: number,
 *   documents_directory: string,
 *   ollama_available: boolean
 * }>}
 */
export async function fetchHealth() {
  return get('/health');
}


/**
 * Submit a natural language query and receive a structured answer.
 *
 * @param {string} query   - Natural language question.
 * @param {number} [k=5]   - Number of evidence chunks to retrieve.
 *
 * @returns {Promise<{
 *   query: string,
 *   answer_summary: string,
 *   key_findings: string[],
 *   supporting_sources: Array<{document_id, document_filename, chunk_count}>,
 *   supporting_evidence: Array<{
 *     chunk_id, document_id, document_filename,
 *     chunk_index, start_position, end_position,
 *     relevance_score, excerpt
 *   }>,
 *   model_name: string,
 *   retrieval_count: number,
 *   generated_at: string
 * }>}
 */
export async function askQuestion(query, k = 5) {
  return get('/ask', { query, k });
}


/**
 * Retrieve the list of all indexed documents.
 *
 * @returns {Promise<{
 *   documents: Array<{document_id, filename, chunk_count}>,
 *   total: number
 * }>}
 */
export async function fetchDocuments() {
  return get('/documents');
}


/**
 * Fetch the full text content of a document by filename.
 *
 * @param {string} filename  - Exact filename as returned by /documents.
 *
 * @returns {Promise<{
 *   filename: string,
 *   content: string,
 *   character_count: number
 * }>}
 */
export async function fetchDocumentContent(filename) {
  return get('/document', { filename });
}

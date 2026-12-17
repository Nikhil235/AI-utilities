(() => {
  const TOOL_META = {
    summarize: {
      title: 'Summarize',
      endpoint: 'POST /v1/summarize',
      path: '/v1/summarize',
      btn: 'Run Summarize',
    },
    translate: {
      title: 'Translate',
      endpoint: 'POST /v1/translate',
      path: '/v1/translate',
      btn: 'Run Translate',
    },
    tone: {
      title: 'Tone Control',
      endpoint: 'POST /v1/tone',
      path: '/v1/tone',
      btn: 'Run Tone Control',
    },
    tickets: {
      title: 'Ticket Routing',
      endpoint: 'POST /v1/tickets/route',
      path: '/v1/tickets/route',
      btn: 'Route Ticket',
    },
    code: {
      title: 'Code Assistant',
      endpoint: 'POST /v1/code/assist',
      path: '/v1/code/assist',
      btn: 'Run Assistant',
    },
  };

  let activeModel = 'opencode/deepseek-v4.1-flash-free';
  let activeTool = 'summarize';
  let viewMode = 'formatted';
  let currentPayload = null;
  let currentError = null;

  const $ = (id) => document.getElementById(id);
  const capsules = document.querySelectorAll('.tool-capsule');
  const panels = document.querySelectorAll('.tool-fields');

  function esc(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function renderCodeLines(text, highlightJson = false) {
    return String(text ?? '')
      .split('\n')
      .map((line, i) => {
        let html = esc(line);
        if (highlightJson) {
          html = html
            .replace(/(&quot;|")([^"]+)(")(?=\s*:)/g, '<span class="syn-kw">"$2"</span>')
            .replace(/:\s*("[^"]*")/g, ': <span class="syn-str">$1</span>')
            .replace(/:\s*(true|false|\d+(?:\.\d+)?)/g, ': <span class="syn-num">$1</span>')
            .replace(/:\s*(null)/g, ': <span class="syn-null">$1</span>');
        } else {
          html = html
            .replace(
              /\b(async|def|await|import|from|return|if|else|elif|raise|with|as|assert|True|False|None)\b/g,
              '<span class="syn-kw">$1</span>',
            )
            .replace(/("[^"]*")/g, '<span class="syn-str">$1</span>')
            .replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="syn-num">$1</span>');
        }
        return `<div class="code-line"><span class="code-ln">${i + 1}</span><span class="code-txt">${html}</span></div>`;
      })
      .join('');
  }

  function renderCodeBlock(label, codeStr) {
    const id = 'cb_' + Math.random().toString(36).slice(2, 8);
    return `
      <div class="code-card">
        <div class="code-card-head">
          <span class="code-card-label">${esc(label)}</span>
          <button type="button" class="copy-btn" data-copy-raw="${esc(codeStr).replace(/"/g, '&quot;')}" aria-label="Copy ${esc(label)}">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          </button>
        </div>
        <pre class="code-pre" id="${id}">${renderCodeLines(codeStr, false)}</pre>
      </div>
    `;
  }

  function renderEmptyState() {
    $('tokIn').textContent = '0';
    $('tokOut').textContent = '0';
    $('tokTotal').textContent = '0';
    $('tokModel').textContent = activeModel;

    const meta = TOOL_META[activeTool];
    $('resultJsonPre').innerHTML = renderCodeLines(
      JSON.stringify({ status: 'idle', endpoint: meta.endpoint }, null, 2),
      true,
    );
    $('resultFormatted').innerHTML = `
      <div class="result-section">
        <span class="result-label">Ready</span>
        <div class="result-title">${esc(meta.title)}</div>
        <p class="result-prose">Configure the request on the left and click <strong>${esc(meta.btn)}</strong> to call <code>${esc(meta.endpoint)}</code>.</p>
      </div>
    `;
    syncViewMode();
  }

  function renderErrorState() {
    $('tokIn').textContent = '0';
    $('tokOut').textContent = '0';
    $('tokTotal').textContent = '0';
    $('tokModel').textContent = activeModel;

    $('resultJsonPre').innerHTML = renderCodeLines(
      JSON.stringify(currentError.raw || { error: currentError }, null, 2),
      true,
    );
    $('resultFormatted').innerHTML = `
      <div class="result-section">
        <span class="result-label">Request Error</span>
        <div class="tag-row">
          <span class="tag tag-alert">${esc(currentError.code)} (${esc(currentError.status)})</span>
        </div>
        <p class="result-prose">${esc(currentError.message)}</p>
      </div>
    `;
    syncViewMode();
  }

  function renderResult() {
    if (currentError) {
      renderErrorState();
      return;
    }
    if (!currentPayload) {
      renderEmptyState();
      return;
    }

    const data = currentPayload.result || {};
    const usage = currentPayload.usage || {
      input_tokens: 0,
      output_tokens: 0,
      total_tokens: 0,
      model: activeModel,
    };

    $('tokIn').textContent = String(usage.input_tokens ?? 0);
    $('tokOut').textContent = String(usage.output_tokens ?? 0);
    $('tokTotal').textContent = String(usage.total_tokens ?? 0);
    $('tokModel').textContent = usage.model || activeModel;

    const jsonStr = JSON.stringify(currentPayload, null, 2);
    $('resultJsonPre').innerHTML = renderCodeLines(jsonStr, true);

    const container = $('resultFormatted');
    let html = '';

    if (activeTool === 'summarize') {
      const keyPoints = Array.isArray(data.key_points) ? data.key_points : [];
      const actionItems = Array.isArray(data.action_items) ? data.action_items : [];
      const topics = Array.isArray(data.topics) ? data.topics : [];
      const confidencePct = Math.round(Number(data.confidence ?? 0) * 100);

      const sourceType = data.source_type || 'text';
      const sourceUrl = data.source_url || '';
      const isHttpSource = /^https?:\/\//i.test(sourceUrl);

      html = `
        <div class="result-section">
          <span class="result-label">Title</span>
          <div class="result-title">${esc(data.title)}</div>
        </div>
        <div class="result-section">
          <span class="result-label">Summary</span>
          <p class="result-prose">${esc(data.summary)}</p>
        </div>
        ${keyPoints.length ? `
        <div class="result-section">
          <span class="result-label">Key Points</span>
          <ul class="result-list">${keyPoints.map((p) => `<li>${esc(p)}</li>`).join('')}</ul>
        </div>` : ''}
        ${actionItems.length ? `
        <div class="result-section">
          <span class="result-label">Action Items</span>
          <ul class="result-list">${actionItems.map((a) => `<li>${esc(a)}</li>`).join('')}</ul>
        </div>` : ''}
        <div class="meta-grid">
          <div class="meta-box">
            <span class="result-label">Topics</span>
            <div class="tag-row">${topics.length ? topics.map((t) => `<span class="tag">${esc(t)}</span>`).join('') : '<span class="tag">none</span>'}</div>
          </div>
          <div class="meta-box">
            <span class="result-label">Confidence</span>
            <span class="meta-val">${confidencePct}%</span>
          </div>
          <div class="meta-box">
            <span class="result-label">Source</span>
            <div class="tag-row">
              <span class="tag">${esc(sourceType)}</span>
              ${sourceUrl ? (isHttpSource ? `<a class="tag" href="${esc(sourceUrl)}" target="_blank" rel="noopener noreferrer">Open link</a>` : `<span class="tag">${esc(sourceUrl)}</span>`) : ''}
            </div>
          </div>
        </div>
      `;
    } else if (activeTool === 'translate') {
      const notes = Array.isArray(data.notes)
        ? data.notes
        : (data.notes ? [String(data.notes)] : []);

      html = `
        <div class="result-section">
          <span class="result-label">Translated Text</span>
          <p class="result-prose">${esc(data.translated_text)}</p>
        </div>
        <div class="meta-grid">
          <div class="meta-box">
            <span class="result-label">Detected Source Language</span>
            <span class="meta-val">${esc(data.detected_source_language)}</span>
          </div>
        </div>
        ${notes.length ? `
        <div class="result-section">
          <span class="result-label">Notes</span>
          <ul class="result-list">${notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>
        </div>` : ''}
      `;
    } else if (activeTool === 'tone') {
      const changes = Array.isArray(data.changes_made) ? data.changes_made : [];
      html = `
        <div class="result-section">
          <span class="result-label">Rewritten Text</span>
          <p class="result-prose">${esc(data.rewritten_text)}</p>
        </div>
        ${changes.length ? `
        <div class="result-section">
          <span class="result-label">Changes Made</span>
          <ul class="result-list">${changes.map((c) => `<li>${esc(c)}</li>`).join('')}</ul>
        </div>` : ''}
        <div class="result-section">
          <span class="result-label">Preserved Meaning</span>
          <div class="tag-row">
            <span class="tag ${data.preserved_meaning ? 'tag-ready' : 'tag-alert'}">${data.preserved_meaning ? 'Yes — facts preserved' : 'Modified'}</span>
          </div>
        </div>
      `;
    } else if (activeTool === 'tickets') {
      const confidencePct = Math.round(Number(data.confidence ?? 0) * 100);
      const escalated = Boolean(data.escalation_required);
      html = `
        <div class="meta-grid">
          <div class="meta-box">
            <span class="result-label">Department</span>
            <span class="meta-val">${esc(data.department)}</span>
          </div>
          <div class="meta-box">
            <span class="result-label">Priority</span>
            <span class="meta-val">${esc(data.priority)}</span>
          </div>
          <div class="meta-box">
            <span class="result-label">Category</span>
            <span class="meta-val">${esc(data.category)}</span>
          </div>
          <div class="meta-box">
            <span class="result-label">Confidence</span>
            <span class="meta-val">${confidencePct}%</span>
          </div>
        </div>
        <div class="result-section">
          <span class="result-label">Escalation</span>
          <div class="tag-row">
            <span class="tag ${escalated ? 'tag-alert' : 'tag-ready'}">${escalated ? 'Escalation Required' : 'Standard Queue'}</span>
          </div>
        </div>
        <div class="result-section">
          <span class="result-label">Summary</span>
          <p class="result-prose">${esc(data.summary)}</p>
        </div>
        <div class="result-section">
          <span class="result-label">Routing Rationale</span>
          <p class="result-prose">${esc(data.routing_rationale)}</p>
        </div>
        <div class="result-section">
          <span class="result-label">Suggested First Response</span>
          <p class="result-prose">${esc(data.suggested_first_response)}</p>
        </div>
      `;
    } else if (activeTool === 'code') {
      const issues = Array.isArray(data.issues) ? data.issues : [];
      const improvements = Array.isArray(data.improvements) ? data.improvements : [];
      const tests = Array.isArray(data.tests)
        ? data.tests
        : (data.tests ? [String(data.tests)] : []);
      const securityNotes = Array.isArray(data.security_notes) ? data.security_notes : [];

      html = `
        <div class="result-section">
          <span class="result-label">Explanation</span>
          <p class="result-prose">${esc(data.explanation)}</p>
        </div>
        ${data.code ? renderCodeBlock('CODE', data.code) : ''}
        ${issues.length ? `
        <div class="result-section">
          <span class="result-label">Issues</span>
          <ul class="result-list">${issues.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        </div>` : ''}
        ${improvements.length ? `
        <div class="result-section">
          <span class="result-label">Improvements</span>
          <ul class="result-list">${improvements.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        </div>` : ''}
        ${tests.length ? `
        <div class="result-section">
          <span class="result-label">Tests</span>
          <ul class="result-list">${tests.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        </div>` : ''}
        ${securityNotes.length ? `
        <div class="result-section">
          <span class="result-label">Security Notes</span>
          <ul class="result-list">${securityNotes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>
        </div>` : ''}
      `;
    }

    container.innerHTML = html;
    syncViewMode();
  }

  function syncViewMode() {
    const isJson = viewMode === 'json';
    $('resultFormatted').classList.toggle('hidden', isJson);
    $('resultJsonWrap').classList.toggle('hidden', !isJson);
    $('viewFormatted').classList.toggle('active', !isJson);
    $('viewJson').classList.toggle('active', isJson);
    $('viewFormatted').setAttribute('aria-selected', String(!isJson));
    $('viewJson').setAttribute('aria-selected', String(isJson));
  }

  function switchTool(tool) {
    activeTool = tool;
    capsules.forEach((c) => c.classList.toggle('active', c.dataset.tool === tool));
    panels.forEach((p) => p.classList.toggle('hidden', p.dataset.panel !== tool));
    const meta = TOOL_META[tool];
    $('formTitle').textContent = meta.title;
    $('endpointBadge').textContent = meta.endpoint;
    $('runBtnLabel').textContent = meta.btn;
    currentPayload = null;
    currentError = null;
    renderResult();
  }

  async function refreshReadiness() {
    const statusPill = document.querySelector('.status-pill');
    const dot = statusPill ? statusPill.querySelector('.ready-dot') : null;
    const textSpan = statusPill ? statusPill.querySelector('span:last-child') : null;
    try {
      const res = await fetch('/ready');
      const data = await res.json();
      if (res.ok && data.status === 'ready') {
        activeModel = data.model || activeModel;
        $('activeModelDisplay').textContent = activeModel;
        if (!currentPayload) {
          $('tokModel').textContent = activeModel;
        }
        if (textSpan) textSpan.textContent = 'Ready';
        if (dot) {
          dot.style.background = 'var(--status-ready)';
          dot.style.boxShadow = '0 0 8px var(--status-glow)';
        }
      } else {
        if (textSpan) textSpan.textContent = 'Not Ready';
        if (dot) {
          dot.style.background = '#dc2626';
          dot.style.boxShadow = 'none';
        }
      }
    } catch (_) {
      if (textSpan) textSpan.textContent = 'Offline';
      if (dot) {
        dot.style.background = '#dc2626';
        dot.style.boxShadow = 'none';
      }
    }
  }

  function parseErrorPayload(status, json) {
    if (json && json.error) {
      const details = Array.isArray(json.error.details) ? json.error.details : [];
      const detailMessage = details.length
        ? details.map((item) => `${item.location || 'input'}: ${item.message || 'Invalid value'}`).join('\n')
        : '';
      return {
        status,
        code: json.error.code || 'APIError',
        message: detailMessage || json.error.message || 'Request failed',
        raw: json,
      };
    }
    if (json && Array.isArray(json.detail)) {
      const msgs = json.detail.map((item) => {
        const loc = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : 'input';
        return `${loc}: ${item.msg}`;
      });
      return {
        status,
        code: 'ValidationError',
        message: msgs.join('\n') || 'Validation failed',
        raw: json,
      };
    }
    return {
      status,
      code: `HTTP_${status}`,
      message: (json && json.detail) || `Request failed with status ${status}`,
      raw: json,
    };
  }

  capsules.forEach((btn) => {
    btn.addEventListener('click', () => switchTool(btn.dataset.tool));
  });

  $('sumBullets').addEventListener('input', (e) => {
    $('sumBulletsVal').textContent = e.target.value;
  });

  $('viewFormatted').addEventListener('click', () => {
    viewMode = 'formatted';
    syncViewMode();
  });

  $('viewJson').addEventListener('click', () => {
    viewMode = 'json';
    syncViewMode();
  });

  $('addGlossaryBtn').addEventListener('click', () => {
    const row = document.createElement('div');
    row.className = 'glossary-row';
    row.innerHTML = `
      <input class="input mono glossary-key" type="text" placeholder="Source term">
      <input class="input mono glossary-val" type="text" placeholder="Target term">
      <button type="button" class="btn-icon-sm remove-glossary" aria-label="Remove pair">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
      </button>
    `;
    $('glossaryList').appendChild(row);
  });

  $('glossaryList').addEventListener('click', (e) => {
    const btn = e.target.closest('.remove-glossary');
    if (btn) btn.closest('.glossary-row').remove();
  });

  $('clearBtn').addEventListener('click', () => {
    const panel = document.querySelector(`.tool-fields[data-panel="${activeTool}"]`);
    if (panel) {
      panel
        .querySelectorAll('textarea, input[type="text"], input[type="number"], input[type="file"]')
        .forEach((el) => {
          el.value = '';
        });
    }
    currentPayload = null;
    currentError = null;
    renderResult();
  });

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('.copy-btn');
    if (!btn) return;
    const text = btn.dataset.copyTarget === 'json'
      ? JSON.stringify(currentPayload || currentError || {}, null, 2)
      : (btn.dataset.copyRaw || '');
    try {
      await navigator.clipboard.writeText(text);
    } catch (_) {}
    const orig = btn.innerHTML;
    btn.innerHTML = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#4ade80" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>';
    setTimeout(() => {
      btn.innerHTML = orig;
    }, 1200);
  });

  $('toolForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const runBtn = $('runBtn');
    const origLabel = TOOL_META[activeTool].btn;
    runBtn.disabled = true;
    $('runBtnLabel').textContent = 'Running...';
    currentError = null;

    const tenantId = $('tenantIdInput').value.trim();
    const apiKeyInput = $('apiKeyInput');
    const apiKey = apiKeyInput ? apiKeyInput.value.trim() : '';
    const sumFileEl = $('sumFile');
    const selectedFile = activeTool === 'summarize' && sumFileEl && sumFileEl.files
      ? sumFileEl.files[0]
      : null;

    let fetchUrl = TOOL_META[activeTool].path;
    const headers = {};
    if (tenantId) headers['X-Tenant-ID'] = tenantId;
    if (apiKey) headers['Authorization'] = `Bearer ${apiKey}`;
    try {
      if (apiKey) sessionStorage.setItem('aiu_api_key', apiKey);
      else sessionStorage.removeItem('aiu_api_key');
    } catch (_) {}

    let fetchBody;
    if (selectedFile) {
      fetchUrl = '/v1/summarize/file';
      const formData = new FormData();
      formData.append('file', selectedFile);
      formData.append('style', $('sumStyle').value);
      formData.append('max_bullet_points', String($('sumBullets').value));
      formData.append('include_action_items', String($('sumActions').checked));
      fetchBody = formData;
    } else {
      headers['Content-Type'] = 'application/json';
      let body = {};
      if (activeTool === 'summarize') {
        body = {
          text: $('sumText').value,
          style: $('sumStyle').value,
          max_bullet_points: Number($('sumBullets').value),
          include_action_items: $('sumActions').checked,
        };
      } else if (activeTool === 'translate') {
        const glossary = {};
        document.querySelectorAll('#glossaryList .glossary-row').forEach((r) => {
          const k = r.querySelector('.glossary-key').value.trim();
          const v = r.querySelector('.glossary-val').value.trim();
          if (k && v) glossary[k] = v;
        });
        body = {
          text: $('trText').value,
          target_language: $('trTarget').value,
          source_language: $('trSource').value.trim() || null,
          formality: $('trFormality').value,
          preserve_formatting: $('trPreserve').checked,
          glossary,
        };
      } else if (activeTool === 'tone') {
        body = {
          text: $('toneText').value,
          target_tone: $('toneTarget').value,
          audience: $('toneAudience').value.trim() || null,
          max_words: $('toneMaxWords').value ? Number($('toneMaxWords').value) : null,
          preserve_facts: $('tonePreserve').checked,
        };
      } else if (activeTool === 'tickets') {
        body = {
          subject: $('tkSubject').value,
          body: $('tkBody').value,
          customer_plan: $('tkPlan').value.trim() || null,
          customer_is_enterprise: $('tkEnterprise').checked,
        };
      } else if (activeTool === 'code') {
        body = {
          task: $('codeTask').value,
          language: $('codeLang').value,
          instructions: $('codeInstructions').value,
          code: $('codeExisting').value.trim() ? $('codeExisting').value : null,
          error_message: $('codeError').value.trim() || null,
          target_python_version: $('codePyVer').value.trim() || null,
        };
      }
      fetchBody = JSON.stringify(body);
    }

    try {
      const res = await fetch(fetchUrl, {
        method: 'POST',
        headers,
        body: fetchBody,
      });
      const json = await res.json().catch(() => null);
      if (res.ok && json) {
        currentPayload = json;
      } else {
        currentPayload = null;
        currentError = parseErrorPayload(res.status, json);
      }
    } catch (err) {
      currentPayload = null;
      currentError = {
        status: 0,
        code: 'NetworkError',
        message: err instanceof Error ? err.message : 'Unable to reach FastAPI backend.',
        raw: null,
      };
    } finally {
      renderResult();
      runBtn.disabled = false;
      $('runBtnLabel').textContent = origLabel;
    }
  });

  try {
    const savedKey = sessionStorage.getItem('aiu_api_key');
    if (savedKey && $('apiKeyInput')) $('apiKeyInput').value = savedKey;
  } catch (_) {}

  renderResult();
  refreshReadiness();
})();

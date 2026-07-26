// web/static/app.js
// Vanilla JS — no build step. Total <300 LOC.

const els = {
  form: document.getElementById('run-form'),
  prompt: document.getElementById('prompt'),
  hardcoded: document.getElementById('hardcoded'),
  retries: document.getElementById('max-retries'),
  recentList: document.getElementById('recent-runs-list'),
  tabs: document.getElementById('tabs'),
  runDetail: document.getElementById('run-detail'),
  runId: document.getElementById('run-id'),
  dag: document.getElementById('dag'),
  nodeDetail: document.getElementById('node-detail'),
};

const wsConnections = {};  // run_id -> WebSocket

els.form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const prompt = els.prompt.value.trim();
  if (!prompt && !els.hardcoded.checked) return;
  const r = await fetch('/api/runs', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      prompt,
      hardcoded: els.hardcoded.checked,
      max_retries: parseInt(els.retries.value, 10),
    }),
  });
  if (r.status !== 201) {
    alert('Submit failed: ' + (await r.text()));
    return;
  }
  const {run_id, ws_url} = await r.json();
  subscribeRun(run_id, ws_url);
  refreshRecent();
});

async function refreshRecent() {
  const r = await fetch('/api/runs?limit=10');
  const runs = await r.json();
  els.recentList.innerHTML = runs.map(r => `
    <li>
      <a href="#" data-run-id="${r.id}">${r.id}</a>
      [${r.status}] ${r.duration_sec.toFixed(1)}s — ${r.prompt.slice(0, 60)}
    </li>
  `).join('');
  els.recentList.querySelectorAll('a[data-run-id]').forEach(a => {
    a.addEventListener('click', (e) => {
      e.preventDefault();
      subscribeRun(a.dataset.runId, `/ws/runs/${a.dataset.runId}`);
    });
  });
}

function subscribeRun(runId, wsUrl) {
  if (wsConnections[runId]) wsConnections[runId].close();
  els.runId.textContent = runId;
  els.runDetail.hidden = false;
  els.dag.innerHTML = '';
  els.nodeDetail.innerHTML = '';

  const ws = new WebSocket(`ws://${location.host}${wsUrl}`);
  wsConnections[runId] = ws;

  ws.onmessage = (e) => {
    const event = JSON.parse(e.data);
    handleEvent(event);
  };
  ws.onclose = () => { delete wsConnections[runId]; };
}

const nodeStates = {};  // node_id -> {status, worker, output, duration_sec}

function handleEvent(event) {
  const {type, data} = event;
  if (type === 'run.started') {
    nodeStates[event.run_id] = {};
  } else if (type === 'parser.completed') {
    renderDag(data.dag);
  } else if (type === 'node.started') {
    nodeStates[data.node_id] = {...data, status: 'running'};
    renderDag();
  } else if (type === 'node.completed') {
    nodeStates[data.node_id] = {...data, status: 'completed'};
    renderDag();
  } else if (type === 'node.failed') {
    nodeStates[data.node_id] = {...data, status: 'failed'};
    renderDag();
  } else if (type === 'run.snapshot') {
    Object.assign(nodeStates, {});
    data.nodes.forEach(n => { nodeStates[n.node_id] = n; });
    renderDag();
  }
}

function renderDag(dag) {
  if (dag) {
    const html = dag.map(n => {
      const s = nodeStates[n.id] || {};
      const status = s.status || 'pending';
      const worker = s.worker || '';
      return `<div class="dag-node status-${status}" data-node-id="${n.id}">
        <span class="node-id">${n.id}</span>
        <span class="node-cap">[${n.capability}]</span>
        ${worker ? `<span class="node-worker">${worker}</span>` : ''}
      </div>`;
    }).join('<div class="arrow">→</div>');
    els.dag.innerHTML = html;
    els.dag.querySelectorAll('.dag-node').forEach(el => {
      el.addEventListener('click', () => showNodeDetail(el.dataset.nodeId));
    });
  } else {
    els.dag.querySelectorAll('.dag-node').forEach(el => {
      const s = nodeStates[el.dataset.nodeId];
      if (s) {
        el.className = `dag-node status-${s.status}`;
      }
    });
  }
}

function showNodeDetail(nodeId) {
  const s = nodeStates[nodeId];
  if (!s) return;
  els.nodeDetail.innerHTML = `
    <h3>Node: ${nodeId}</h3>
    <p>Worker: ${s.worker || '-'} · Duration: ${(s.duration_sec || 0).toFixed(1)}s · Attempts: ${s.attempts || '-'} · Status: ${s.status}</p>
    <pre>${s.output || s.error || '(no output)'}</pre>
  `;
}

refreshRecent();
setInterval(refreshRecent, 5000);
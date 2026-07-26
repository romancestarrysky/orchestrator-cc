// web/static/app.js — Slack-style multi-agent chat

const AVATARS = {
  'user':           { letter: 'M', color: '#2c5cff' },
  'ClaudeCode':     { letter: 'C', color: '#d97706' },
  'Hermes':         { letter: 'H', color: '#059669' },
  'OpenCode':       { letter: 'O', color: '#7c3aed' },
  'MimoCode':       { letter: 'M', color: '#dc2626' },
  'OpenClaw':       { letter: 'O', color: '#0891b2' },
  'Conductor':      { letter: 'C', color: '#be185d' },
  'OpenFugu':       { letter: 'F', color: '#65a30d' },
  'LocalPython':    { letter: 'P', color: '#525252' },
  'LocalVllmQwen':  { letter: 'Q', color: '#0d9488' },
};

const els = {
  channelList: document.getElementById('channel-list'),
  currentName: document.getElementById('current-channel-name'),
  currentMeta: document.getElementById('current-channel-meta'),
  messages: document.getElementById('messages'),
  composer: document.getElementById('composer'),
  input: document.getElementById('composer-input'),
};

let currentChannel = 'general';
let ws = null;

function avatarFor(author) {
  return AVATARS[author] || { letter: (author || '?')[0].toUpperCase(), color: '#999' };
}

function escapeHtml(s) {
  const div = document.createElement('div');
  div.textContent = s == null ? '' : String(s);
  return div.innerHTML;
}

function renderMessage(msg) {
  const av = avatarFor(msg.author);
  const isUser = msg.author === 'user';

  // Render content as escaped text, then replace @mentions with HTML
  let content = escapeHtml(msg.content || '');
  content = content.replace(/@(ClaudeCode|Hermes|OpenCode|MimoCode|OpenClaw|Conductor|OpenFugu|LocalPython|LocalVllmQwen)/g,
    '<span class="mention">@$1</span>');

  const mentionsHtml = (msg.mentions || []).map(m =>
    `<span class="mention">@${escapeHtml(m)}</span>`
  ).join(' ');

  const div = document.createElement('div');
  div.className = 'message' + (isUser ? ' message-user' : '');
  div.innerHTML = `
    <div class="avatar" style="background:${av.color}">${av.letter}</div>
    <div class="message-body">
      <div class="message-header">
        <span class="author">${escapeHtml(msg.author)}</span>
        <span class="timestamp">${escapeHtml((msg.timestamp || '').slice(11, 19))}</span>
      </div>
      <div class="content">${content}</div>
      ${mentionsHtml ? `<div class="mentions">${mentionsHtml}</div>` : ''}
    </div>
  `;
  return div;
}

function appendMessage(msg) {
  els.messages.appendChild(renderMessage(msg));
  els.messages.scrollTop = els.messages.scrollHeight;
}

function clearMessages() {
  els.messages.innerHTML = '';
}

async function loadChannels() {
  const r = await fetch('/api/channels');
  const data = await r.json();
  const channels = data.channels || [];
  els.channelList.innerHTML = channels.map(name => `
    <li class="${name === currentChannel ? 'active' : ''}" data-channel="${escapeHtml(name)}">
      <span class="channel-hash">#</span>${escapeHtml(name)}
    </li>
  `).join('');
  els.channelList.querySelectorAll('li').forEach(li => {
    li.addEventListener('click', () => switchChannel(li.dataset.channel));
  });
}

function switchChannel(name) {
  if (name === currentChannel) return;
  currentChannel = name;
  els.currentName.textContent = `# ${name}`;
  els.input.placeholder = `Message # ${name}`;
  loadChannels();  // refresh active highlight
  loadHistory(name);
  connectWs(name);
}

async function loadHistory(name) {
  clearMessages();
  const r = await fetch(`/api/channels/${encodeURIComponent(name)}/messages?limit=100`);
  if (!r.ok) return;
  const data = await r.json();
  (data.messages || []).forEach(appendMessage);
}

function connectWs(name) {
  if (ws) {
    ws.onclose = null;
    ws.close();
    ws = null;
  }
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/channels/${encodeURIComponent(name)}`);
  ws.onmessage = (e) => {
    let evt;
    try { evt = JSON.parse(e.data); } catch { return; }
    if (evt.type === 'message.posted') {
      appendMessage(evt.data);
    } else if (evt.type === 'agent.thinking') {
      appendThinking(evt.data);
    } else if (evt.type === 'discussion.ended') {
      appendDiscussionEnded(evt.data);
    }
  };
  ws.onclose = () => { /* ignore */ };
}

function appendThinking(data) {
  const existing = els.messages.querySelector('.thinking');
  if (existing) existing.remove();
  const div = document.createElement('div');
  div.className = 'thinking';
  div.innerHTML = `<span class="dots">●●●</span> <em>${escapeHtml(data.agent)} is thinking...</em>`;
  els.messages.appendChild(div);
  els.messages.scrollTop = els.messages.scrollHeight;
}

function appendDiscussionEnded(data) {
  const existing = els.messages.querySelector('.thinking');
  if (existing) existing.remove();
  const rounds = data.rounds == null ? 0 : data.rounds;
  const div = document.createElement('div');
  div.className = 'discussion-ended';
  div.innerHTML = `<em>— Discussion ended after ${rounds} round${rounds === 1 ? '' : 's'} —</em>`;
  els.messages.appendChild(div);
  els.messages.scrollTop = els.messages.scrollHeight;
}

els.composer.addEventListener('submit', async (e) => {
  e.preventDefault();
  const content = els.input.value.trim();
  if (!content) return;
  els.input.value = '';
  els.input.disabled = true;
  try {
    const r = await fetch(`/api/channels/${encodeURIComponent(currentChannel)}/messages`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({content}),
    });
    if (!r.ok) {
      const err = await r.text();
      alert(`Send failed: ${err}`);
    }
    // Don't manually append — WS will deliver the message
  } finally {
    els.input.disabled = false;
    els.input.focus();
  }
});

// Auto-grow composer
els.input.addEventListener('input', () => {
  els.input.style.height = 'auto';
  els.input.style.height = Math.min(els.input.scrollHeight, 200) + 'px';
});

// Enter to send, Shift+Enter for newline
els.input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    els.composer.dispatchEvent(new Event('submit'));
  }
});

// Init
(async () => {
  await loadChannels();
  await loadHistory(currentChannel);
  connectWs(currentChannel);
})();
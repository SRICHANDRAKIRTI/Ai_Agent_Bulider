const API_BASE = '/api';

const agentForm = document.getElementById('agentForm');
const agentsContainer = document.getElementById('agentsContainer');
const template = document.getElementById('agentCardTemplate');
const toast = document.getElementById('toast');
const serverStatus = document.getElementById('serverStatus');
const refreshAgents = document.getElementById('refreshAgents');
const modelOptions = document.getElementById('modelOptions');
const modelInput = document.getElementById('model');
const installedModelsNote = document.getElementById('installedModelsNote');
const themeToggle = document.getElementById('themeToggle');

const MAX_TOTAL_CONTEXT_CHARS = 18000;
const CHUNK_SIZE = 900;
const CHUNK_OVERLAP = 120;
const MAX_SELECTED_CHUNKS = 6;4

function applyTheme(theme) {
  const selectedTheme = theme === 'light' ? 'light' : 'dark';
  document.body.classList.toggle('light-theme', selectedTheme === 'light');

  if (themeToggle) {
    themeToggle.textContent = selectedTheme === 'light' ? 'Dark Mode' : 'Light Mode';
  }

  try {
    localStorage.setItem('ui-theme', selectedTheme);
  } catch {
    // no-op for restricted storage environments
  }
}

function initializeTheme() {
  let savedTheme = 'dark';
  try {
    savedTheme = localStorage.getItem('ui-theme') || 'dark';
  } catch {
    savedTheme = 'dark';
  }

  applyTheme(savedTheme);

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      const nextTheme = document.body.classList.contains('light-theme') ? 'dark' : 'light';
      applyTheme(nextTheme);
    });
  }
}

function showToast(message, type = 'info') {
  toast.textContent = message;
  toast.classList.remove('hidden');
  toast.classList.remove('border-red-400', 'border-emerald-400', 'border-slate-700');

  if (type === 'error') {
    toast.classList.add('border-red-400');
  } else if (type === 'success') {
    toast.classList.add('border-emerald-400');
  } else {
    toast.classList.add('border-slate-700');
  }

  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.add('hidden'), 2200);
}

async function api(url, options = {}) {
  const response = await fetch(`${API_BASE}${url}`, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.error || 'Request failed');
  }

  return response.json();
}

async function parseFilesOnServer(files) {
  const formData = new FormData();
  files.forEach((file) => formData.append('files', file));

  const response = await fetch(`${API_BASE}/parse-files`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.error || 'Failed to parse uploaded files.');
  }

  return response.json();
}

async function checkHealth() {
  try {
    const { ok, ollamaReachable } = await api('/health');
    if (ok && ollamaReachable) {
      serverStatus.textContent = 'Backend connected • Ollama reachable';
      serverStatus.style.color = '#67d38f';
    } else {
      serverStatus.textContent = 'Backend connected • Ollama unreachable';
      serverStatus.style.color = '#ffbf69';
    }
  } catch {
    serverStatus.textContent = 'Backend unreachable';
    serverStatus.style.color = '#ff7a7a';
  }
}

async function loadModels() {
  try {
    const data = await api('/models');
    modelOptions.innerHTML = '';

    data.models.forEach((modelName) => {
      const option = document.createElement('option');
      option.value = modelName;
      modelOptions.appendChild(option);
    });

    if (!modelInput.value.trim() && data.models.length) {
      const preferredModel =
        data.models.find((name) => name.toLowerCase().startsWith('deepseek')) || data.models[0];
      modelInput.value = preferredModel;
    }

    if (!data.models.length) {
      installedModelsNote.textContent = 'Installed models: None found';
    } else {
      installedModelsNote.textContent = `Installed models: ${data.models.join(', ')}`;
    }
  } catch {
    modelOptions.innerHTML = '';
    installedModelsNote.textContent = 'Installed models: Unable to fetch';
  }
}

function formatAgentMeta(agent) {
  return `Role: ${agent.role} • Model: ${agent.model} • Auto-delete: ${agent.autoDelete ? 'Yes' : 'No'}`;
}

function normalizeText(value) {
  return (value || '').replace(/\u0000/g, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim();
}

function tokenizeQuery(input) {
  return (input || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((word) => word.length > 2);
}

function chunkText(content) {
  const chunks = [];
  const text = normalizeText(content);
  let cursor = 0;

  while (cursor < text.length) {
    const end = Math.min(cursor + CHUNK_SIZE, text.length);
    chunks.push(text.slice(cursor, end));
    if (end >= text.length) {
      break;
    }
    cursor += CHUNK_SIZE - CHUNK_OVERLAP;
  }

  return chunks;
}

function scoreChunk(chunk, tokens) {
  if (!tokens.length) {
    return 0;
  }

  const lowerChunk = chunk.toLowerCase();
  let score = 0;

  tokens.forEach((token) => {
    const pattern = new RegExp(`\\b${token}\\b`, 'g');
    const matches = lowerChunk.match(pattern);
    if (matches?.length) {
      score += matches.length;
    }
  });

  const phrase = tokens.join(' ');
  if (phrase.length > 8 && lowerChunk.includes(phrase)) {
    score += 3;
  }

  return score;
}

function buildRelevantFileContext(uploadedFiles, userInput) {
  const tokens = tokenizeQuery(userInput);
  const scored = [];

  uploadedFiles.forEach((file) => {
    const chunks = Array.isArray(file.chunks) && file.chunks.length ? file.chunks : chunkText(file.content);
    chunks.forEach((chunk, index) => {
      scored.push({
        fileName: file.name,
        chunkIndex: index + 1,
        chunk,
        score: scoreChunk(chunk, tokens),
      });
    });
  });

  scored.sort((left, right) => {
    if (right.score !== left.score) {
      return right.score - left.score;
    }
    return left.chunkIndex - right.chunkIndex;
  });

  const selected = tokens.length
    ? scored.slice(0, MAX_SELECTED_CHUNKS)
    : scored
        .sort((left, right) => {
          if (left.fileName !== right.fileName) {
            return left.fileName.localeCompare(right.fileName);
          }
          return left.chunkIndex - right.chunkIndex;
        })
        .slice(0, MAX_SELECTED_CHUNKS);

  const sections = [];
  let totalChars = 0;
  for (const item of selected) {
    const section = `File: ${item.fileName} (chunk ${item.chunkIndex})\n${item.chunk}`;
    if (totalChars + section.length > MAX_TOTAL_CONTEXT_CHARS) {
      break;
    }
    sections.push(section);
    totalChars += section.length;
  }

  return sections.join('\n\n');
}

function extractEmails(text) {
  const matches = (text || '').match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi);
  return Array.from(new Set(matches || []));
}

function resolveReceiverEmail({ uploadedFiles, detectedResumeEmail, userInput }) {
  if (detectedResumeEmail) {
    return detectedResumeEmail;
  }

  const taskEmails = extractEmails(userInput);
  if (taskEmails.length) {
    return taskEmails[0];
  }

  const allFileEmails = uploadedFiles.flatMap((file) => extractEmails(file.content));
  if (allFileEmails.length) {
    return allFileEmails[0];
  }

  return '';
}

function detectResumeEmail(uploadedFiles) {
  const resumeKeywords = [
    'resume',
    'curriculum vitae',
    'cv',
    'education',
    'experience',
    'work experience',
    'skills',
    'projects',
    'certifications',
    'objective',
    'summary',
  ];

  for (const file of uploadedFiles) {
    const fileName = (file.name || '').toLowerCase();
    const content = (file.content || '').toLowerCase();

    let score = 0;
    if (fileName.includes('resume') || fileName.includes('cv')) {
      score += 2;
    }

    resumeKeywords.forEach((keyword) => {
      if (content.includes(keyword)) {
        score += 1;
      }
    });

    if (score < 3) {
      continue;
    }

    const emails = extractEmails(file.content);
    if (!emails.length) {
      continue;
    }

    const preferred =
      emails.find((email) => !email.toLowerCase().includes('noreply')) || emails[0];

    return {
      isResume: true,
      email: preferred,
      fileName: file.name,
    };
  }

  return {
    isResume: false,
    email: '',
    fileName: '',
  };
}

function createAgentCard(agent) {
  const card = template.content.firstElementChild.cloneNode(true);
  const nameEl = card.querySelector('.agent-name');
  const statusEl = card.querySelector('.agent-status');
  const metaEl = card.querySelector('.agent-meta');
  const taskInput = card.querySelector('.task-input');
  const uploadBtn = card.querySelector('.upload-btn');
  const fileInput = card.querySelector('.file-input');
  const fileNote = card.querySelector('.file-note');
  const mailStatusEl = card.querySelector('.mail-status');
  const runBtn = card.querySelector('.run-btn');
  const deleteBtn = card.querySelector('.delete-btn');
  const resultText = card.querySelector('.result-text');
  let uploadedFiles = [];
  let detectedResumeEmail = '';

  function setMailStatus(text, type = 'neutral') {
    if (!mailStatusEl) {
      return;
    }

    mailStatusEl.textContent = text;
    mailStatusEl.classList.remove(
      'text-slate-400',
      'text-emerald-400',
      'text-amber-400',
      'text-red-400'
    );

    const classNameByType = {
      neutral: 'text-slate-400',
      success: 'text-emerald-400',
      warning: 'text-amber-400',
      error: 'text-red-400',
    };

    mailStatusEl.classList.add(classNameByType[type] || 'text-slate-400');
  }

  async function sendOutputEmailAutomatically(output, userInput) {
    const normalizedOutput = (output || '').trim();
    const emailOutput =
      normalizedOutput ||
      `Task completed for the uploaded profile, but model returned no text output.\n\nTask Input:\n${userInput}`;

    const receiverEmail = resolveReceiverEmail({
      uploadedFiles,
      detectedResumeEmail,
      userInput,
    });

    if (!receiverEmail) {
      setMailStatus('Mail: Skipped (receiver email not found).', 'warning');
      return;
    }

    const fileContext = buildRelevantFileContext(uploadedFiles, taskInput.value.trim() || 'resume');
    setMailStatus('Mail: Sending...', 'neutral');

    await api(`/agents/${agent.id}/send-email`, {
      method: 'POST',
      body: JSON.stringify({
        to: receiverEmail,
        subject: `Agent Output: ${agent.name}`,
        output: emailOutput,
        userInput,
        fileContext,
      }),
    });

    setMailStatus(`Mail: Sent to ${receiverEmail}.`, 'success');
    showToast(`Output emailed to ${receiverEmail}.`, 'success');
  }

  uploadBtn.addEventListener('click', () => {
    fileInput.click();
  });

  fileInput.addEventListener('change', async () => {
    const files = Array.from(fileInput.files || []);
    if (!files.length) {
      uploadedFiles = [];
      fileNote.textContent = 'No files selected.';
      return;
    }

    try {
      const parsed = await parseFilesOnServer(files);
      uploadedFiles = Array.isArray(parsed.files)
        ? parsed.files.map((file) => ({
            name: file.name,
            content: normalizeText(file.content),
            chunks: chunkText(normalizeText(file.content)),
          }))
        : [];

      const skipped = Array.isArray(parsed.skipped)
        ? parsed.skipped.map((item) => `${item.name} (${item.reason})`)
        : [];

      const detection = detectResumeEmail(uploadedFiles);
      detectedResumeEmail = detection.email;

      if (!uploadedFiles.length) {
        fileNote.textContent = 'No readable files selected.';
        if (skipped.length) {
          showToast(`Skipped: ${skipped.join(', ')}`, 'error');
        }
        return;
      }

      const selectedText = `Selected files: ${uploadedFiles.map((file) => file.name).join(', ')}`;
      let resumeText = 'No resume email found.';
      if (detection.isResume && detection.email) {
        resumeText = `Resume detected (${detection.fileName}). Receiver: ${detection.email}`;
      } else if (detection.isResume) {
        resumeText = `Resume detected (${detection.fileName}) but no email found.`;
      } else {
        resumeText = 'Uploaded file is not identified as a resume; email sending disabled.';
      }

      if (skipped.length) {
        fileNote.textContent = `${selectedText}. ${resumeText} Skipped: ${skipped.join(', ')}`;
      } else {
        fileNote.textContent = `${selectedText}. ${resumeText}`;
      }
    } catch {
      uploadedFiles = [];
      detectedResumeEmail = '';
      fileNote.textContent = 'Could not read selected files.';
      showToast('Failed to read files.', 'error');
    }
  });

  nameEl.textContent = agent.name;
  statusEl.textContent = agent.status;
  metaEl.textContent = formatAgentMeta(agent);

  runBtn.addEventListener('click', async () => {
    const userInput = taskInput.value.trim();
    if (!userInput) {
      showToast('Please enter a task input.', 'error');
      return;
    }

    runBtn.disabled = true;
    runBtn.textContent = 'Running...';
    statusEl.textContent = 'running';
    setMailStatus('Mail: Waiting for task output...', 'neutral');

    try {
      const fileContext = buildRelevantFileContext(uploadedFiles, userInput);
      const data = await api(`/agents/${agent.id}/run`, {
        method: 'POST',
        body: JSON.stringify({ userInput, fileContext }),
      });

      resultText.textContent = data.output;

      if (data.deleted) {
        showToast(`Agent "${agent.name}" completed and deleted.`, 'success');
        card.remove();
        return;
      }

      statusEl.textContent = data.agent.status;
      try {
        await sendOutputEmailAutomatically(data.output, userInput);
      } catch (emailError) {
        const message = (emailError?.message || '').trim();
        const isSmtpNotConfigured =
          message.toLowerCase().includes('smtp password is missing') ||
          message.toLowerCase().includes('smtp is not configured');

        if (isSmtpNotConfigured) {
          setMailStatus('Mail: Skipped (SMTP not configured).', 'warning');
          showToast('Task completed. Email skipped because SMTP is not configured.', 'info');
        } else {
          setMailStatus(`Mail: Failed (${message}).`, 'error');
          showToast(`Email not sent: ${message}`, 'error');
        }
      }

      showToast(`Task completed by "${agent.name}".`, 'success');
    } catch (error) {
      statusEl.textContent = 'error';
      resultText.textContent = `Error: ${error.message}`;
      showToast(error.message, 'error');
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = 'Run Task';
    }
  });

  deleteBtn.addEventListener('click', async () => {
    try {
      await api(`/agents/${agent.id}`, { method: 'DELETE' });
      card.remove();
      showToast(`Deleted "${agent.name}".`, 'success');
    } catch (error) {
      showToast(error.message, 'error');
    }
  });

  return card;
}

async function loadAgents() {
  try {
    const data = await api('/agents');
    agentsContainer.innerHTML = '';

    if (!data.agents.length) {
      agentsContainer.innerHTML = '<p class="text-slate-400">No agents yet. Create one to get started.</p>';
      return;
    }

    data.agents.forEach((agent) => {
      agentsContainer.appendChild(createAgentCard(agent));
    });
  } catch (error) {
    showToast(error.message, 'error');
  }
}

agentForm.addEventListener('submit', async (event) => {
  event.preventDefault();

  const payload = {
    name: document.getElementById('name').value.trim(),
    role: document.getElementById('role').value.trim(),
    model: document.getElementById('model').value.trim(),
    systemPrompt: document.getElementById('systemPrompt').value.trim(),
    autoDelete: false,
  };

  try {
    await api('/agents', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    agentForm.reset();
    showToast('Agent created.', 'success');
    await loadModels();
    await loadAgents();
  } catch (error) {
    showToast(error.message, 'error');
  }
});

refreshAgents.addEventListener('click', loadAgents);

checkHealth();
loadModels();
loadAgents();
initializeTheme();

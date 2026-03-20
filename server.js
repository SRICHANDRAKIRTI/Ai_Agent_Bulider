import express from 'express';
import cors from 'cors';
import multer from 'multer';
import mammoth from 'mammoth';
import nodemailer from 'nodemailer';
import pdfParse from 'pdf-parse';
import { fromBuffer as pdfToImageFromBuffer } from 'pdf2pic';
import { createWorker } from 'tesseract.js';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  completeAgentRun,
  createAgent,
  deleteAgent,
  getAgentHistory,
  getAgentById,
  getDatabasePath,
  listAgents,
  saveAgentHistory,
  updateAgentStatus,
} from './db.js';

const app = express();
const PORT = 4000;
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://127.0.0.1:11434';
const DEFAULT_SMTP_SENDER = 'prakashamsrichandrakirti@gmail.com';
const SMTP_HOST = process.env.SMTP_HOST || 'smtp.gmail.com';
const SMTP_PORT = Number(process.env.SMTP_PORT) || 587;
const SMTP_USER = process.env.SMTP_USER || DEFAULT_SMTP_SENDER;
const SMTP_PASS = (process.env.SMTP_PASS || '').replace(/\s+/g, '');
const SMTP_FROM = process.env.SMTP_FROM || DEFAULT_SMTP_SENDER;
const MAX_HISTORY_TURNS = 8;
const MAX_HISTORY_MESSAGE_CHARS = 700;
const MAX_FILE_CONTEXT_CHARS = 18000;
const MAX_USER_INPUT_CHARS = 2500;
const MAX_EVIDENCE_BLOCKS = 6;
const MAX_EVIDENCE_CHARS = 12000;
const MIN_GROUNDEDNESS_TARGET = 0.9;
const MAX_PARSED_FILE_CHARS = 120000;
const MAX_OCR_PDF_PAGES = 5;
const MODELS_CACHE_TTL_MS = 20_000;
const HEALTH_CACHE_TTL_MS = 8_000;
const OLLAMA_REQUEST_TIMEOUT_MS = 28_000;
const SUPPORTED_TEXT_EXTENSIONS = new Set([
  'txt',
  'md',
  'csv',
  'json',
  'log',
  'xml',
  'yaml',
  'yml',
  'sql',
  'py',
  'js',
  'ts',
  'html',
  'css',
  'java',
]);
const SUPPORTED_IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff']);
const EVAL_STOPWORDS = new Set([
  'a',
  'an',
  'and',
  'are',
  'as',
  'at',
  'be',
  'by',
  'for',
  'from',
  'has',
  'have',
  'in',
  'is',
  'it',
  'of',
  'on',
  'or',
  'that',
  'the',
  'to',
  'was',
  'were',
  'with',
]);
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 10 * 1024 * 1024,
    files: 8,
  },
});

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '../../frontend');

app.use(cors());
app.use(express.json({ limit: '1mb' }));
app.use(express.static(frontendDir));

let ocrWorkerPromise = null;
let cachedModels = [];
let modelsCacheExpiresAt = 0;
let healthCache = { value: false, expiresAt: 0 };
let smtpTransporter = null;

function generateId() {
  return `agent_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function sanitizeAgent(agent) {
  return {
    id: agent.id,
    name: agent.name,
    role: agent.role,
    model: agent.model,
    systemPrompt: agent.systemPrompt,
    status: agent.status,
    autoDelete: agent.autoDelete,
    createdAt: agent.createdAt,
    lastRunAt: agent.lastRunAt ?? null,
  };
}

function validateCreateAgentInput(body) {
  const name = typeof body.name === 'string' ? body.name.trim() : '';
  const role = typeof body.role === 'string' ? body.role.trim() : '';
  const model = typeof body.model === 'string' ? body.model.trim() : '';
  const systemPrompt = typeof body.systemPrompt === 'string' ? body.systemPrompt.trim() : '';
  const autoDelete = Boolean(body.autoDelete);

  if (!name || !role || !model) {
    return { error: 'name, role, and model are required.' };
  }

  return {
    value: {
      name,
      role,
      model,
      systemPrompt,
      autoDelete,
    },
  };
}

async function getInstalledModels() {
  const now = Date.now();
  if (modelsCacheExpiresAt > now && cachedModels.length) {
    return cachedModels;
  }

  const response = await fetch(`${OLLAMA_URL}/api/tags`);

  if (!response.ok) {
    throw new Error('Unable to fetch installed Ollama models.');
  }

  const data = await response.json();
  const models = Array.isArray(data.models) ? data.models : [];

  cachedModels = models
    .map((entry) => (typeof entry?.name === 'string' ? entry.name.trim() : ''))
    .filter(Boolean);
  modelsCacheExpiresAt = now + MODELS_CACHE_TTL_MS;

  return cachedModels;
}

function resolveModelName(inputModel, installedModels) {
  const requested = (inputModel || '').trim();
  if (!requested) {
    return null;
  }

  const requestedLower = requested.toLowerCase();

  const exactCaseInsensitive = installedModels.find(
    (modelName) => modelName.toLowerCase() === requestedLower
  );
  if (exactCaseInsensitive) {
    return exactCaseInsensitive;
  }

  const requestedWithLatest = requested.includes(':') ? requested : `${requested}:latest`;
  const latestMatch = installedModels.find(
    (modelName) => modelName.toLowerCase() === requestedWithLatest.toLowerCase()
  );
  if (latestMatch) {
    return latestMatch;
  }

  const requestedBase = requestedLower.split(':')[0];
  const requestedNormalized = requestedBase.replace(/[^a-z0-9]/g, '');

  const familyMatch = installedModels.find((modelName) => {
    const installedLower = modelName.toLowerCase();
    const installedBase = installedLower.split(':')[0];
    const installedNormalized = installedBase.replace(/[^a-z0-9]/g, '');

    return (
      installedBase === requestedBase ||
      installedBase.startsWith(requestedBase) ||
      requestedBase.startsWith(installedBase) ||
      installedNormalized === requestedNormalized ||
      installedNormalized.startsWith(requestedNormalized) ||
      requestedNormalized.startsWith(installedNormalized)
    );
  });

  if (familyMatch) {
    return familyMatch;
  }

  return null;
}

function buildModelNotFoundMessage(inputModel, installedModels) {
  const preview = installedModels.slice(0, 8).join(', ');
  const availablePart = preview
    ? `Installed models: ${preview}${installedModels.length > 8 ? ', ...' : ''}.`
    : 'No models are installed yet.';

  return `Model \"${inputModel}\" not found in Ollama. ${availablePart} Run: ollama pull MODEL_NAME`;
}

function isValidEmail(value) {
  return /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test((value || '').trim());
}

function extractEmails(text) {
  const matches = (text || '').match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/gi) || [];
  return Array.from(new Set(matches.map((item) => item.trim())));
}

function resolveReceiverEmail({ explicitTo, userInput, fileContext }) {
  if (isValidEmail(explicitTo)) {
    return explicitTo.trim();
  }

  const fromTask = extractEmails(userInput);
  if (fromTask.length && isValidEmail(fromTask[0])) {
    return fromTask[0];
  }

  const fromFiles = extractEmails(fileContext);
  if (fromFiles.length && isValidEmail(fromFiles[0])) {
    return fromFiles[0];
  }

  return '';
}

function getSmtpConfigError() {
  if (!SMTP_PASS) {
    return 'SMTP password is missing. Set SMTP_PASS (Gmail App Password).';
  }

  if (!SMTP_HOST || !SMTP_USER || !SMTP_FROM) {
    return 'SMTP is not configured. Set SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASS, SMTP_FROM.';
  }

  return null;
}

async function sendEmail({ to, subject, text }) {
  if (!smtpTransporter) {
    smtpTransporter = nodemailer.createTransport({
      host: SMTP_HOST,
      port: SMTP_PORT,
      secure: SMTP_PORT === 465,
      pool: true,
      maxConnections: 3,
      maxMessages: 100,
      auth: {
        user: SMTP_USER,
        pass: SMTP_PASS,
      },
    });
  }

  await smtpTransporter.sendMail({
    from: SMTP_FROM,
    to,
    subject,
    text,
  });
}

function trimText(value, maxChars) {
  return (value || '').slice(0, maxChars);
}

function tokenizeForRanking(value) {
  return (value || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 2);
}

function parseFileContextSections(fileContext) {
  const lines = (fileContext || '').split('\n');
  const sections = [];
  let currentName = '';
  let currentBody = [];

  const flush = () => {
    const body = currentBody.join('\n').trim();
    if (currentName && body) {
      sections.push({
        label: currentName,
        content: body,
      });
    }
    currentName = '';
    currentBody = [];
  };

  lines.forEach((line) => {
    if (line.startsWith('File: ')) {
      flush();
      currentName = line.slice('File: '.length).trim();
      return;
    }

    currentBody.push(line);
  });

  flush();
  return sections;
}

function scoreEvidenceSection(sectionContent, queryTokens) {
  const lower = sectionContent.toLowerCase();
  let score = 0;

  queryTokens.forEach((token) => {
    const matches = lower.match(new RegExp(`\\b${token}\\b`, 'g'));
    if (matches?.length) {
      score += matches.length;
    }
  });

  const hasEmail = /[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}/i.test(sectionContent);
  const hasPhone = /\+?\d[\d\s\-()]{7,}\d/.test(sectionContent);
  const hasYears = /\b\d+\+?\s+years?\b/i.test(sectionContent);

  if (queryTokens.includes('email') && hasEmail) {
    score += 6;
  }
  if ((queryTokens.includes('phone') || queryTokens.includes('contact') || queryTokens.includes('mobile')) && hasPhone) {
    score += 5;
  }
  if ((queryTokens.includes('experience') || queryTokens.includes('years')) && hasYears) {
    score += 5;
  }

  return score;
}

function detectRequestedFacts(userInput) {
  const value = (userInput || '').toLowerCase();
  return {
    wantsEmail: /\bemail\b/.test(value),
    wantsPhone: /\b(phone|contact|mobile)\b/.test(value),
    wantsExperience: /\b(experience|years?)\b/.test(value),
    wantsName: /\bname\b/.test(value),
  };
}

function extractDeterministicFacts(userInput, evidenceText) {
  const requested = detectRequestedFacts(userInput);
  const source = evidenceText || '';
  if (!source.trim()) {
    return '';
  }

  const parts = [];

  if (requested.wantsEmail) {
    const emailMatch = source.match(/[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i);
    if (emailMatch?.[0]) {
      parts.push(`Email: ${emailMatch[0]}`);
    }
  }

  if (requested.wantsPhone) {
    const phoneMatch = source.match(/\+?\d[\d\s\-()]{7,}\d/);
    if (phoneMatch?.[0]) {
      parts.push(`Phone: ${phoneMatch[0].replace(/\s+/g, ' ').trim()}`);
    }
  }

  if (requested.wantsExperience) {
    const yearsMatch = source.match(/\b\d+\+?\s+years?\b/i);
    if (yearsMatch?.[0]) {
      parts.push(`Experience: ${yearsMatch[0]}`);
    }
  }

  if (requested.wantsName) {
    const nameMatch = source.match(/(?:^|\n)\s*(?:name\s*[:\-]\s*)([^\n]+)/i);
    if (nameMatch?.[1]) {
      parts.push(`Name: ${nameMatch[1].trim()}`);
    }
  }

  return parts.join('\n');
}

function tokenizeForEval(value) {
  return (value || '')
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 2 && !EVAL_STOPWORDS.has(token));
}

function computePrecisionRecallF1(expectedAnswer, actualAnswer) {
  const expectedTokens = tokenizeForEval(expectedAnswer);
  const actualTokens = tokenizeForEval(actualAnswer);

  if (!expectedTokens.length && !actualTokens.length) {
    return { precision: 1, recall: 1, f1: 1 };
  }

  if (!expectedTokens.length || !actualTokens.length) {
    return { precision: 0, recall: 0, f1: 0 };
  }

  const expectedSet = new Set(expectedTokens);
  const actualSet = new Set(actualTokens);

  let overlap = 0;
  actualSet.forEach((token) => {
    if (expectedSet.has(token)) {
      overlap += 1;
    }
  });

  const precision = overlap / actualSet.size;
  const recall = overlap / expectedSet.size;
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);

  return {
    precision,
    recall,
    f1,
  };
}

function computeGroundedness(answer, fileContext) {
  const answerTokens = tokenizeForEval(answer);
  const evidenceTokens = new Set(tokenizeForEval(fileContext));

  if (!answerTokens.length) {
    return 0;
  }

  let groundedCount = 0;
  answerTokens.forEach((token) => {
    if (evidenceTokens.has(token)) {
      groundedCount += 1;
    }
  });

  return groundedCount / answerTokens.length;
}

function buildGroundedFileContext(fileContext, userInput) {
  const sections = parseFileContextSections(fileContext);
  if (!sections.length) {
    return '';
  }

  const queryTokens = tokenizeForRanking(userInput);
  const ranked = sections
    .map((section) => ({
      ...section,
      score: scoreEvidenceSection(section.content, queryTokens),
    }))
    .sort((left, right) => {
      if (right.score !== left.score) {
        return right.score - left.score;
      }
      return left.label.localeCompare(right.label);
    });

  const selected = (queryTokens.length ? ranked : sections)
    .slice(0, MAX_EVIDENCE_BLOCKS)
    .map((section) => `File: ${section.label}\n${section.content}`);

  return trimText(selected.join('\n\n'), MAX_EVIDENCE_CHARS);
}

function getFileExtension(fileName) {
  const value = (fileName || '').toLowerCase();
  const index = value.lastIndexOf('.');
  return index === -1 ? '' : value.slice(index + 1);
}

function normalizeExtractedText(value) {
  return (value || '').replace(/\u0000/g, '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim();
}

async function getOcrWorker() {
  if (!ocrWorkerPromise) {
    ocrWorkerPromise = createWorker('eng');
  }

  return ocrWorkerPromise;
}

async function runOcrOnImageBuffer(imageBuffer) {
  const worker = await getOcrWorker();
  const result = await worker.recognize(imageBuffer);
  const text = result?.data?.text || '';
  return normalizeExtractedText(text);
}

async function extractPdfTextWithOcrFallback(buffer) {
  const parsedPdf = await pdfParse(buffer);
  const parsedText = normalizeExtractedText(parsedPdf.text || '');
  if (parsedText) {
    return {
      content: parsedText,
    };
  }

  try {
    const converter = pdfToImageFromBuffer(buffer, {
      density: 180,
      format: 'png',
      width: 1400,
      height: 1800,
      preserveAspectRatio: true,
    });
    const pages = await converter.bulk(-1, { responseType: 'buffer' });

    if (!Array.isArray(pages) || !pages.length) {
      return {
        reason: 'empty or unreadable PDF content',
      };
    }

    const ocrSections = [];
    const limitedPages = pages.slice(0, MAX_OCR_PDF_PAGES);
    for (const page of limitedPages) {
      if (!page?.buffer) {
        continue;
      }

      const pageText = await runOcrOnImageBuffer(page.buffer);
      if (!pageText) {
        continue;
      }

      const pageNumber = page.page || ocrSections.length + 1;
      ocrSections.push(`Page ${pageNumber}:\n${pageText}`);
    }

    const combined = normalizeExtractedText(ocrSections.join('\n\n'));
    if (!combined) {
      return {
        reason: 'OCR could not extract readable text from this PDF',
      };
    }

    return {
      content: combined,
    };
  } catch {
    return {
      reason:
        'OCR fallback unavailable. Install GraphicsMagick + Ghostscript for scanned PDF support.',
    };
  }
}

async function extractUploadedFileText(file) {
  const extension = getFileExtension(file.originalname);
  const mimeType = (file.mimetype || '').toLowerCase();
  let extractedText = '';

  if (mimeType.startsWith('text/') || SUPPORTED_TEXT_EXTENSIONS.has(extension)) {
    extractedText = file.buffer.toString('utf8');
  } else if (extension === 'pdf') {
    const data = await extractPdfTextWithOcrFallback(file.buffer);

    if (!data.content) {
      return {
        supported: true,
        reason: data.reason || 'empty or unreadable content',
      };
    }

    extractedText = data.content;
  } else if (extension === 'docx') {
    const data = await mammoth.extractRawText({ buffer: file.buffer });
    extractedText = data.value || '';
  } else if (mimeType.startsWith('image/') || SUPPORTED_IMAGE_EXTENSIONS.has(extension)) {
    extractedText = await runOcrOnImageBuffer(file.buffer);
  } else {
    return {
      supported: false,
      reason: 'unsupported file type',
    };
  }

  const normalized = normalizeExtractedText(extractedText);
  if (!normalized) {
    return {
      supported: true,
      reason: 'empty or unreadable content',
    };
  }

  return {
    supported: true,
    content: normalized.slice(0, MAX_PARSED_FILE_CHARS),
  };
}

async function callOllama({ model, prompt }) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), OLLAMA_REQUEST_TIMEOUT_MS);

  let response;
  try {
    response = await fetch(`${OLLAMA_URL}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        prompt,
        stream: false,
        keep_alive: '10m',
        options: {
          num_ctx: 2048,
          num_predict: 260,
          temperature: 0,
          top_k: 20,
          top_p: 0.85,
          repeat_penalty: 1.1,
        },
      }),
      signal: controller.signal,
    });
  } catch (error) {
    if (error?.name === 'AbortError') {
      throw new Error('Response exceeded 30s budget. Try a shorter task or smaller uploaded content.');
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Ollama error (${response.status}): ${text || 'unknown error'}`);
  }

  const data = await response.json();
  const responseText = typeof data.response === 'string' ? data.response : '';
  const messageText = typeof data?.message?.content === 'string' ? data.message.content : '';
  return (responseText || messageText || '').trim();
}

function buildPrompt(agent, userInput, fileContext = '', historyMessages = []) {
  const defaultSystem = `You are ${agent.name}, a ${agent.role}. Be clear, practical, and concise.`;
  const system = agent.systemPrompt || defaultSystem;

  const recentHistory = Array.isArray(historyMessages)
    ? historyMessages
        .filter((item) => item && (item.role === 'user' || item.role === 'assistant'))
        .slice(-MAX_HISTORY_TURNS * 2)
        .map((item) => ({
          role: item.role,
          content: trimText(item.content || '', MAX_HISTORY_MESSAGE_CHARS),
        }))
    : [];

  const historySection = recentHistory.length
    ? `\n\nConversation so far:\n${recentHistory
        .map((item) => `${item.role === 'assistant' ? 'Assistant' : 'User'}: ${item.content}`)
        .join('\n\n')}`
    : '';

  const trimmedFileContext =
    typeof fileContext === 'string' ? trimText(fileContext.trim(), MAX_FILE_CONTEXT_CHARS) : '';
  const trimmedUserInput = trimText(userInput, MAX_USER_INPUT_CHARS);
  const groundedContext = buildGroundedFileContext(trimmedFileContext, trimmedUserInput);
  if (!trimmedFileContext) {
    return `${system}${historySection}\n\nCurrent user task:\n${trimmedUserInput}`;
  }

  return `${system}${historySection}\n\nCurrent user task:\n${trimmedUserInput}\n\nInstructions:\n- Use ONLY the evidence from attached excerpts for factual claims.\n- Start with a direct answer, then add 2-4 concise supporting points.\n- If evidence is insufficient, explicitly say \"Insufficient evidence in uploaded documents\".\n- Do not invent missing details.\n\nMost relevant evidence excerpts:\n${groundedContext || trimmedFileContext}`;
}

function buildRefinementPrompt({ agent, userInput, groundedContext, draftOutput }) {
  const defaultSystem = `You are ${agent.name}, a ${agent.role}. Be clear, practical, and concise.`;
  const system = agent.systemPrompt || defaultSystem;

  return `${system}\n\nTask:\n${userInput}\n\nEvidence (authoritative):\n${groundedContext || 'No evidence provided.'}\n\nDraft answer:\n${draftOutput || ''}\n\nRewrite the answer for maximum factual accuracy.\nRules:\n- Keep only claims supported by evidence.\n- Remove hallucinations and uncertain claims.\n- If evidence is missing, say exactly: "Insufficient evidence in uploaded documents".\n- Return only the final answer text.`;
}

function selectBestAnswer(candidates, groundedContext, userInput) {
  const items = candidates
    .map((text) => (text || '').trim())
    .filter(Boolean)
    .map((text) => ({
      text,
      groundedness: groundedContext ? computeGroundedness(text, groundedContext) : 1,
      relevance: computeGroundedness(text, userInput),
    }));

  if (!items.length) {
    return '';
  }

  items.sort((left, right) => {
    if (right.groundedness !== left.groundedness) {
      return right.groundedness - left.groundedness;
    }
    return right.relevance - left.relevance;
  });

  return items[0].text;
}

async function generateHighAccuracyOutput({ agent, userInput, fileContext, historyMessages, model }) {
  const prompt = buildPrompt(agent, userInput, fileContext, historyMessages);
  const groundedContext = buildGroundedFileContext(fileContext || '', userInput);
  const deterministicFacts = extractDeterministicFacts(userInput, groundedContext || fileContext || '');

  if (deterministicFacts) {
    return deterministicFacts;
  }

  let draft = await callOllama({ model, prompt });
  if (!draft) {
    draft = await callOllama({
      model,
      prompt: `${prompt}\n\nReturn a direct final answer now in plain text. Do not return an empty response.`,
    });
  }

  const refinementPrompt = buildRefinementPrompt({
    agent,
    userInput,
    groundedContext,
    draftOutput: draft,
  });
  const refined = await callOllama({ model, prompt: refinementPrompt });

  let output = selectBestAnswer([draft, refined], groundedContext, userInput);

  if (groundedContext) {
    let groundedness = computeGroundedness(output, groundedContext);
    if (groundedness < MIN_GROUNDEDNESS_TARGET) {
      const strictPrompt = `${buildPrompt(agent, userInput, groundedContext, historyMessages)}\n\nReturn only factual details directly present in evidence. Do not infer missing facts.`;
      const strictAnswer = await callOllama({ model, prompt: strictPrompt });
      output = selectBestAnswer([output, strictAnswer], groundedContext, userInput);
      groundedness = computeGroundedness(output, groundedContext);

      if (groundedness < MIN_GROUNDEDNESS_TARGET) {
        output = 'Insufficient evidence in uploaded documents';
      }
    }
  }

  if (!output) {
    output = 'Model returned no text output for this request. Please try with a shorter or clearer task.';
  }

  return output;
}

app.get('/api/health', async (_req, res) => {
  const now = Date.now();
  if (healthCache.expiresAt > now) {
    return res.json({ ok: true, ollamaReachable: healthCache.value });
  }

  let ollamaReachable = false;

  try {
    const response = await fetch(`${OLLAMA_URL}/api/tags`);
    ollamaReachable = response.ok;
  } catch {
    ollamaReachable = false;
  }

  healthCache = {
    value: ollamaReachable,
    expiresAt: now + HEALTH_CACHE_TTL_MS,
  };

  res.json({ ok: true, ollamaReachable });
});

app.get('/api/models', async (_req, res) => {
  try {
    const models = await getInstalledModels();
    return res.json({ models });
  } catch (error) {
    return res.status(503).json({ error: error.message || 'Unable to fetch models.' });
  }
});

app.post('/api/parse-files', upload.array('files', 8), async (req, res) => {
  const files = Array.isArray(req.files) ? req.files : [];
  if (!files.length) {
    return res.status(400).json({ error: 'No files uploaded.' });
  }

  const parsedFiles = [];
  const skippedFiles = [];

  for (const file of files) {
    try {
      const extracted = await extractUploadedFileText(file);

      if (!extracted.supported || !extracted.content) {
        skippedFiles.push({
          name: file.originalname,
          reason: extracted.reason || 'could not extract text',
        });
        continue;
      }

      parsedFiles.push({
        name: file.originalname,
        content: extracted.content,
      });
    } catch (error) {
      skippedFiles.push({
        name: file.originalname,
        reason: error?.message || 'failed to parse file',
      });
    }
  }

  return res.json({
    files: parsedFiles,
    skipped: skippedFiles,
  });
});

app.get('/api/agents', (_req, res) => {
  res.json({
    agents: listAgents().map(sanitizeAgent),
  });
});

app.post('/api/agents', (req, res) => {
  const parsed = validateCreateAgentInput(req.body);

  if (parsed.error) {
    return res.status(400).json({ error: parsed.error });
  }

  const id = generateId();
  const now = new Date().toISOString();

  const agent = {
    id,
    ...parsed.value,
    status: 'idle',
    createdAt: now,
    lastRunAt: null,
  };

  const savedAgent = createAgent(agent);
  return res.status(201).json({ agent: sanitizeAgent(savedAgent) });
});

app.post('/api/agents/:id/run', async (req, res) => {
  const agent = getAgentById(req.params.id);

  if (!agent) {
    return res.status(404).json({ error: 'Agent not found.' });
  }

  const userInput = typeof req.body.userInput === 'string' ? req.body.userInput.trim() : '';
  const fileContext = typeof req.body.fileContext === 'string' ? req.body.fileContext : '';
  if (!userInput) {
    return res.status(400).json({ error: 'userInput is required.' });
  }

  if (agent.status === 'running') {
    return res.status(409).json({ error: 'Agent is already running.' });
  }

  updateAgentStatus(agent.id, 'running');

  try {
    const installedModels = await getInstalledModels();
    const resolvedModel = resolveModelName(agent.model, installedModels);

    if (!resolvedModel) {
      throw new Error(buildModelNotFoundMessage(agent.model, installedModels));
    }

    const historyMessages = getAgentHistory(agent.id);
    const output = await generateHighAccuracyOutput({
      agent,
      userInput,
      fileContext,
      historyMessages,
      model: resolvedModel,
    });

    const nextHistory = [...historyMessages, { role: 'user', content: userInput }, { role: 'assistant', content: output }]
      .slice(-MAX_HISTORY_TURNS * 2);
    saveAgentHistory(agent.id, nextHistory);

    const lastRunAt = new Date().toISOString();
    const completedAgent = completeAgentRun(agent.id, 'completed', lastRunAt);

    return res.json({
      deleted: false,
      output,
      agent: sanitizeAgent(completedAgent),
    });
  } catch (error) {
    updateAgentStatus(agent.id, 'error');
    return res.status(500).json({ error: error.message || 'Task execution failed.' });
  }
});

app.post('/api/agents/:id/send-email', async (req, res) => {
  const agent = getAgentById(req.params.id);
  if (!agent) {
    return res.status(404).json({ error: 'Agent not found.' });
  }

  const subject = typeof req.body.subject === 'string' ? req.body.subject.trim() : '';
  const output = typeof req.body.output === 'string' ? req.body.output.trim() : '';
  const explicitTo = typeof req.body.to === 'string' ? req.body.to.trim() : '';
  const userInput = typeof req.body.userInput === 'string' ? req.body.userInput.trim() : '';
  const fileContext = typeof req.body.fileContext === 'string' ? req.body.fileContext : '';

  if (!output) {
    return res.status(400).json({ error: 'Output is required.' });
  }

  const receiverEmail = resolveReceiverEmail({
    explicitTo,
    userInput,
    fileContext,
  });

  if (!receiverEmail) {
    return res.status(400).json({
      error: 'No valid receiver email found in input task or uploaded file content.',
    });
  }

  const smtpError = getSmtpConfigError();
  if (smtpError) {
    return res.status(500).json({ error: smtpError });
  }

  try {
    const emailSubject = subject || `Agent Output: ${agent.name}`;
    const emailBody = `Agent: ${agent.name}\nRole: ${agent.role}\nModel: ${agent.model}\n\nOutput:\n${output}`;

    await sendEmail({
      to: receiverEmail,
      subject: emailSubject,
      text: emailBody,
    });

    return res.json({ success: true, to: receiverEmail, from: SMTP_FROM });
  } catch (error) {
    const message = error?.message || 'Failed to send email.';
    if (error?.code === 'EAUTH') {
      return res.status(500).json({
        error: 'SMTP authentication failed. Check Gmail App Password in SMTP_PASS.',
      });
    }
    if (error?.code === 'ETIMEDOUT' || error?.code === 'ESOCKET') {
      return res.status(500).json({ error: 'SMTP connection failed. Check network and SMTP_HOST/SMTP_PORT.' });
    }
    return res.status(500).json({ error: message });
  }
});

app.post('/api/evaluate', async (req, res) => {
  const testCases = Array.isArray(req.body.testCases) ? req.body.testCases : [];
  if (!testCases.length) {
    return res.status(400).json({ error: 'testCases array is required.' });
  }

  if (testCases.length > 25) {
    return res.status(400).json({ error: 'Maximum 25 test cases allowed per evaluation run.' });
  }

  try {
    const installedModels = await getInstalledModels();
    const requestedModel = typeof req.body.model === 'string' ? req.body.model.trim() : '';
    const selectedModel = resolveModelName(requestedModel || installedModels[0], installedModels);

    if (!selectedModel) {
      return res.status(400).json({ error: 'No valid model available for evaluation.' });
    }

    const evalAgent = {
      name: 'EvaluationAgent',
      role: typeof req.body.role === 'string' && req.body.role.trim() ? req.body.role.trim() : 'Analyst',
      systemPrompt:
        typeof req.body.systemPrompt === 'string' && req.body.systemPrompt.trim()
          ? req.body.systemPrompt.trim()
          : 'Answer strictly from provided evidence. If unknown, say insufficient evidence.',
    };

    const details = [];
    let passed = 0;
    let evaluatedCount = 0;
    let precisionSum = 0;
    let recallSum = 0;
    let f1Sum = 0;
    let groundednessSum = 0;

    for (let index = 0; index < testCases.length; index += 1) {
      const testCase = testCases[index] || {};
      const question = typeof testCase.question === 'string' ? testCase.question.trim() : '';
      const expectedAnswer =
        typeof testCase.expectedAnswer === 'string' ? testCase.expectedAnswer.trim() : '';
      const fileContext = typeof testCase.fileContext === 'string' ? testCase.fileContext : '';

      if (!question || !expectedAnswer) {
        details.push({
          index,
          passed: false,
          error: 'question and expectedAnswer are required for each test case.',
        });
        continue;
      }

      const output = await generateHighAccuracyOutput({
        agent: evalAgent,
        userInput: question,
        fileContext,
        historyMessages: [],
        model: selectedModel,
      });

      const { precision, recall, f1 } = computePrecisionRecallF1(expectedAnswer, output);
      const groundedness = fileContext ? computeGroundedness(output, fileContext) : 1;
      const casePassed = f1 >= 0.75 && groundedness >= 0.7;
      evaluatedCount += 1;

      if (casePassed) {
        passed += 1;
      }

      precisionSum += precision;
      recallSum += recall;
      f1Sum += f1;
      groundednessSum += groundedness;

      details.push({
        index,
        passed: casePassed,
        question,
        expectedAnswer,
        output,
        metrics: {
          precision: Number(precision.toFixed(4)),
          recall: Number(recall.toFixed(4)),
          f1: Number(f1.toFixed(4)),
          groundedness: Number(groundedness.toFixed(4)),
        },
      });
    }

    const total = testCases.length;
    const denominator = evaluatedCount || 1;
    const averages = {
      precision: Number((precisionSum / denominator).toFixed(4)),
      recall: Number((recallSum / denominator).toFixed(4)),
      f1: Number((f1Sum / denominator).toFixed(4)),
      groundedness: Number((groundednessSum / denominator).toFixed(4)),
    };

    return res.json({
      model: selectedModel,
      total,
      evaluated: evaluatedCount,
      passed,
      accuracyPercent: Number(((passed / total) * 100).toFixed(2)),
      averages,
      details,
    });
  } catch (error) {
    return res.status(500).json({ error: error.message || 'Evaluation failed.' });
  }
});

app.delete('/api/agents/:id', (req, res) => {
  const deleted = deleteAgent(req.params.id);

  if (!deleted) {
    return res.status(404).json({ error: 'Agent not found.' });
  }

  return res.json({ success: true });
});

app.get('*', (_req, res) => {
  res.sendFile(path.join(frontendDir, 'index.html'));
});

function startServer(port, attemptsLeft = 10) {
  const server = app.listen(port, () => {
    console.log(`AI Agents Builder running on http://localhost:${port}`);
    console.log(`Using Ollama endpoint: ${OLLAMA_URL}`);
    console.log(`SQLite database: ${getDatabasePath()}`);
  });

  server.on('error', (error) => {
    if (error?.code === 'EADDRINUSE' && attemptsLeft > 0) {
      const fallbackPort = port + 1;
      console.warn(`Port ${port} is busy. Retrying on ${fallbackPort}...`);
      startServer(fallbackPort, attemptsLeft - 1);
      return;
    }

    throw error;
  });
}

startServer(PORT);

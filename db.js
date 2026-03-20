import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { DatabaseSync } from 'node:sqlite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const dataDir = path.resolve(__dirname, '../data');
const dbPath = path.join(dataDir, 'agents.db');

fs.mkdirSync(dataDir, { recursive: true });

const db = new DatabaseSync(dbPath);
db.exec('PRAGMA journal_mode = WAL');

db.exec(`
  CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    model TEXT NOT NULL,
    system_prompt TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    auto_delete INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    last_run_at TEXT
  )
`);

db.exec(`
  CREATE TABLE IF NOT EXISTS agent_history (
    agent_id TEXT PRIMARY KEY,
    messages_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY(agent_id) REFERENCES agents(id) ON DELETE CASCADE
  )
`);

function mapAgentRow(row) {
  if (!row) {
    return null;
  }

  return {
    id: row.id,
    name: row.name,
    role: row.role,
    model: row.model,
    systemPrompt: row.system_prompt,
    status: row.status,
    autoDelete: Boolean(row.auto_delete),
    createdAt: row.created_at,
    lastRunAt: row.last_run_at,
  };
}

export function getDatabasePath() {
  return dbPath;
}

export function listAgents() {
  const rows = db.prepare('SELECT * FROM agents ORDER BY created_at DESC').all();
  return rows.map(mapAgentRow);
}

export function getAgentById(id) {
  const row = db.prepare('SELECT * FROM agents WHERE id = ?').get(id);
  return mapAgentRow(row);
}

export function createAgent(agent) {
  db.prepare(
    `INSERT INTO agents (
      id, name, role, model, system_prompt, status, auto_delete, created_at, last_run_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
  ).run(
    agent.id,
    agent.name,
    agent.role,
    agent.model,
    agent.systemPrompt,
    agent.status,
    agent.autoDelete ? 1 : 0,
    agent.createdAt,
    agent.lastRunAt
  );

  db.prepare('INSERT OR REPLACE INTO agent_history (agent_id, messages_json) VALUES (?, ?)').run(
    agent.id,
    '[]'
  );

  return getAgentById(agent.id);
}

export function getAgentHistory(id) {
  const row = db.prepare('SELECT messages_json FROM agent_history WHERE agent_id = ?').get(id);
  if (!row) {
    return [];
  }

  try {
    const parsed = JSON.parse(row.messages_json);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export function saveAgentHistory(id, messages) {
  const normalized = Array.isArray(messages) ? messages : [];
  db.prepare('INSERT OR REPLACE INTO agent_history (agent_id, messages_json) VALUES (?, ?)').run(
    id,
    JSON.stringify(normalized)
  );
}

export function updateAgentStatus(id, status) {
  db.prepare('UPDATE agents SET status = ? WHERE id = ?').run(status, id);
  return getAgentById(id);
}

export function completeAgentRun(id, status, lastRunAt) {
  db.prepare('UPDATE agents SET status = ?, last_run_at = ? WHERE id = ?').run(status, lastRunAt, id);
  return getAgentById(id);
}

export function deleteAgent(id) {
  db.prepare('DELETE FROM agent_history WHERE agent_id = ?').run(id);
  const result = db.prepare('DELETE FROM agents WHERE id = ?').run(id);
  return result.changes > 0;
}

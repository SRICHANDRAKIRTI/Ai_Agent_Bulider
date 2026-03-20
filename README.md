# AI Agents Builder (Ollama + Custom Backend)

This project lets you:

- Create multiple AI agents from user-defined inputs.
- Run tasks per agent.
- Auto-delete agents after work is done (optional per agent).
- Manage agents from a user-friendly web UI.
- Persist agents in SQLite so they survive backend restarts.

No prebuilt agent APIs are used. Agent orchestration is implemented directly in custom Node.js code.

## Project Structure

```text
Infynd_hackathon/
  backend/
    package.json
    src/
      db.js
      server.js
    data/
      agents.db
  frontend/
    index.html
    app.js
  README.md
```

## Prerequisites

- Node.js 18+
- Ollama installed and running locally

## 1) Start Ollama

Run Ollama and pull a model, for example:

```bash
ollama serve
ollama pull llama3.1:8b
```

## 2) Install backend dependencies

```bash
cd backend
npm install
```

## 3) Start the app

```bash
npm start
```

App URL:

- http://localhost:4000

## Environment Variables (Optional)

- `PORT` (default: `4000`)
- `OLLAMA_URL` (default: `http://127.0.0.1:11434`)
- `SMTP_HOST` (default: `smtp.gmail.com`)
- `SMTP_PORT` (default: `587`)
- `SMTP_USER` (default: `prakashamsrichandrakirti@gmail.com`)
- `SMTP_FROM` (default: `prakashamsrichandrakirti@gmail.com`)
- `SMTP_PASS` (**required**: Gmail App Password)

### Email Agent Setup (Gmail)

The email agent is linked by default to sender address `prakashamsrichandrakirti@gmail.com`.
It sends output only when you explicitly provide a valid receiver mail ID in the UI.
If no mail ID is provided, the agent only executes the system prompt and returns output in-app.

Set Gmail app password before starting backend (PowerShell):

```powershell
$env:SMTP_PASS = "YOUR_16_CHAR_GMAIL_APP_PASSWORD"
npm start
```

## SQLite Persistence

- Database file: `backend/data/agents.db`
- Engine: built-in Node.js SQLite module (`node:sqlite`)
- Agents are saved in SQLite and loaded from DB automatically on server startup.
- Agents marked with auto-delete are removed from SQLite after task completion.

Example:

```bash
set PORT=4000
set OLLAMA_URL=http://127.0.0.1:11434
npm start
```

## API Endpoints

- `GET /api/health` — backend and Ollama reachability.
- `GET /api/agents` — list agents.
- `POST /api/agents` — create agent.
- `POST /api/agents/:id/run` — run task for an agent.
- `DELETE /api/agents/:id` — delete agent.
- `POST /api/evaluate` — run automatic evaluation over test cases and return precision/groundedness/accuracy.

### Evaluation Endpoint

Use this to continuously track measured answer quality for your current model and prompts.

Sample PowerShell request:

```powershell
$payload = @{
  model = "deepseek"
  testCases = @(
    @{
      question = "What is the candidate email and years of experience?"
      expectedAnswer = "test.user@example.com, 5 years"
      fileContext = "Candidate has 5 years in Node.js. Candidate email is test.user@example.com"
    }
  )
} | ConvertTo-Json -Depth 6

Invoke-RestMethod -Method Post -Uri http://localhost:4000/api/evaluate -ContentType 'application/json' -Body $payload | ConvertTo-Json -Depth 8
```

Response fields:

- `accuracyPercent`: pass-rate across all test cases.
- `averages.precision`, `averages.recall`, `averages.f1`, `averages.groundedness`.
- `details[]`: per-case output and metrics.

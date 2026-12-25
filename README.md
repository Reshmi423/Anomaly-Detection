# Enterprise Agentic AI Platform

An experimental enterprise workflow platform combining an API layer, agent-driven actions, workflow orchestration, human approval, support-ticket operations, and audit logging.

> **Project status:** Active development / prototype. This project is not yet production-ready.

## Overview

The platform demonstrates an AI-assisted enterprise workflow in which important operational actions remain under human control.

A typical workflow:

1. A client submits a request through the API.
2. The workflow is orchestrated and an action is prepared.
3. An approval request is created.
4. A human reviewer approves or rejects the action.
5. An approved action is executed.
6. The result and audit event are recorded.
7. The workflow can be resumed using its thread identifier.

The current implementation focuses on support-ticket workflows and approval-controlled execution.

## Key Capabilities

### API and validation
- FastAPI application with workflow endpoints.
- Pydantic request schemas.
- Required-field validation and rejection of blank or common placeholder values.
- Validation of supported approval decisions and ticket statuses.

### Support-ticket actions
- Create, look up, and update support tickets.
- Validate customer identifiers, issue descriptions, and priority values.
- Supported priorities: `low`, `medium`, `high`.
- Supported statuses: `open`, `in_progress`, `closed`.

### Human-in-the-loop approval
- Create approval requests for proposed actions.
- Approve or reject pending requests.
- Require approval before action execution.
- Track execution states including `not_executed`, `executing`, `executed`, and `failed`.
- Reject a second execution claim after a request has already been claimed or executed.

### Workflow orchestration and audit
- Invoke and resume workflows through API endpoints.
- Use thread identifiers to associate workflow state.
- Persist workflow checkpoints using SQLite.
- Record approval and action-execution events in audit logs.

## Technology Stack

The current development setup uses:
- Python 3.12
- FastAPI
- Pydantic
- LangGraph
- Ollama for local model runtime
- SQLite for workflow checkpoint persistence
- JSON / JSONL for local business records and audit events
- Pytest for automated tests

Use the repository dependency configuration as the source of truth for exact package versions.

## Architecture

```text
Client / API Caller
       |
       v
FastAPI Application
       |
       v
Request Schema Validation
       |
       v
Workflow Orchestration
       |
       v
Agent / Action Preparation
       |
       v
Approval Request
       |
       v
Human Reviewer (approve / reject)
       |
       v
Approved Action Execution
       |
       v
Support-Ticket Tool
       |
       +------> Business Records
       |
       +------> Audit Logger
       |
       v
Workflow Result / Response
```

This is a conceptual view of the workflow; implementation details may evolve.

## Project Structure

The following is a high-level guide to the known components. Verify the current working tree before relying on every path.

```text
Enterprise-Agentic-AI-Platform/
├── backend/
│   ├── agents/
│   │   └── action.py
│   ├── approval/
│   │   └── approval_manager.py
│   ├── tools/
│   │   └── support_ticket.py
│   ├── orchestration/
│   │   └── graph.py
│   ├── monitoring/
│   │   └── audit_logger.py
│   ├── api_schemas.py
│   └── main.py
├── data/
│   └── business/
│       ├── orders.json
│       ├── support_tickets.json
│       ├── approval_requests.json
│       └── audit_logs.jsonl
├── experiments/
├── tests/
│   └── test_approval_failure.py
├── pyproject.toml
└── README.md
```

Do not commit local business data, databases, generated experiment outputs, virtual environments, or secrets unless intentionally sanitized and required.

## Local Development Setup

Commands below are for Windows PowerShell.

### 1. Clone the repository

```powershell
git clone <YOUR-REPOSITORY-URL>
cd Enterprise-Agentic-AI-Platform
```

If you are already working in the project directory, do not clone over it.

### 2. Create and activate a virtual environment

```powershell
py -3.12 -m venv venv312
.\venv312\Scripts\Activate.ps1
```

### 3. Install dependencies

If `pyproject.toml` defines the project dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -e .
```

Otherwise, follow the dependency instructions in the repository's configuration.

### 4. Configure local services

The development setup has used Ollama with a local model. Install and start Ollama separately if the configured workflow requires it. Confirm the model name and application settings in the project configuration.

Never commit API keys, passwords, tokens, `.env` files, or other secrets. Use environment variables or a sanitized `.env.example` for configuration documentation.

### 5. Start the API

From the project root:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Keep the server terminal open while testing.

### 6. Open API documentation

- Swagger UI: `http://127.0.0.1:8000/docs`
- Health endpoint: `http://127.0.0.1:8000/health` (if enabled in the current application)

Use the running Swagger documentation as the source of truth for request and response schemas.

## Workflow API

The development workflow has used these endpoints:

| Endpoint | Purpose |
|---|---|
| `POST /workflow/invoke` | Submit a customer request and start a workflow |
| `POST /workflow/resume` | Resume a workflow after an approval decision |
| `GET /health` | Check application health |

Check `/docs` for the exact payloads and current endpoint behavior.

## Support-Ticket Data

The support-ticket tool supports:
- Creating a ticket with a customer identifier, issue description, and priority.
- Looking up a ticket by its identifier.
- Updating a ticket to a supported status.

Local JSON records and SQLite checkpoint files are development data. Back them up before manual edits or cleanup.

## Testing

Run the test suite from the project root:

```powershell
python -m pytest -v
```

### Current committed test coverage

The initial committed test file is `tests/test_approval_failure.py`.

| Test | Purpose |
|---|---|
| `test_ticket_creation_failure_is_recorded` | Simulates an API timeout and verifies the controlled failure result and calls to failure-completion and audit-logging functions. |
| `test_duplicate_execution_does_not_create_ticket` | Simulates a successful first execution claim and a rejected second claim, then verifies ticket creation is called only once. |

**Recorded result:** 2 tests passed.

**Testing limitation:** These are mock-based unit tests. They verify function interactions under simulated conditions; they do not yet prove persistent failure-state handling, recovery/retry behavior, database-level atomicity, or safe concurrent execution.

## Security and Reliability Considerations

Before using this platform with real enterprise data or production systems:
- Add authentication and authorization to API endpoints.
- Store secrets securely and keep them out of source control.
- Validate and sanitize external inputs.
- Use atomic writes and appropriate locking or transactional storage for shared state.
- Make approval execution safe under concurrent requests.
- Define retry, timeout, and recovery behavior for failed executions.
- Protect audit logs against unauthorized modification.
- Add structured logging, monitoring, and alerting.
- Add integration and end-to-end tests.
- Define data retention, backup, and recovery procedures.
- Review privacy and access controls before processing customer information.

## Current Limitations

- The current test suite is small and primarily mock-based.
- Persistent failure-state behavior requires further integration testing.
- Recovery and retry handling need additional design and validation.
- Concurrent execution safety requires dedicated tests and appropriate storage controls.
- The prototype should not be described as production-ready.

## Planned Next Steps

1. Add integration tests that verify failure states are persisted correctly.
2. Design and test safe recovery and retry behavior.
3. Add concurrent execution tests to detect duplicate actions and race conditions.
4. Improve persistence reliability with atomic operations or transactional storage.
5. Add authentication, authorization, and secure configuration management.
6. Expand API, workflow, and end-to-end test coverage.
7. Document deployment, monitoring, backup, and operational procedures.

## GitHub Development Branch

The initial failure-handling and duplicate-execution tests were pushed to:

- **Branch:** `enterprise-agentic-ai-platform`
- **Commit:** `6674b61` — `Add failure handling and duplicate ticket prevention tests`

The existing `main` branch was left unchanged.

## Contributing

1. Create a focused branch for each change.
2. Keep changes small and explain their purpose.
3. Add or update tests.
4. Run `python -m pytest -v`.
5. Review the diff for secrets, local data, generated files, and unrelated changes.
6. Open a pull request with a summary and test results.

## Disclaimer

This project is an evolving development prototype for learning, experimentation, and evaluation of agentic enterprise workflows. It has not been independently security-audited and should not be deployed with production data or permissions without further engineering, testing, and review.

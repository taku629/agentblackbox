# Security Policy

## Reporting a vulnerability

If you find a security issue in AgentBlackBox, **do not open a public
issue**. Email me directly at:

  **karisutefin73@gmail.com**

Use the subject line: `[security] AgentBlackBox: <short summary>`

Include:
- The version affected (`pip show agentblackbox`)
- A reproduction case (smallest possible)
- The impact you see (data exposure, crash, etc.)
- Whether you've shared this with anyone else

I'll acknowledge receipt within 72 hours and aim to ship a fix or a
mitigation within 14 days for non-trivial issues.

## Scope

In scope:
- The `agentblackbox` library itself (recorder, storage, integrations,
  dashboard, remote/cloud ingest API)
- Default file permissions on `~/.agentblackbox/recordings.db`
- API key handling in `RemoteStorage`

Out of scope:
- Third-party SDKs (Anthropic, OpenAI, LangChain) — report those upstream
- Self-hosted dashboard deployments where the operator has misconfigured
  network access (we don't run your infrastructure)
- Vulnerabilities in dependencies of optional extras — please file
  with the upstream project first

## Data handling note

AgentBlackBox records LLM prompts, tool arguments, and tool return
values into a local SQLite file after masking certain common credential patterns. **Treat this file as
sensitive** — it may contain API keys, customer data, PII, or other
secrets that flowed through your prompts.

The default location is `~/.agentblackbox/recordings.db`. Access depends on the host filesystem and process permissions; the SQLite storage does not enforce user-only mode itself. Keep the directory and its database/WAL files in a non-shared user location with restricted permissions.

Redaction is best-effort, is not retroactive, and does not remove all sensitive data. Do not expose the local dashboard or share real JSON/URL exports without reviewing the data and access controls. Use synthetic data for public examples.

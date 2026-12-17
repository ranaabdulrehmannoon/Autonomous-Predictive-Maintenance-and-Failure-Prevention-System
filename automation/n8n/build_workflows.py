# ruff: noqa: E501 - long lines are embedded JavaScript and n8n expressions
"""Generate the n8n workflow definitions in ``workflows/``.

The JSON files are what n8n imports, and they are committed. This script is
their source: it keeps the shared pieces (signature verification, backend
calls with retries, error routing, notification) identical across workflows.

    uv run python automation/n8n/build_workflows.py          # write the files
    uv run python automation/n8n/build_workflows.py --check  # fail if out of date

Conventions used by every workflow
----------------------------------
* Backend calls go to ``$env.PREDMAINT_API_URL`` with the ``X-Automation-Key``
  header; each is retried 3 times, 2 s apart, before its error output is taken.
* Webhook triggers verify ``X-PredMaint-Signature`` (HMAC-SHA256 over
  ``"<timestamp>.<raw body>"``) and reject timestamps older than 5 minutes.
* Writes carry idempotency keys, so a retried step never acts twice.
* Unexpected failures run the "PredMaint - Error handler" workflow.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import uuid
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE / "workflows"
NAMESPACE = uuid.UUID("6f1c2f3e-6c55-4a43-9a70-0e2d2b5c9a11")

ERROR_ID = "pmErrorHandler01"
NOTIFY_ID = "pmNotify00000001"
SMTP_CREDENTIAL = {"id": "pmSmtpCredential", "name": "PredMaint SMTP"}
API = "{{ $env.PREDMAINT_API_URL }}/api/v1/automation"
RETRY = {"retryOnFail": True, "maxTries": 3, "waitBetweenTries": 2000}

# --- shared JavaScript ----------------------------------------------------------------

VERIFY_JS = r"""// Accept only requests signed by the PredMaint API: HMAC-SHA256 over
// "<timestamp>.<raw body>" with the shared secret, sent at most 5 minutes ago.
const crypto = require('crypto');
const secret = $env.PREDMAINT_WEBHOOK_SECRET || '';
const headers = $input.first().json.headers || {};
const reject = (status, error) => [{ json: { valid: false, status, error } }];

if (secret.length < 32) return reject(500, 'PREDMAINT_WEBHOOK_SECRET is not configured');
const timestamp = String(headers['x-predmaint-timestamp'] || '');
const signature = String(headers['x-predmaint-signature'] || '');
if (!/^\d{9,12}$/.test(timestamp) || !signature.startsWith('v1=')) {
  return reject(401, 'missing or malformed signature headers');
}
if (Math.abs(Date.now() / 1000 - Number(timestamp)) > 300) {
  return reject(401, 'timestamp outside the 5 minute window (possible replay)');
}
let raw;
try {
  raw = await this.helpers.getBinaryDataBuffer(0, 'data');
} catch (error) {
  return reject(400, 'request body is missing');
}
const expected = Buffer.from(
  'v1=' + crypto.createHmac('sha256', secret).update(timestamp + '.').update(raw).digest('hex'),
);
const given = Buffer.from(signature);
if (expected.length !== given.length || !crypto.timingSafeEqual(expected, given)) {
  return reject(401, 'invalid signature');
}
let body = {};
if (raw.length) {
  try {
    body = JSON.parse(raw.toString('utf8'));
  } catch (error) {
    return reject(400, 'body is not valid JSON');
  }
}
return [{ json: { valid: true, body, delivery_id: headers['x-predmaint-delivery'] || null } }];
"""

VALIDATE_EVENT_JS = r"""// Check the event against the predmaint.machine_event.v1 schema before acting on it.
const body = $input.first().json.body || {};
const event = body.event || {};
const machine = body.machine || {};
const errors = [];
const positiveInt = (value) => Number.isInteger(value) && value > 0;
const TYPES = [
  'health_changed', 'risk_threshold_crossed', 'risk_cleared', 'anomaly_detected',
  'anomaly_cleared', 'critical_failure_predicted', 'sensor_limit_exceeded', 'sensor_limit_cleared',
];
if (body.schema !== 'predmaint.machine_event.v1') errors.push('schema must be predmaint.machine_event.v1');
if (!positiveInt(event.id)) errors.push('event.id must be a positive integer');
if (!TYPES.includes(event.type)) errors.push(`event.type '${event.type}' is not known`);
if (!['info', 'warning', 'critical'].includes(event.severity)) errors.push('event.severity is invalid');
if (typeof event.payload !== 'object' || event.payload === null || Array.isArray(event.payload)) {
  errors.push('event.payload must be an object');
}
if (event.health_assessment_id != null && !positiveInt(event.health_assessment_id)) {
  errors.push('event.health_assessment_id must be a positive integer or null');
}
if (!positiveInt(machine.id)) errors.push('machine.id must be a positive integer');
if (typeof machine.asset_tag !== 'string' || !machine.asset_tag) errors.push('machine.asset_tag is required');
if (errors.length) return [{ json: { valid: false, status: 422, error: errors.join('; ') } }];
return [{ json: { valid: true, event, machine, delivery_id: body.delivery_id, attempt: body.attempt } }];
"""

DECIDE_JS = r"""// Decide what the risk policy asks for, from the results the backend has stored
// (not from the risk claimed in the event), raised to the event's risk floor.
const WORKFLOW = '__WORKFLOW__';
const RANK = { healthy: 0, warning: 1, high: 2, critical: 3 };
const PRIORITY_RANK = { low: 0, medium: 1, high: 2, critical: 3 };
const policy = $('Load policy').first().json;
const context = $input.first().json;
const { event, machine } = $('Validate payload').first().json;
const assessment = context.assessment;
const stored = assessment ? assessment.risk_level : context.machine.current_risk_level;
const payload = event.payload || {};
const floorKey = payload.to ? `${event.type}:${payload.to}` : event.type;
const floor = policy.event_risk_floor[floorKey] || policy.event_risk_floor[event.type] || null;
const candidates = [stored, floor].filter((level) => level in RANK);
const key = `machine-event:${event.id}`;
const base = {
  workflow: WORKFLOW,
  execution_id: String($execution.id),
  event_id: event.id,
  machine_id: machine.id,
};

const evidence = [];
if (assessment && assessment.failure) {
  const f = assessment.failure;
  evidence.push(`failure probability ${(f.failure_probability * 100).toFixed(1)}% `
    + `(decision threshold ${(f.decision_threshold * 100).toFixed(1)}%)`);
}
if (assessment && assessment.anomaly && assessment.anomaly.is_anomaly) {
  const a = assessment.anomaly;
  evidence.push(`anomaly score ${a.anomaly_score.toFixed(2)} (threshold ${a.anomaly_threshold.toFixed(2)})`);
}
if (assessment && assessment.rul) {
  evidence.push(`predicted remaining useful life ${Math.round(assessment.rul.predicted_rul_cycles)} cycles `
    + '(an estimate, not a failure date)');
}
if (event.type.startsWith('sensor_limit') && payload.channel) {
  evidence.push(`${payload.channel} = ${payload.value} beyond its rule-based ${payload.to} limit`);
}
const evidenceText = evidence.join('; ') || event.message;

let action;
let reason;
let risk = null;
let rule = null;
if (!context.machine.is_active) {
  action = 'ignore';
  reason = 'machine is deactivated';
} else if (!candidates.length) {
  action = 'ignore';
  reason = 'machine has no assessment yet and the event implies no risk';
} else {
  risk = candidates.reduce((a, b) => (RANK[b] > RANK[a] ? b : a));
  rule = policy.risk[risk];
  action = rule.action;
  reason = `${risk} risk (stored: ${stored || 'none'}, event floor: ${floor || 'none'}) -> ${rule.action}`;
}

// An unresolved automatic ticket raised by another event covers this one. If
// this very event already has a ticket run, it is a redelivery: go through the
// backend again (idempotent) so anything left unfinished, such as a failed
// notification, is completed.
const automaticTicket = context.active_tickets.find((t) => t.source === 'automatic') || null;
const ownRun = (context.event_runs || []).find((r) => r.idempotency_key === `${key}:ticket`) || null;
const ticketCovered = Boolean(
  action === 'ticket' && automaticTicket && !ownRun
  && PRIORITY_RANK[automaticTicket.priority] >= PRIORITY_RANK[rule.priority],
);
const recommended = assessment ? assessment.recommended_action : event.message;

return [{ json: {
  action, reason, risk, stored_risk: stored, risk_floor: floor, rule, key,
  notify: Boolean(rule && rule.notify),
  event, machine: context.machine, assessment, evidence: evidenceText,
  existing_ticket: automaticTicket, ticket_covered: ticketCovered,
  decision_run: { ...base, idempotency_key: `${key}:decision` },
  ticket_request: action === 'ticket' ? {
    ...base,
    idempotency_key: `${key}:ticket`,
    risk_level: risk,
    priority: rule.priority,
    condition: `${risk} risk`,
    recommended_action: recommended.slice(0, 2000),
    evidence: evidenceText.slice(0, 2000),
    due_hours: rule.due_hours,
    assign: rule.assign,
    assessment_id: assessment ? assessment.id : null,
  } : null,
  inspection_request: action === 'inspection' ? {
    ...base,
    idempotency_key: `${key}:inspection`,
    risk_level: risk,
    reason: `${risk} risk on ${machine.asset_tag}: ${evidenceText}. ${recommended}`.slice(0, 2000),
    due_in_days: rule.inspection_due_days,
  } : null,
} }];
"""

PREPARE_NOTIFICATION_JS = r"""// Notify only when the action changed something and was not announced before
// (a redelivered event finds the earlier run already notified).
const decision = $('Decide action').first().json;
const result = $input.first().json;
const machine = decision.machine;
const changed = ['created', 'escalated'].includes(result.action) || result.assigned_now === true;
const shouldNotify = Boolean(decision.notify && changed && !result.notified);
const critical = decision.risk === 'critical' || decision.event.type === 'critical_failure_predicted';
const kind = decision.action === 'inspection'
  ? 'inspection_recommended'
  : (critical ? 'critical_failure_alert' : 'high_risk_alert');
const title = {
  critical_failure_alert: `CRITICAL failure risk: ${machine.asset_tag}`,
  high_risk_alert: `High risk: ${machine.asset_tag}`,
  inspection_recommended: `Inspection recommended: ${machine.asset_tag}`,
}[kind];
const lines = [
  `Machine: ${machine.name} (${machine.asset_tag}), criticality ${machine.criticality}`,
  `Risk level: ${decision.risk}`,
  `Evidence: ${decision.evidence}`,
];
if (decision.assessment) lines.push(`Recommended action: ${decision.assessment.recommended_action}`);
if (result.ticket) {
  const t = result.ticket;
  const verb = result.action === 'created' ? 'New maintenance ticket' : `Ticket ${result.action}`;
  const due = t.due_at ? new Date(t.due_at).toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : 'no due date';
  lines.push(`${verb} #${t.id}: priority ${t.priority}, due ${due}, `
    + `assigned to ${t.assigned_to ? t.assigned_to.full_name : 'nobody yet'}`);
}
if (result.schedule) {
  lines.push(`Inspection scheduled #${result.schedule.id} for `
    + `${result.schedule.next_due_at.slice(0, 10)}`);
}
lines.push(`Event #${decision.event.id}: ${decision.event.title}`);
lines.push('Model outputs are predictions, not measurements.');
const runKey = (decision.ticket_request || decision.inspection_request || decision.decision_run).idempotency_key;
return [{ json: {
  should_notify: shouldNotify,
  run_key: runKey,
  result,
  notification: { kind, severity: critical ? 'critical' : 'warning', title, lines },
} }];
"""

CLASSIFY_FAILURE_JS = r"""// A backend call failed after its retries. 4xx answers are permanent (retrying
// cannot help): acknowledge so the event is not redelivered. Anything else
// (5xx, timeouts, connection errors) asks the API to redeliver later.
const item = $input.first().json;
const error = item.error || {};
const text = [error.httpCode, error.message, error.description].filter(Boolean).join(' ');
const match = String(error.httpCode || '').match(/^\d{3}$/) || text.match(/\b([45]\d\d)\b/);
const status = match ? Number(match[1] || match[0]) : null;
const permanent = status !== null && status >= 400 && status < 500 && ![408, 425, 429].includes(status);
let eventId = null;
let machineId = null;
try {
  const validated = $('Validate payload').first().json;
  eventId = validated.event ? validated.event.id : null;
  machineId = validated.machine ? validated.machine.id : null;
} catch (e) {
  // The failure happened before the payload was validated.
}
return [{ json: {
  permanent,
  http_status: status,
  respond_status: permanent ? 200 : 503,
  message: (error.message || 'backend call failed').slice(0, 1500),
  run: {
    idempotency_key: `machine-event:${eventId}:failure`,
    workflow: '__WORKFLOW__',
    execution_id: String($execution.id),
    event_id: eventId,
    machine_id: machineId,
    status: 'failed',
    action: permanent ? 'rejected' : 'retry_requested',
    error: (error.message || 'backend call failed').slice(0, 1500),
    detail: { http_status: status, permanent },
  },
} }];
"""

NOTIFY_COMPOSE_JS = r"""// Build the Telegram (HTML) and e-mail versions of one notification.
const input = $input.first().json;
const n = input.notification || input;
const escape = (value) => String(value).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const lines = Array.isArray(n.lines) ? n.lines.map(String) : [];
const marker = n.severity === 'critical' ? '[CRITICAL] ' : (n.severity === 'warning' ? '[WARNING] ' : '');
let telegram = `<b>${escape(marker + n.title)}</b>\n` + lines.map(escape).join('\n');
if (telegram.length > 4000) telegram = telegram.slice(0, 3990) + '\n...';
const html = n.html || (`<h2>${escape(n.title)}</h2><ul>`
  + lines.map((line) => `<li>${escape(line)}</li>`).join('') + '</ul>'
  + '<p style="color:#666">Sent by PredMaint automation (n8n).</p>');
const env = $env;
return [{ json: {
  kind: n.kind || 'notification',
  severity: n.severity || 'info',
  title: n.title,
  telegram_text: telegram,
  email_subject: `[PredMaint] ${marker}${n.title}`.slice(0, 250),
  email_text: `${n.title}\n\n${lines.join('\n')}\n\n-- PredMaint automation`,
  email_html: html,
  telegram_enabled: env.NOTIFY_TELEGRAM_ENABLED === 'true' && !!env.TELEGRAM_BOT_TOKEN && !!env.TELEGRAM_CHAT_ID,
  email_enabled: env.NOTIFY_EMAIL_ENABLED === 'true' && !!env.NOTIFY_EMAIL_TO && !!env.SMTP_HOST,
} }];
"""

NOTIFY_RESULT_JS = r"""// Report what was delivered. With no channel enabled there is nothing to deliver,
// which counts as delivered (otherwise events would be redelivered forever).
const r = $input.first().json;
const enabled = [r.telegram_enabled && 'telegram', r.email_enabled && 'email'].filter(Boolean);
const sent = [r.telegram === 'sent' && 'telegram', r.email === 'sent' && 'email'].filter(Boolean);
return [{ json: {
  kind: r.kind,
  telegram: r.telegram,
  email: r.email,
  delivered: enabled.length === 0 || sent.length > 0,
  channels_enabled: enabled,
  channels_sent: sent,
  errors: [r.telegram_error, r.email_error].filter(Boolean),
} }];
"""

REMINDERS_JS = r"""// One message listing everything due soon or overdue.
const claim = $input.first().json;
const items = claim.claimed || [];
const fmt = (iso) => new Date(iso).toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
const lines = items.map((item) => {
  const what = item.kind === 'ticket'
    ? `Ticket #${item.id} (${item.priority})` : `Schedule #${item.id} (${item.schedule_type})`;
  const who = item.assigned_to ? item.assigned_to.full_name : 'unassigned';
  return `${item.overdue ? 'OVERDUE ' : ''}${what} ${item.machine.asset_tag}: ${item.title} - due ${fmt(item.due_at)}, ${who}`;
});
const overdue = items.filter((item) => item.overdue).length;
return [{ json: {
  has_items: items.length > 0,
  keys: items.map((item) => item.key),
  notification: {
    kind: 'maintenance_reminder',
    severity: overdue ? 'warning' : 'info',
    title: `Maintenance reminders: ${items.length} due within ${claim.window_hours} h`
      + (overdue ? `, ${overdue} overdue` : ''),
    lines,
  },
} }];
"""

SUMMARY_JS = r"""// Daily health summary, from the backend's report (all figures from the database).
const r = $input.first().json;
const m = r.machines;
const a = r.anomalies;
const t = r.tickets;
const day = r.generated_at.slice(0, 10);
const lines = [
  `Monitored machines: ${m.monitored} - healthy ${m.by_risk.healthy}, warning ${m.by_risk.warning}, `
    + `high ${m.by_risk.high}, critical ${m.by_risk.critical}, not assessed ${m.unassessed}`,
  `New anomalies (24 h): ${a.new_detections} on ${a.machines_with_new_detections} machine(s); `
    + `active now: ${a.currently_active}`,
  `Critical failure alerts (24 h): ${r.critical_failure_alerts}`,
  `Open tickets: ${t.open} (critical ${t.open_by_priority.critical}, high ${t.open_by_priority.high}), `
    + `overdue ${t.overdue}; opened ${t.opened_in_period}, resolved ${t.resolved_in_period} in 24 h`,
];
if (r.attention.length) {
  lines.push('Needs attention: ' + r.attention.map((x) => `${x.asset_tag} (${x.risk_level})`).join(', '));
}
lines.push(`Maintenance activities (24 h): ${r.recent_activities.length}`);
lines.push(r.data_note);
return [{ json: {
  report: r,
  notification: {
    kind: 'daily_health_summary',
    severity: m.by_risk.critical > 0 ? 'warning' : 'info',
    title: `Daily machine health summary ${day}`,
    lines,
  },
} }];
"""

WEEKLY_JS = r"""// Weekly maintenance report: a summary for chat, tables for e-mail.
const r = $input.first().json;
const esc = (v) => String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const m = r.machines;
const t = r.tickets;
const a = r.anomalies;
const from = r.period.start.slice(0, 10);
const to = r.period.end.slice(0, 10);
const table = (head, rows) => '<table border="1" cellpadding="4" cellspacing="0" style="border-collapse:collapse">'
  + '<tr>' + head.map((h) => `<th align="left">${esc(h)}</th>`).join('') + '</tr>'
  + rows.map((row) => '<tr>' + row.map((c) => `<td>${esc(c)}</td>`).join('') + '</tr>').join('')
  + '</table>';
const html = [
  `<h2>PredMaint maintenance report ${esc(from)} to ${esc(to)}</h2>`,
  '<h3>Machines</h3>',
  table(['Monitored', 'Healthy', 'Warning', 'High', 'Critical', 'Not assessed', 'Inactive'],
    [[m.monitored, m.by_risk.healthy, m.by_risk.warning, m.by_risk.high, m.by_risk.critical, m.unassessed, m.inactive]]),
  '<h3>Anomalies</h3>',
  table(['New detections', 'Machines affected', 'Anomaly events', 'Active now'],
    [[a.new_detections, a.machines_with_new_detections, a.anomaly_events, a.currently_active]]),
  '<h3>Maintenance tickets</h3>',
  table(['Open', 'Critical', 'High', 'Medium', 'Low', 'Overdue', 'Opened', 'Resolved'],
    [[t.open, t.open_by_priority.critical, t.open_by_priority.high, t.open_by_priority.medium,
      t.open_by_priority.low, t.overdue, t.opened_in_period, t.resolved_in_period]]),
  '<h3>Machines needing attention</h3>',
  r.attention.length ? table(['Machine', 'Risk', 'Criticality'], r.attention.map((x) => [x.asset_tag, x.risk_level, x.criticality])) : '<p>None.</p>',
  '<h3>Recent maintenance activities</h3>',
  r.recent_activities.length ? table(['When (UTC)', 'Ticket', 'Machine', 'Type', 'By', 'Description'],
    r.recent_activities.map((x) => [x.performed_at.slice(0, 16).replace('T', ' '), `#${x.ticket_id}`, x.machine, x.activity_type, x.performed_by, x.description]))
    : '<p>None in this period.</p>',
  `<p style="color:#666">${esc(r.data_note)}</p>`,
].join('\n');
const lines = [
  `Period: ${from} to ${to}`,
  `Machines: ${m.monitored} monitored - healthy ${m.by_risk.healthy}, warning ${m.by_risk.warning}, high ${m.by_risk.high}, critical ${m.by_risk.critical}`,
  `New anomalies: ${a.new_detections}`,
  `Tickets: ${t.open} open (${t.overdue} overdue), ${t.opened_in_period} opened, ${t.resolved_in_period} resolved`,
  `Maintenance activities: ${r.recent_activities.length}`,
  'Full tables in the e-mail version of this report.',
];
return [{ json: {
  report: r,
  notification: { kind: 'maintenance_report', severity: 'info', title: `Weekly maintenance report ${from} to ${to}`, lines, html },
} }];
"""

PLAN_SUMMARY_JS = r"""// Announce new or moved maintenance jobs; stay quiet when nothing changed.
const plan = $input.first().json;
const changed = (plan.decisions || []).filter((d) => ['created', 'rescheduled'].includes(d.outcome));
const lines = changed.map((d) => {
  const due = d.target_due_at.slice(0, 16).replace('T', ' ');
  const who = d.schedule && d.schedule.assigned_to ? d.schedule.assigned_to.full_name : 'unassigned';
  return `${d.outcome === 'created' ? 'Scheduled' : 'Moved earlier'}: ${d.machine.asset_tag} `
    + `(${d.risk_level} risk, ${d.machine.criticality} criticality) by ${due} UTC, ${who}`;
});
lines.push(plan.note);
return [{ json: {
  plan,
  has_changes: changed.length > 0 && !plan.duplicate,
  notification: {
    kind: 'maintenance_scheduled',
    severity: changed.some((d) => d.risk_level === 'critical') ? 'warning' : 'info',
    title: `Risk-based scheduling: ${changed.length} maintenance job(s) planned`,
    lines,
  },
} }];
"""

ERROR_JS = r"""// Describe a failed workflow execution for the run log and the operators.
const data = $input.first().json;
const execution = data.execution || {};
const workflow = data.workflow || {};
const error = execution.error || {};
const node = (error.node && error.node.name) || execution.lastNodeExecuted || 'unknown node';
const message = (error.message || 'unknown error').slice(0, 1500);
return [{ json: {
  run: {
    idempotency_key: `workflow-error:${workflow.id || 'unknown'}:${execution.id || Date.now()}`,
    workflow: workflow.name || 'unknown',
    execution_id: execution.id ? String(execution.id) : null,
    status: 'failed',
    action: 'workflow_error',
    error: message,
    detail: { node, mode: execution.mode || null },
  },
  notification: {
    kind: 'workflow_error',
    severity: 'warning',
    title: `Automation failure: ${workflow.name || 'unknown workflow'}`,
    lines: [`Node: ${node}`, `Error: ${message}`, `Execution: ${execution.id || 'n/a'}`],
  },
} }];
"""


# --- node builders ----------------------------------------------------------------------


class Flow:
    """Accumulates the nodes and connections of one workflow."""

    def __init__(self, workflow_id: str, name: str) -> None:
        self.id = workflow_id
        self.name = name
        self.nodes: list[dict[str, Any]] = []
        self.connections: dict[str, dict[str, list[list[dict[str, Any]]]]] = {}

    def add(
        self,
        name: str,
        node_type: str,
        version: float,
        parameters: dict[str, Any],
        position: tuple[int, int],
        **extra: Any,
    ) -> str:
        self.nodes.append(
            {
                "id": str(uuid.uuid5(NAMESPACE, f"{self.id}/{name}")),
                "name": name,
                "type": node_type,
                "typeVersion": version,
                "position": list(position),
                "parameters": parameters,
                **extra,
            }
        )
        return name

    def link(self, source: str, target: str, output: int = 0) -> None:
        outputs = self.connections.setdefault(source, {"main": []})["main"]
        while len(outputs) <= output:
            outputs.append([])
        outputs[output].append({"node": target, "type": "main", "index": 0})

    def chain(self, *names: str) -> None:
        for source, target in itertools.pairwise(names):
            self.link(source, target)

    # --- typed helpers ---

    def code(self, name: str, js: str, position: tuple[int, int], **extra: Any) -> str:
        return self.add(
            name,
            "n8n-nodes-base.code",
            2,
            {"mode": "runOnceForAllItems", "jsCode": js.replace("__WORKFLOW__", self.name)},
            position,
            **extra,
        )

    def webhook(self, name: str, path: str, position: tuple[int, int]) -> str:
        return self.add(
            name,
            "n8n-nodes-base.webhook",
            2,
            {
                "httpMethod": "POST",
                "path": path,
                "responseMode": "responseNode",
                "options": {"rawBody": True},
            },
            position,
            webhookId=str(uuid.uuid5(NAMESPACE, f"{self.id}/webhook/{path}")),
        )

    def api(
        self,
        name: str,
        method: str,
        path: str,
        position: tuple[int, int],
        *,
        body: str | None = None,
        on_error: str = "continueErrorOutput",
    ) -> str:
        """A backend call with the automation key, retries and an error output."""
        parameters: dict[str, Any] = {
            "method": method,
            "url": f"={API}{path}",
            "sendHeaders": True,
            "headerParameters": {
                "parameters": [
                    {
                        "name": "X-Automation-Key",
                        "value": "={{ $env.PREDMAINT_AUTOMATION_API_KEY }}",
                    }
                ]
            },
            "options": {"timeout": 15000},
        }
        if body is not None:
            parameters.update({"sendBody": True, "specifyBody": "json", "jsonBody": body})
        return self.add(
            name, "n8n-nodes-base.httpRequest", 4.2, parameters, position, onError=on_error, **RETRY
        )

    def condition(self, name: str, expression: str, position: tuple[int, int]) -> str:
        """IF node: output 0 when ``expression`` is true, output 1 otherwise."""
        return self.add(
            name,
            "n8n-nodes-base.if",
            2.2,
            {
                "conditions": {
                    "options": {
                        "caseSensitive": True,
                        "leftValue": "",
                        "typeValidation": "loose",
                        "version": 2,
                    },
                    "conditions": [
                        {
                            "id": str(uuid.uuid5(NAMESPACE, f"{self.id}/{name}/condition")),
                            "leftValue": expression,
                            "rightValue": "",
                            "operator": {
                                "type": "boolean",
                                "operation": "true",
                                "singleValue": True,
                            },
                        }
                    ],
                    "combinator": "and",
                },
                "looseTypeValidation": True,
                "options": {},
            },
            position,
        )

    def respond(self, name: str, body: str, position: tuple[int, int], status: str = "200") -> str:
        return self.add(
            name,
            "n8n-nodes-base.respondToWebhook",
            1.1,
            {
                "respondWith": "json",
                "responseBody": body,
                "options": {"responseCode": f"={{{{ {status} }}}}"},
            },
            position,
        )

    def notify(self, name: str, position: tuple[int, int]) -> str:
        return self.add(
            name,
            "n8n-nodes-base.executeWorkflow",
            1.2,
            {
                "source": "database",
                "workflowId": {"__rl": True, "value": NOTIFY_ID, "mode": "id"},
                "options": {"waitForSubWorkflow": True},
            },
            position,
        )

    def schedule(self, name: str, rule: dict[str, Any], position: tuple[int, int]) -> str:
        return self.add(
            name, "n8n-nodes-base.scheduleTrigger", 1.2, {"rule": {"interval": [rule]}}, position
        )

    def export(self, *, active: bool, error_workflow: bool = True) -> dict[str, Any]:
        settings: dict[str, Any] = {
            "executionOrder": "v1",
            "saveDataErrorExecution": "all",
            "saveDataSuccessExecution": "all",
            "saveExecutionProgress": True,
            "saveManualExecutions": True,
            "callerPolicy": "workflowsFromSameOwner",
        }
        if error_workflow:
            settings["errorWorkflow"] = ERROR_ID
        return {
            "id": self.id,
            "name": self.name,
            "active": active,
            "nodes": self.nodes,
            "connections": self.connections,
            "settings": settings,
            "pinData": {},
            "meta": {"templateCredsSetupCompleted": True},
            "tags": [],
        }


# --- workflows ----------------------------------------------------------------------------


def notify_workflow() -> dict[str, Any]:
    """Sub-workflow: deliver one notification by Telegram and/or e-mail."""
    f = Flow(NOTIFY_ID, "PredMaint - Send notification")
    f.add(
        "Start",
        "n8n-nodes-base.executeWorkflowTrigger",
        1.1,
        {"inputSource": "passthrough"},
        (0, 300),
    )
    f.code("Compose message", NOTIFY_COMPOSE_JS, (220, 300))
    f.condition("Telegram enabled?", "={{ $json.telegram_enabled }}", (440, 300))
    f.add(
        "Send Telegram message",
        "n8n-nodes-base.httpRequest",
        4.2,
        {
            "method": "POST",
            "url": "={{ $env.TELEGRAM_API_BASE_URL }}/bot{{ $env.TELEGRAM_BOT_TOKEN }}/sendMessage",
            "sendBody": True,
            "specifyBody": "json",
            "jsonBody": "={{ JSON.stringify({ chat_id: $env.TELEGRAM_CHAT_ID, text: $json.telegram_text, "
            "parse_mode: 'HTML', disable_web_page_preview: true }) }}",
            "options": {"timeout": 15000},
        },
        (660, 160),
        onError="continueErrorOutput",
        retryOnFail=True,
        maxTries=3,
        waitBetweenTries=3000,
    )
    f.code(
        "Telegram sent",
        "return [{ json: { ...$('Compose message').first().json, telegram: 'sent' } }];",
        (880, 80),
    )
    f.code(
        "Telegram failed",
        "const e = $input.first().json.error || {};\n"
        "return [{ json: { ...$('Compose message').first().json, telegram: 'failed', "
        "telegram_error: 'telegram: ' + (e.message || 'delivery failed') } }];",
        (880, 240),
    )
    f.code(
        "Telegram skipped",
        "return [{ json: { ...$('Compose message').first().json, telegram: 'skipped' } }];",
        (880, 420),
    )
    f.condition("Email enabled?", "={{ $json.email_enabled }}", (1100, 300))
    f.add(
        "Send email",
        "n8n-nodes-base.emailSend",
        2.1,
        {
            "fromEmail": "={{ $env.NOTIFY_EMAIL_FROM }}",
            "toEmail": "={{ $env.NOTIFY_EMAIL_TO }}",
            "subject": "={{ $json.email_subject }}",
            "emailFormat": "both",
            "text": "={{ $json.email_text }}",
            "html": "={{ $json.email_html }}",
            "options": {"appendAttribution": False},
        },
        (1320, 160),
        credentials={"smtp": SMTP_CREDENTIAL},
        onError="continueErrorOutput",
        retryOnFail=True,
        maxTries=3,
        waitBetweenTries=3000,
    )
    f.code(
        "Email sent",
        "return [{ json: { ...$('Email enabled?').first().json, email: 'sent' } }];",
        (1540, 80),
    )
    f.code(
        "Email failed",
        "const e = $input.first().json.error || {};\n"
        "return [{ json: { ...$('Email enabled?').first().json, email: 'failed', "
        "email_error: 'email: ' + (e.message || 'delivery failed') } }];",
        (1540, 240),
    )
    f.code(
        "Email skipped",
        "return [{ json: { ...$('Email enabled?').first().json, email: 'skipped' } }];",
        (1540, 420),
    )
    f.code("Delivery result", NOTIFY_RESULT_JS, (1760, 300))
    f.chain("Start", "Compose message", "Telegram enabled?")
    f.link("Telegram enabled?", "Send Telegram message", 0)
    f.link("Telegram enabled?", "Telegram skipped", 1)
    f.link("Send Telegram message", "Telegram sent", 0)
    f.link("Send Telegram message", "Telegram failed", 1)
    for source in ("Telegram sent", "Telegram failed", "Telegram skipped"):
        f.link(source, "Email enabled?")
    f.link("Email enabled?", "Send email", 0)
    f.link("Email enabled?", "Email skipped", 1)
    f.link("Send email", "Email sent", 0)
    f.link("Send email", "Email failed", 1)
    for source in ("Email sent", "Email failed", "Email skipped"):
        f.link(source, "Delivery result")
    # Published: n8n runs only published sub-workflows.
    return f.export(active=True, error_workflow=False)


def machine_event_workflow() -> dict[str, Any]:
    """Risk-based automation for one machine event delivered by the API."""
    f = Flow("pmMachineEvent01", "PredMaint - Machine risk event")
    f.webhook("Receive machine event", "predmaint/machine-event", (0, 300))
    f.code("Verify signature", VERIFY_JS, (220, 300))
    f.condition("Signature valid?", "={{ $json.valid }}", (440, 300))
    f.code("Validate payload", VALIDATE_EVENT_JS, (660, 220))
    f.condition("Payload valid?", "={{ $json.valid }}", (880, 220))
    f.respond(
        "Reject request",
        "={{ JSON.stringify({ status: 'rejected', error: $json.error }) }}",
        (880, 460),
        status="$json.status",
    )
    f.api("Load policy", "GET", "/policy", (1100, 140))
    f.api(
        "Load machine context",
        "GET",
        "/machines/{{ $('Validate payload').first().json.machine.id }}/context"
        "?event_id={{ $('Validate payload').first().json.event.id }}"
        "{{ $('Validate payload').first().json.event.health_assessment_id ? "
        "'&assessment_id=' + $('Validate payload').first().json.event.health_assessment_id : '' }}",
        (1320, 140),
    )
    f.code("Decide action", DECIDE_JS, (1540, 140))
    f.add(
        "Route by action",
        "n8n-nodes-base.switch",
        3.2,
        {
            "rules": {
                "values": [
                    _switch_rule(f.id, "ticket"),
                    _switch_rule(f.id, "inspection"),
                    _switch_rule(f.id, "monitor"),
                ]
            },
            "options": {"fallbackOutput": "extra", "renameFallbackOutput": "ignore"},
        },
        (1760, 140),
    )
    f.condition("Unresolved ticket already covers it?", "={{ $json.ticket_covered }}", (1980, -40))
    f.api(
        "Record existing ticket",
        "POST",
        "/runs",
        (2200, -160),
        body="={{ JSON.stringify({ ...$json.decision_run, status: 'skipped', action: 'already_open', "
        "detail: { ticket_id: $json.existing_ticket.id, reason: 'an unresolved automatic ticket with "
        "this priority or higher exists', risk: $json.risk } }) }}",
    )
    f.api(
        "Open or escalate ticket",
        "POST",
        "/tickets",
        (2200, 20),
        body="={{ JSON.stringify($json.ticket_request) }}",
    )
    f.api(
        "Recommend inspection",
        "POST",
        "/inspections",
        (2200, 180),
        body="={{ JSON.stringify($json.inspection_request) }}",
    )
    f.api(
        "Record decision",
        "POST",
        "/runs",
        (2200, 340),
        body="={{ JSON.stringify({ ...$json.decision_run, status: 'skipped', "
        "action: $json.action === 'monitor' ? 'monitor' : 'ignored', "
        "detail: { risk: $json.risk, reason: $json.reason } }) }}",
    )
    f.code("Prepare notification", PREPARE_NOTIFICATION_JS, (2420, 100))
    f.condition("Notify?", "={{ $json.should_notify }}", (2640, 100))
    f.notify("Send notification", (2860, 0))
    f.api(
        "Record notification",
        "POST",
        "/runs",
        (3080, 0),
        body="={{ JSON.stringify({ idempotency_key: $('Prepare notification').first().json.run_key, "
        "workflow: '" + f.name + "', execution_id: String($execution.id), "
        "status: 'succeeded', notified: $json.delivered, "
        "detail: { notification: { telegram: $json.telegram, email: $json.email, "
        "errors: $json.errors } } }) }}",
    )
    f.condition("Delivered?", "={{ $('Send notification').first().json.delivered }}", (3300, 0))
    f.respond(
        "Ask for redelivery",
        "={{ JSON.stringify({ status: 'retry', reason: 'notification could not be delivered' }) }}",
        (3520, 120),
        status="503",
    )
    f.respond(
        "Acknowledge",
        "={{ JSON.stringify({ status: 'processed', event_id: $('Decide action').first().json.event.id, "
        "action: $('Decide action').first().json.action, risk: $('Decide action').first().json.risk, "
        "reason: $('Decide action').first().json.reason }) }}",
        (3520, 300),
    )
    f.code("Classify failure", CLASSIFY_FAILURE_JS, (2420, 620))
    f.api(
        "Record failure",
        "POST",
        "/runs",
        (2640, 620),
        body="={{ JSON.stringify($json.run) }}",
        on_error="continueRegularOutput",
    )
    f.respond(
        "Report failure",
        "={{ JSON.stringify({ status: $('Classify failure').first().json.permanent ? 'rejected' : 'retry', "
        "error: $('Classify failure').first().json.message }) }}",
        (2860, 620),
        status="$('Classify failure').first().json.respond_status",
    )

    f.chain("Receive machine event", "Verify signature", "Signature valid?")
    f.link("Signature valid?", "Validate payload", 0)
    f.link("Signature valid?", "Reject request", 1)
    f.link("Validate payload", "Payload valid?")
    f.link("Payload valid?", "Load policy", 0)
    f.link("Payload valid?", "Reject request", 1)
    f.link("Load policy", "Load machine context", 0)
    f.link("Load machine context", "Decide action", 0)
    f.link("Decide action", "Route by action")
    f.link("Route by action", "Unresolved ticket already covers it?", 0)
    f.link("Route by action", "Recommend inspection", 1)
    f.link("Route by action", "Record decision", 2)
    f.link("Route by action", "Record decision", 3)
    f.link("Unresolved ticket already covers it?", "Record existing ticket", 0)
    f.link("Unresolved ticket already covers it?", "Open or escalate ticket", 1)
    f.link("Open or escalate ticket", "Prepare notification", 0)
    f.link("Recommend inspection", "Prepare notification", 0)
    f.link("Record existing ticket", "Acknowledge", 0)
    f.link("Record decision", "Acknowledge", 0)
    f.link("Prepare notification", "Notify?")
    f.link("Notify?", "Send notification", 0)
    f.link("Notify?", "Acknowledge", 1)
    f.link("Send notification", "Record notification")
    f.link("Record notification", "Delivered?", 0)
    f.link("Record notification", "Delivered?", 1)
    f.link("Delivered?", "Acknowledge", 0)
    f.link("Delivered?", "Ask for redelivery", 1)
    for failing in (
        "Load policy",
        "Load machine context",
        "Open or escalate ticket",
        "Recommend inspection",
        "Record existing ticket",
        "Record decision",
    ):
        f.link(failing, "Classify failure", 1)
    f.chain("Classify failure", "Record failure", "Report failure")
    return f.export(active=True)


def _switch_rule(workflow_id: str, value: str) -> dict[str, Any]:
    return {
        "conditions": {
            "options": {
                "caseSensitive": True,
                "leftValue": "",
                "typeValidation": "strict",
                "version": 2,
            },
            "conditions": [
                {
                    "id": str(uuid.uuid5(NAMESPACE, f"{workflow_id}/switch/{value}")),
                    "leftValue": "={{ $json.action }}",
                    "rightValue": value,
                    "operator": {"type": "string", "operation": "equals"},
                }
            ],
            "combinator": "and",
        },
        "renameOutput": True,
        "outputKey": value,
    }


def scheduled_workflow(
    workflow_id: str,
    name: str,
    path: str,
    schedule_rule: dict[str, Any],
    steps: list[tuple[str, str, dict[str, Any]]],
    *,
    notify_when: str | None,
    run_body: str,
) -> dict[str, Any]:
    """A workflow run on a schedule, or on demand through a signed webhook.

    ``steps`` are (kind, name, options) applied in order between the trigger
    and the notification. ``notify_when`` is an expression deciding whether to
    notify (None: always).
    """
    f = Flow(workflow_id, name)
    f.schedule("On schedule", schedule_rule, (0, 120))
    f.webhook("Run now (signed)", path, (0, 360))
    f.code("Verify signature", VERIFY_JS, (220, 360))
    f.condition("Signature valid?", "={{ $json.valid }}", (440, 360))
    f.respond(
        "Reject request",
        "={{ JSON.stringify({ status: 'rejected', error: $json.error }) }}",
        (660, 520),
        status="$json.status",
    )
    f.link("Run now (signed)", "Verify signature")
    f.link("Verify signature", "Signature valid?")
    f.link("Signature valid?", "Reject request", 1)

    x = 660
    previous: list[tuple[str, int]] = [("On schedule", 0), ("Signature valid?", 0)]
    failing: list[str] = []
    for kind, step_name, options in steps:
        if kind == "api":
            f.api(step_name, options["method"], options["path"], (x, 240), body=options.get("body"))
            failing.append(step_name)
        else:
            f.code(step_name, options["js"], (x, 240))
        for source, output in previous:
            f.link(source, step_name, output)
        previous = [(step_name, 0)]
        x += 220

    final_sources: list[tuple[str, int]] = []
    if notify_when is not None:
        f.condition("Anything to send?", notify_when, (x, 240))
        for source, output in previous:
            f.link(source, "Anything to send?", output)
        previous = [("Anything to send?", 0)]
        final_sources.append(("Anything to send?", 1))
        x += 220
    f.notify("Send notification", (x, 160))
    for source, output in previous:
        f.link(source, "Send notification", output)
    x += 220
    f.api("Record run", "POST", "/runs", (x, 160), body=run_body, on_error="continueRegularOutput")
    f.link("Send notification", "Record run")
    final_sources.append(("Record run", 0))
    x += 220
    f.condition("Started by webhook?", "={{ $('Signature valid?').isExecuted }}", (x, 240))
    for source, output in final_sources:
        f.link(source, "Started by webhook?", output)
    f.respond(
        "Reply",
        "={{ JSON.stringify({ status: 'done', workflow: '"
        + name
        + "', execution_id: $execution.id }) }}",
        (x + 220, 240),
    )
    f.link("Started by webhook?", "Reply", 0)
    f.code(
        "Describe failure",
        "const e = $input.first().json.error || {};\n"
        "return [{ json: { message: (e.message || 'backend call failed').slice(0, 1500) } }];",
        (660, 640),
    )
    for step_name in failing:
        f.link(step_name, "Describe failure", 1)
    f.api(
        "Record failure",
        "POST",
        "/runs",
        (880, 640),
        body="={{ JSON.stringify({ idempotency_key: '"
        + workflow_id
        + ":failure:' + $execution.id, "
        "workflow: '" + name + "', execution_id: String($execution.id), status: 'failed', "
        "action: 'failed', error: $json.message }) }}",
        on_error="continueRegularOutput",
    )
    f.link("Describe failure", "Record failure")
    f.condition(
        "Failed run started by webhook?", "={{ $('Signature valid?').isExecuted }}", (1100, 640)
    )
    f.link("Record failure", "Failed run started by webhook?")
    f.respond(
        "Report failure",
        "={{ JSON.stringify({ status: 'failed', error: $('Describe failure').first().json.message }) }}",
        (1320, 640),
        status="503",
    )
    f.link("Failed run started by webhook?", "Report failure", 0)
    return f.export(active=True)


def run_body(kind: str, *, notified: str = "$json.delivered") -> str:
    return (
        "={{ JSON.stringify({ idempotency_key: '" + kind + ":' + $execution.id, "
        "workflow: $workflow.name, execution_id: String($execution.id), "
        "status: $json.delivered ? 'succeeded' : 'failed', action: '" + kind + "', "
        "notified: " + notified + ", "
        "detail: { telegram: $json.telegram, email: $json.email, errors: $json.errors } }) }}"
    )


def reminders_workflow() -> dict[str, Any]:
    f = scheduled_workflow(
        "pmReminders00001",
        "PredMaint - Maintenance reminders",
        "predmaint/run/reminders",
        {"field": "hours", "hoursInterval": 1, "triggerAtMinute": 5},
        [
            (
                "api",
                "Claim due reminders",
                {
                    "method": "POST",
                    "path": "/reminders/claim",
                    "body": "={{ JSON.stringify({ workflow: $workflow.name, "
                    "execution_id: String($execution.id) }) }}",
                },
            ),
            ("code", "Compose reminders", {"js": REMINDERS_JS}),
        ],
        notify_when="={{ $json.has_items }}",
        run_body="={{ JSON.stringify({ keys: $('Compose reminders').first().json.keys, "
        "delivered: $json.delivered, error: ($json.errors || []).join('; ') || null }) }}",
    )
    # Reminders confirm the claimed items instead of recording a generic run.
    for node in f["nodes"]:
        if node["name"] == "Record run":
            node["name"] = "Confirm reminders"
            node["parameters"]["url"] = f"={API}/reminders/confirm"
    _rename(f, "Record run", "Confirm reminders")
    return f


def daily_summary_workflow() -> dict[str, Any]:
    return scheduled_workflow(
        "pmDailySummary01",
        "PredMaint - Daily health summary",
        "predmaint/run/daily-summary",
        {"field": "days", "daysInterval": 1, "triggerAtHour": 7, "triggerAtMinute": 0},
        [
            (
                "api",
                "Load 24 h report",
                {"method": "GET", "path": "/reports/maintenance?hours=24"},
            ),
            ("code", "Compose summary", {"js": SUMMARY_JS}),
        ],
        notify_when=None,
        run_body=run_body("daily-summary"),
    )


def weekly_report_workflow() -> dict[str, Any]:
    return scheduled_workflow(
        "pmWeeklyReport01",
        "PredMaint - Weekly maintenance report",
        "predmaint/run/weekly-report",
        {"field": "weeks", "weeksInterval": 1, "triggerAtDay": [1], "triggerAtHour": 8},
        [
            (
                "api",
                "Load 7 day report",
                {"method": "GET", "path": "/reports/maintenance?hours=168"},
            ),
            ("code", "Compose report", {"js": WEEKLY_JS}),
        ],
        notify_when=None,
        run_body=run_body("weekly-report"),
    )


def scheduling_workflow() -> dict[str, Any]:
    return scheduled_workflow(
        "pmScheduler00001",
        "PredMaint - Risk-based maintenance scheduling",
        "predmaint/run/maintenance-plan",
        {"field": "hours", "hoursInterval": 6, "triggerAtMinute": 15},
        [
            (
                "api",
                "Plan maintenance",
                {
                    "method": "POST",
                    "path": "/maintenance-plan",
                    "body": "={{ JSON.stringify({ dry_run: false, workflow: $workflow.name, "
                    "execution_id: String($execution.id), "
                    "idempotency_key: 'maintenance-plan:' + $execution.id }) }}",
                },
            ),
            ("code", "Summarize plan", {"js": PLAN_SUMMARY_JS}),
        ],
        notify_when="={{ $json.has_changes }}",
        run_body=run_body("maintenance-plan-notice"),
    )


def error_workflow() -> dict[str, Any]:
    f = Flow(ERROR_ID, "PredMaint - Error handler")
    f.add("On workflow error", "n8n-nodes-base.errorTrigger", 1, {}, (0, 300))
    f.code("Describe failure", ERROR_JS, (220, 300))
    f.api(
        "Record failure",
        "POST",
        "/runs",
        (440, 300),
        body="={{ JSON.stringify($json.run) }}",
        on_error="continueRegularOutput",
    )
    f.code(
        "Alert content",
        "return [{ json: $('Describe failure').first().json.notification }];",
        (660, 300),
    )
    f.notify("Alert operators", (880, 300))
    f.chain(
        "On workflow error",
        "Describe failure",
        "Record failure",
        "Alert content",
        "Alert operators",
    )
    return f.export(active=True, error_workflow=False)


def _rename(workflow: dict[str, Any], old: str, new: str) -> None:
    connections = workflow["connections"]
    if old in connections:
        connections[new] = connections.pop(old)
    for outputs in connections.values():
        for targets in outputs["main"]:
            for target in targets:
                if target["node"] == old:
                    target["node"] = new


WORKFLOWS = {
    # Imported and published in this order: sub-workflows before their callers.
    "00-send-notification.json": notify_workflow,
    "01-error-handler.json": error_workflow,
    "10-machine-risk-event.json": machine_event_workflow,
    "20-maintenance-reminders.json": reminders_workflow,
    "30-daily-health-summary.json": daily_summary_workflow,
    "40-weekly-maintenance-report.json": weekly_report_workflow,
    "50-risk-based-scheduling.json": scheduling_workflow,
}


def render() -> dict[str, str]:
    return {
        filename: json.dumps(build(), indent=2, ensure_ascii=False) + "\n"
        for filename, build in WORKFLOWS.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the files are out of date")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        stale = [
            name
            for name, text in rendered.items()
            if not (OUT / name).exists() or (OUT / name).read_text(encoding="utf-8") != text
        ]
        extra = sorted(p.name for p in OUT.glob("*.json") if p.name not in rendered)
        if stale or extra:
            print(
                f"Out of date: {stale}; unexpected: {extra}. Run build_workflows.py.",
                file=sys.stderr,
            )
            return 1
        print(f"{len(rendered)} workflow files are up to date.")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in rendered.items():
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(rendered)} workflows to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

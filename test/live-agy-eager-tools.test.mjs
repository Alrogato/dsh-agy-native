import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { spawn, execFile } from 'node:child_process';

import {
  AGY_DECLARATION_BUDGET_BYTES,
  AGY_NATIVE_DECLARATION_RESERVE_BYTES,
  LoopbackMcpBridge,
  compactMcpToolSchemas,
  createSanitizedAgyEnv,
  estimateAgyDeclarationBytes,
  resolveAgyBinary,
} from '../dist/core.js';

/**
 * Live smoke test for the eager-tool declaration budget.
 *
 * `agy` silently drops the largest MCP declarations once its per-session tool budget is exceeded,
 * which removed `pwsh` (and `workflow`, `mem_save`, `dbx_execute_batch`) from `# dsh / Eager:` while
 * the model kept getting `error (invalid_args) tool pwsh is not enabled for server dsh`.
 *
 * The regression is only observable through the real binary, so this test drives
 * `agy acp --stdio`, asks the model to call `mcp_dsh_pwsh`, and executes the harmless
 * `Write-Output "bridge-ok"` command the model requests.
 */
const LIVE = process.env.DSH_AGY_LIVE_TEST === '1';
const SCHEMA_DIR =
  process.env.DSH_AGY_SCHEMA_DIR ??
  path.join(os.homedir(), '.gemini', 'antigravity-cli', 'mcp', 'dsh');

function loadRealSchemas() {
  if (!fs.existsSync(SCHEMA_DIR)) return undefined;
  const schemas = [];
  for (const file of fs.readdirSync(SCHEMA_DIR).filter((name) => name.endsWith('.json'))) {
    const parsed = JSON.parse(fs.readFileSync(path.join(SCHEMA_DIR, file), 'utf8'));
    if (typeof parsed?.name === 'string') {
      schemas.push({
        name: parsed.name,
        description: parsed.description ?? '',
        parameters: parsed.parameters ?? { type: 'object', properties: {} },
      });
    }
  }
  return schemas.length > 0 ? schemas : undefined;
}

function createAcpClient(proc) {
  let seq = 0;
  const pending = new Map();
  const textChunks = [];
  const toolCalls = [];
  let buffered = '';

  proc.stdout.setEncoding('utf8');
  proc.stdout.on('data', (chunk) => {
    buffered += chunk;
    let newline;
    while ((newline = buffered.indexOf('\n')) >= 0) {
      const line = buffered.slice(0, newline).trim();
      buffered = buffered.slice(newline + 1);
      if (!line) continue;
      let message;
      try {
        message = JSON.parse(line);
      } catch {
        continue;
      }
      if (message.id !== undefined && message.id !== null && !message.method) {
        pending.get(message.id)?.(message);
        pending.delete(message.id);
        continue;
      }
      if (message.method && message.id !== undefined && message.id !== null) {
        const result =
          message.method === 'session/request_permission'
            ? { outcome: { outcome: 'selected', optionId: 'allow_always' } }
            : {};
        proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id: message.id, result })}\n`);
        continue;
      }
      if (message.method === 'session/update') {
        const update = message.params?.update ?? {};
        const kind = update.sessionUpdate ?? update.session_update;
        if (kind === 'agent_message_chunk' && typeof update.content?.text === 'string') {
          textChunks.push(update.content.text);
        }
        if (kind === 'tool_call' || kind === 'tool_call_update') {
          toolCalls.push(update);
        }
      }
    }
  });

  return {
    textChunks,
    toolCalls,
    request(method, params, timeoutMs = 120_000) {
      const id = ++seq;
      return new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          pending.delete(id);
          reject(new Error(`timeout waiting for ${method}`));
        }, timeoutMs);
        pending.set(id, (message) => {
          clearTimeout(timer);
          if (message.error) reject(new Error(`${method} failed: ${JSON.stringify(message.error)}`));
          else resolve(message.result);
        });
        proc.stdin.write(`${JSON.stringify({ jsonrpc: '2.0', id, method, params })}\n`);
      });
    },
  };
}

/** Execute the model-requested command the way DSH's `pwsh` tool would. */
function runPwsh(command) {
  const candidates = [process.env.DSH_PWSH_PATH, 'pwsh', 'powershell.exe'].filter(Boolean);
  const attempt = (index) =>
    new Promise((resolve) => {
      const shell = candidates[index];
      execFile(
        shell,
        ['-NoProfile', '-NonInteractive', '-Command', command],
        { timeout: 30_000 },
        (error, stdout, stderr) => {
          if (error?.code === 'ENOENT' && index + 1 < candidates.length) {
            resolve(attempt(index + 1));
            return;
          }
          resolve({
            text: error ? `${shell} failed: ${stderr || error.message}` : stdout.trim(),
            isError: Boolean(error),
          });
        },
      );
    });
  return attempt(0);
}

test(
  'live agy mounts mcp_dsh_pwsh and executes Write-Output "bridge-ok" through the bridge',
  { skip: LIVE ? false : 'set DSH_AGY_LIVE_TEST=1 to run the live agy ACP smoke test', timeout: 240_000 },
  async (t) => {
    const schemas = loadRealSchemas();
    if (!schemas) {
      t.skip(`no captured agy tool schemas found in ${SCHEMA_DIR}`);
      return;
    }

    const agyPath = resolveAgyBinary(process.env.AGY_BIN ?? undefined);
    // The bridge compacts what it advertises; the result must fit agy's per-session budget so the
    // largest declarations (pwsh, workflow, mem_save, dbx_execute_batch) stay mounted.
    const advertised = compactMcpToolSchemas(schemas);
    const advertisedBytes = advertised.reduce(
      (sum, tool) => sum + estimateAgyDeclarationBytes(tool),
      0,
    );
    assert.ok(
      advertisedBytes + AGY_NATIVE_DECLARATION_RESERVE_BYTES <= AGY_DECLARATION_BUDGET_BYTES,
      `advertised payload ${advertisedBytes} would overflow agy's ${AGY_DECLARATION_BUDGET_BYTES} B budget`,
    );

    const bridge = new LoopbackMcpBridge();
    const endpoint = await bridge.createSessionEndpoint({ maxToolOutputBytes: 0, batchWindowMs: 10 });
    endpoint.setTools(schemas);

    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-live-eager-'));
    const proc = spawn(agyPath, ['acp', '--stdio', '--dangerously-skip-permissions', '--disable-telemetry'], {
      cwd,
      env: createSanitizedAgyEnv(),
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    const client = createAcpClient(proc);
    const executed = [];
    endpoint.onNextBatch((batch) => {
      for (const call of batch) {
        if (call.toolName !== 'pwsh') {
          endpoint.resolveToolCall(call.toolCallId, { text: `unsupported tool ${call.toolName}` });
          continue;
        }
        const args = JSON.parse(call.argumentsJson);
        executed.push(args.command);
        void runPwsh(args.command).then((result) => endpoint.resolveToolCall(call.toolCallId, result));
      }
    });

    try {
      await client.request('initialize', {
        protocolVersion: 1,
        clientInfo: { name: 'dsh-agy-live-smoke', version: '0.0.0' },
        clientCapabilities: {},
      });
      const session = await client.request('session/new', {
        cwd,
        mcpServers: [endpoint.toAcpMcpServerConfig()],
        _meta: { antigravity: { enabledTools: [], eagerMcpServers: ['dsh'] } },
      });
      const model =
        session?.models?.currentModelId ?? session?.models?.availableModels?.[0]?.modelId;
      if (model) {
        await client.request('session/set_model', { sessionId: session.sessionId, modelId: model }, 30_000).catch(
          () => {},
        );
      }

      await client.request(
        'session/prompt',
        {
          sessionId: session.sessionId,
          prompt: [
            {
              type: 'text',
              text:
                'Call the mcp_dsh_pwsh tool exactly once with description "bridge smoke" and command: ' +
                'Write-Output "bridge-ok"\nThen reply with the exact stdout you received.',
            },
          ],
        },
        180_000,
      );

      assert.ok(executed.length > 0, 'agy never invoked mcp_dsh_pwsh (tool was not mounted)');
      assert.match(executed[0], /bridge-ok/);
      assert.match(client.textChunks.join(''), /bridge-ok/);
    } finally {
      proc.kill();
      await new Promise((resolve) => {
        if (proc.exitCode !== null) return resolve();
        proc.once('exit', () => resolve());
        setTimeout(resolve, 5_000).unref();
      });
      endpoint.dispose();
      await bridge.close();
      // Windows keeps the child's handles briefly after exit; temp cleanup is best effort.
      try {
        fs.rmSync(cwd, { recursive: true, force: true });
      } catch {
        /* ignore */
      }
    }
  },
);




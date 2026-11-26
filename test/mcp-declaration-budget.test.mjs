import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import {
  AGY_DECLARATION_BUDGET_BYTES,
  AGY_NATIVE_DECLARATION_RESERVE_BYTES,
  McpSessionEndpoint,
  compactMcpToolSchemas,
  estimateAgyDeclarationBytes,
  stripAgyUnsupportedSchemaKeywords,
  truncateDescription,
} from '../dist/core.js';

const FIXTURES = path.join(import.meta.dirname, 'fixtures', 'agy-declaration');
const DROPPED = [
  'pwsh',
  'workflow',
  'mcp__engram__mem_save',
  'mcp__dbx__dbx_execute_batch',
];
const CONTROLS = ['read', 'present'];
// Fixtures whose parameter names collide with JSON-Schema keywords (`pattern`, `title`).
const KEYWORD_PARAM_FIXTURES = ['glob', 'grep'];

const load = (name) => JSON.parse(fs.readFileSync(path.join(FIXTURES, `${name}.json`), 'utf8'));
const fixtureTools = () =>
  [...DROPPED, ...CONTROLS, ...KEYWORD_PARAM_FIXTURES].map(load);
const totalEstimate = (tools) => tools.reduce((sum, tool) => sum + estimateAgyDeclarationBytes(tool), 0);
const allowance = () => AGY_DECLARATION_BUDGET_BYTES - AGY_NATIVE_DECLARATION_RESERVE_BYTES;

/**
 * Build a 67-tool payload with the same shape as the real DSH set: the four tools agy dropped plus
 * the two controls, and 61 medium tools whose schemas average the ~1 KB of a real DSH tool.
 */
function realisticDshToolset() {
  const tools = fixtureTools();
  for (let i = 0; tools.length < 67; i++) {
    tools.push({
      name: `dsh_tool_${i}`,
      description:
        `Tool number ${i} from the DeepSeek Harness tool surface. `.repeat(12) +
        'Call it with a short JSON object; it returns text output.',
      parameters: {
        type: 'object',
        properties: {
          target: { type: 'string', description: 'Target path or identifier for this call.' },
          mode: { type: 'string', enum: ['fast', 'safe'], description: 'Execution mode.' },
          limit: { type: 'number', description: 'Optional limit for the result size.' },
          detail: { type: 'boolean', description: 'Return verbose detail when true.' },
        },
        required: ['target'],
      },
    });
  }
  return tools;
}

test('budget constants stay anchored to the measured per-session declaration cap', () => {
  // Measured against agy 1.5.18: `# dsh / Eager:` starts dropping the largest declaration once the
  // serialized tool block plus agy's native declarations exceed ~101.2 KB.
  assert.ok(
    AGY_DECLARATION_BUDGET_BYTES > 101_016 && AGY_DECLARATION_BUDGET_BYTES < 101_457,
    `unexpected budget ${AGY_DECLARATION_BUDGET_BYTES}`,
  );
  // 17 builtin declarations measured at 23,673 B; the user's environment adds `call_mcp_tool` (24,114 B).
  assert.ok(AGY_NATIVE_DECLARATION_RESERVE_BYTES > 24_114);
});

test('stripAgyUnsupportedSchemaKeywords drops keywords agy rejects or ignores', () => {
  const schema = {
    $schema: 'https://json-schema.org/draft/2020-12/schema',
    type: 'object',
    properties: {
      cell_char_limit: { type: 'number', format: 'uint64', minimum: 0, maximum: 4000 },
      mode: { type: 'string', enum: ['fast', 'safe'], default: 'fast', examples: ['fast'] },
      nested: {
        type: 'object',
        additionalProperties: true,
        properties: { flag: { type: 'boolean', const: true } },
      },
    },
    required: [],
    additionalProperties: true,
  };

  const stripped = stripAgyUnsupportedSchemaKeywords(schema);

  assert.equal(stripped.$schema, undefined);
  assert.equal(stripped.additionalProperties, undefined);
  assert.equal(stripped.required, undefined);
  assert.deepEqual(stripped.properties.mode.enum, ['fast', 'safe']);
  assert.equal(stripped.properties.mode.default, undefined);
  assert.equal(stripped.properties.mode.examples, undefined);
  assert.equal(stripped.properties.cell_char_limit.format, undefined);
  assert.equal(stripped.properties.cell_char_limit.minimum, undefined);
  assert.equal(stripped.properties.cell_char_limit.maximum, undefined);
  assert.equal(stripped.properties.cell_char_limit.type, 'number');
  assert.equal(stripped.properties.nested.additionalProperties, undefined);
  assert.equal(stripped.properties.nested.properties.flag.const, undefined);
  // The input object is never mutated.
  assert.equal(schema.$schema, 'https://json-schema.org/draft/2020-12/schema');
  assert.equal(schema.properties.nested.additionalProperties, true);
});

test('truncateDescription cuts on a word boundary without splitting UTF-8', () => {
  const text = 'Execute a PowerShell command and return its stdout. ' + 'ä½ å¥½ä¸–ç•ŒðŸš€'.repeat(80);
  const short = truncateDescription(text, 60);
  assert.ok(short.length <= 60, `length ${short.length}`);
  assert.ok(!short.includes('\uFFFD'));
  assert.match(short, /\.\.\.$/);
  assert.equal(truncateDescription('short text', 200), 'short text');
});

test('stripAgyUnsupportedSchemaKeywords keeps parameter names that collide with schema keywords', () => {
  const glob = stripAgyUnsupportedSchemaKeywords(load('glob').parameters);
  const grep = stripAgyUnsupportedSchemaKeywords(load('grep').parameters);
  const memSave = stripAgyUnsupportedSchemaKeywords(load('mcp__engram__mem_save').parameters);
  const workflow = stripAgyUnsupportedSchemaKeywords(load('workflow').parameters);

  // `pattern` and `title` are tool parameters here, not JSON-Schema keywords.
  assert.deepEqual(Object.keys(glob.properties).sort(), ['path', 'pattern']);
  assert.deepEqual(glob.required, ['pattern']);
  assert.deepEqual(Object.keys(grep.properties).sort(), ['include', 'path', 'pattern']);
  assert.deepEqual(grep.required, ['pattern']);
  assert.ok(Object.hasOwn(memSave.properties, 'title'));
  assert.deepEqual(memSave.required, ['title']);

  const workflowTitle = workflow.properties.meta.properties.phases.items.properties.title;
  assert.ok(workflowTitle, 'nested workflow parameter `title` must survive');
  assert.equal(workflowTitle.type, 'string');
  assert.deepEqual(workflow.properties.meta.properties.phases.items.required, ['title']);

  // Keyword-named parameters of every colliding name survive too.
  const synthetic = stripAgyUnsupportedSchemaKeywords({
    type: 'object',
    properties: {
      pattern: { type: 'string', format: 'regex' },
      title: { type: 'string' },
      format: { type: 'string', default: 'json' },
      default: { type: 'string' },
      type: { type: 'string' },
      description: { type: 'string' },
    },
    required: ['pattern', 'title'],
    additionalProperties: false,
  });
  assert.deepEqual(Object.keys(synthetic.properties).sort(), [
    'default',
    'description',
    'format',
    'pattern',
    'title',
    'type',
  ]);
  assert.deepEqual(synthetic.required, ['pattern', 'title']);
  assert.equal(synthetic.additionalProperties, undefined);
  // Schema-level keywords nested inside a parameter schema are still stripped.
  assert.equal(synthetic.properties.pattern.format, undefined);
  assert.equal(synthetic.properties.format.default, undefined);
});

test('stripAgyUnsupportedSchemaKeywords preserves map keys under $defs and patternProperties', () => {
  const stripped = stripAgyUnsupportedSchemaKeywords({
    type: 'object',
    properties: { id: { type: 'string' } },
    patternProperties: { '^x-': { type: 'string', title: 'ignored keyword' } },
    $defs: { title: { type: 'string' }, pattern: { type: 'string' } },
    definitions: { default: { type: 'number' } },
    dependentSchemas: { format: { properties: { value: { type: 'string' } } } },
  });

  assert.deepEqual(Object.keys(stripped.patternProperties), ['^x-']);
  assert.deepEqual(Object.keys(stripped.$defs).sort(), ['pattern', 'title']);
  assert.deepEqual(Object.keys(stripped.$defs.title), ['type']);
  assert.deepEqual(Object.keys(stripped.definitions), ['default']);
  assert.deepEqual(Object.keys(stripped.dependentSchemas), ['format']);
});

test('compaction preserves keyword-named parameters while staying inside the budget', () => {
  const tools = realisticDshToolset();
  const compacted = compactMcpToolSchemas(tools);

  const find = (name) => compacted.find((tool) => tool.name === name);
  assert.deepEqual(Object.keys(find('glob').parameters.properties).sort(), ['path', 'pattern']);
  assert.deepEqual(find('glob').parameters.required, ['pattern']);
  assert.deepEqual(Object.keys(find('grep').parameters.properties).sort(), [
    'include',
    'path',
    'pattern',
  ]);
  assert.ok(Object.hasOwn(find('mcp__engram__mem_save').parameters.properties, 'title'));
  assert.ok(
    find('workflow').parameters.properties.meta.properties.phases.items.properties.title,
    'nested workflow `title` must survive compaction',
  );
  assert.ok(
    totalEstimate(compacted) <= allowance(),
    `compacted payload ${totalEstimate(compacted)} exceeds allowance ${allowance()}`,
  );
});

test('compaction keeps a payload that already fits byte-for-byte intact', () => {
  const tools = fixtureTools();
  const compacted = compactMcpToolSchemas(tools);

  assert.deepEqual(
    compacted.map((tool) => tool.name),
    tools.map((tool) => tool.name),
  );
  assert.ok(totalEstimate(compacted) <= allowance());
  for (const tool of tools) {
    const next = compacted.find((candidate) => candidate.name === tool.name);
    assert.equal(next.description, tool.description, `${tool.name} description must not be truncated`);
    assert.deepEqual(next.parameters, tool.parameters, `${tool.name} schema must keep its shape`);
  }
});

test('compaction brings the full 67-tool DSH payload inside the agy declaration budget', () => {
  // The real session mounts 67 DSH tools that serialize to ~89 KB of declarations, which is what
  // pushed `pwsh`, `workflow`, `mem_save` and `dbx_execute_batch` out of `# dsh / Eager:`.
  const tools = realisticDshToolset();
  assert.equal(tools.length, 67);
  assert.ok(
    totalEstimate(tools) > allowance(),
    `fixture payload ${totalEstimate(tools)} must exceed the budget ${allowance()}`,
  );

  const compacted = compactMcpToolSchemas(tools);

  assert.equal(compacted.length, tools.length);
  assert.ok(
    totalEstimate(compacted) <= allowance(),
    `compacted payload ${totalEstimate(compacted)} exceeds allowance ${allowance()}`,
  );
  for (const tool of compacted) {
    assert.ok(tool.description.length > 0, `${tool.name} lost its description`);
    assert.equal(tool.parameters.type, 'object');
    assert.ok(Object.keys(tool.parameters.properties ?? {}).length > 0);
    assert.ok(Array.isArray(tool.parameters.required));
  }
  // Originals are untouched: DSH keeps the full ToolCallBlock round-trip.
  const pwsh = tools.find((tool) => tool.name === 'pwsh');
  assert.equal(pwsh.description.length, load('pwsh').description.length);
});

test('compaction truncates the longest descriptions first and leaves short ones alone', () => {
  const long = {
    name: 'long_tool',
    description: 'x'.repeat(9_000),
    parameters: { type: 'object', properties: {}, required: [] },
  };
  const short = {
    name: 'short_tool',
    description: 'Short and useful.',
    parameters: { type: 'object', properties: {}, required: [] },
  };

  const compacted = compactMcpToolSchemas([long, short], { totalBudgetBytes: 3_000 });

  const longOut = compacted.find((tool) => tool.name === 'long_tool');
  const shortOut = compacted.find((tool) => tool.name === 'short_tool');
  assert.ok(longOut.description.length < 3_000);
  assert.match(longOut.description, /\.\.\.$/);
  assert.equal(shortOut.description, 'Short and useful.');
  assert.ok(totalEstimate(compacted) <= 3_000);
});

test('endpoint advertises compacted schemas but tools/call still resolves the original tool', () => {
  const tools = realisticDshToolset();

  const endpoint = new McpSessionEndpoint({
    token: 'test-token',
    url: 'http://127.0.0.1:1/mcp',
    maxToolOutputBytes: 0,
    batchWindowMs: 0,
    onDispose: () => {},
  });
  endpoint.setTools(tools);

  const listed = callRpc(endpoint, { jsonrpc: '2.0', id: 1, method: 'tools/list' });
  const advertised = listed.tools;
  assert.equal(advertised.length, tools.length);
  const advertisedBytes = advertised.reduce(
    (sum, tool) =>
      sum +
      Buffer.byteLength(
        JSON.stringify({
          name: `mcp_dsh_${tool.name}`,
          description: `This is a tool from the dsh MCP server.\n${tool.description ?? ''}`,
          parameters: tool.inputSchema,
        }),
      ),
    0,
  );
  assert.ok(advertisedBytes <= allowance(), `advertised ${advertisedBytes} > ${allowance()}`);

  const pwsh = advertised.find((tool) => tool.name === 'pwsh');
  assert.ok(pwsh, 'pwsh must stay advertised');
  assert.ok(pwsh.description.length > 0);

  endpoint.onNextBatch(() => {});
  callRpc(endpoint, {
    jsonrpc: '2.0',
    id: 2,
    method: 'tools/call',
    params: { name: 'pwsh', arguments: { command: 'Write-Output "bridge-ok"', description: 'smoke' } },
  });
  const call = endpoint.getPendingCalls()[0];
  assert.ok(call, 'tool call must be registered on the endpoint');
  assert.equal(call.toolName, 'pwsh');
  assert.deepEqual(JSON.parse(call.argumentsJson), {
    command: 'Write-Output "bridge-ok"',
    description: 'smoke',
  });
  endpoint.dispose();
});

function callRpc(endpoint, message) {
  let payload = '';
  const res = {
    writableEnded: false,
    writeHead() {
      return this;
    },
    end(body) {
      this.writableEnded = true;
      if (body) payload += body;
    },
    on() {},
  };
  endpoint.handleRpc(message, res);
  return payload ? JSON.parse(payload).result : undefined;
}

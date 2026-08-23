const assert = require('node:assert/strict');
const { execFile } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { afterEach, beforeEach, test } = require('node:test');
const { promisify } = require('node:util');

const execFileAsync = promisify(execFile);

const workspaceRoot = path.resolve(__dirname, '..', '..', '..');
const harnessRoot = path.join(workspaceRoot, 'action-harness');
const binPath = path.join(harnessRoot, 'bin', 'action-harness.js');
const tmpRoot = path.join(harnessRoot, '.tmp-test-output');
const sessionFile = path.join(workspaceRoot, '.action-harness-session.json');

async function runHarness(input) {
  const { stdout, stderr } = await execFileAsync(process.execPath, [binPath, JSON.stringify(input)], {
    cwd: workspaceRoot,
    timeout: 20_000,
    maxBuffer: 1024 * 1024,
  });

  try {
    return JSON.parse(stdout);
  } catch (error) {
    error.message = `failed to parse harness output: ${error.message}\nstdout:\n${stdout}\nstderr:\n${stderr}`;
    throw error;
  }
}

async function stopHarness(actionName = 'it-stop') {
  if (!fs.existsSync(sessionFile)) return null;
  return runHarness({ action: 'stop', action_name: actionName });
}

function eventTypes(response) {
  return response.endState.custom.events.map((event) => event.type);
}

beforeEach(async () => {
  await stopHarness('it-cleanup-before');
  fs.rmSync(tmpRoot, { recursive: true, force: true });
});

afterEach(async () => {
  await stopHarness('it-cleanup-after');
  fs.rmSync(tmpRoot, { recursive: true, force: true });
});

test('executes timed key intervals and coordinate clicks through the CLI daemon', async () => {
  const start = await runHarness({
    action: 'start',
    action_name: 'it-start',
    file: 'action-harness/test-fixtures/click-target.html',
    force: true,
    headless: true,
    viewport: { width: 320, height: 240 },
    waitAfterLoad: 50,
    outputRoot: 'action-harness/.tmp-test-output/output',
    outDir: 'action-harness/.tmp-test-output/run',
    stateExpression: '() => window.readHarnessState()',
  });

  assert.equal(start.ok, true);
  assert.equal(start.action, 'start');
  assert.equal(start.output.state.custom.events.length, 0);

  const step = await runHarness({
    action: 'step',
    action_name: 'it-step-click',
    duration: 120,
    commands: [{ from: 0, to: 60, key: 'space' }],
    clicks: [{ at: 30, x: 64, y: 72 }],
    captures: [60],
  });

  assert.equal(step.ok, true);
  assert.equal(step.action, 'step');
  assert.equal(step.duration, 120);
  assert.deepEqual(step.commands, [{ from: 0, to: 60, key: 'space', resolvedKey: 'Space' }]);
  assert.deepEqual(step.clicks, [{ at: 30, x: 64, y: 72, button: 'left', clickCount: 1 }]);
  assert.deepEqual(eventTypes(step), ['keydown', 'pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click', 'keyup']);
  assert.deepEqual(
    step.endState.custom.events.find((event) => event.type === 'click'),
    { type: 'click', button: 0, buttons: 0, clientX: 64, clientY: 72, key: null }
  );
  assert.equal(step.endState.custom.activeId, 'target');
  assert.equal(step.captures.length, 3);
  assert.ok(fs.existsSync(step.responsePath));
  assert.ok(fs.existsSync(step.resultPath));
  for (const capture of step.captures) assert.ok(fs.existsSync(capture.path));

  const stop = await stopHarness();
  assert.equal(stop.ok, true);
  assert.equal(stop.action, 'stop');
});

test('rejects malformed click coordinates without closing the session', async () => {
  await runHarness({
    action: 'start',
    action_name: 'it-start-invalid-click',
    file: 'action-harness/test-fixtures/click-target.html',
    force: true,
    headless: true,
    waitAfterLoad: 50,
    outputRoot: 'action-harness/.tmp-test-output/output',
    outDir: 'action-harness/.tmp-test-output/run',
  });

  const invalidStep = await runHarness({
    action: 'step',
    action_name: 'it-invalid-click',
    duration: 100,
    clicks: [{ at: 25, x: 'nope', y: 72 }],
  });

  assert.equal(invalidStep.ok, false);
  assert.match(invalidStep.error, /click requires numeric x and y/);

  const state = await runHarness({ action: 'state', action_name: 'it-state-after-invalid' });
  assert.equal(state.ok, true);
  assert.equal(state.action, 'state');
});

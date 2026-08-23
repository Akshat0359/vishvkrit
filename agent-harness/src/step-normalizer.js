const defaultKeyAliases = {
  left: 'ArrowLeft',
  right: 'ArrowRight',
  up: 'ArrowUp',
  down: 'ArrowDown',
  jump: 'Space',
  space: 'Space',
  enter: 'Enter',
  esc: 'Escape',
};

function readNumber(value, fallback) {
  return Number(value ?? fallback);
}

function normalizeDuration(input) {
  const duration = readNumber(input.duration, input.ms ?? 1000);
  if (!Number.isFinite(duration) || duration < 0) {
    throw new Error('duration must be a non-negative number of milliseconds');
  }
  return duration;
}

function normalizeCommand(command, aliases) {
  const from = readNumber(command.from, command.start ?? command[0]);
  const to = readNumber(command.to, command.end ?? command[1]);
  const keyName = command.key ?? command.button ?? command[2];
  const key = aliases[keyName] || keyName;

  if (!Number.isFinite(from) || !Number.isFinite(to) || from < 0 || to < from) {
    throw new Error(`invalid command interval: ${JSON.stringify(command)}`);
  }
  if (!key) throw new Error(`command is missing key: ${JSON.stringify(command)}`);

  return { from, to, keyName, key };
}

function normalizeClick(click, duration) {
  const at = readNumber(click.at, click.from ?? 0);
  const x = Number(click.x);
  const y = Number(click.y);

  if (!Number.isFinite(at) || at < 0 || at > duration) {
    throw new Error(`invalid click time: ${JSON.stringify(click)}`);
  }
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    throw new Error(`click requires numeric x and y: ${JSON.stringify(click)}`);
  }

  return {
    at,
    x,
    y,
    button: click.button || 'left',
    clickCount: Number(click.clickCount || 1),
  };
}

function normalizeCaptures(input, duration) {
  const autoCaptures = input.autoCaptures !== false;
  const requestedCaptures = (input.captures || []).map(Number);
  return Array.from(new Set([...(autoCaptures ? [0, duration] : []), ...requestedCaptures]))
    .filter((capture) => Number.isFinite(capture) && capture >= 0 && capture <= duration)
    .sort((a, b) => a - b);
}

function normalizeStep(input, config, nextStepIndex) {
  const aliases = { ...defaultKeyAliases, ...(config.keyAliases || {}) };
  const duration = normalizeDuration(input);

  return {
    index: nextStepIndex,
    name: String(input.name || `step-${String(nextStepIndex).padStart(3, '0')}`),
    duration,
    commands: (input.commands || []).map((command) => normalizeCommand(command, aliases)),
    clicks: (input.clicks || []).map((click) => normalizeClick(click, duration)),
    captures: normalizeCaptures(input, duration),
  };
}

module.exports = {
  normalizeStep,
};

const eventPriority = {
  up: 0,
  down: 1,
  click: 2,
  capture: 3,
};

function compareEvents(left, right) {
  return left.at - right.at || (eventPriority[left.type] ?? 9) - (eventPriority[right.type] ?? 9);
}

function buildStepTimeline(step) {
  const events = [];

  for (const command of step.commands) {
    events.push({ at: command.from, type: 'down', command });
    events.push({ at: command.to, type: 'up', command });
  }
  for (const click of step.clicks) {
    events.push({ at: click.at, type: 'click', click });
  }
  for (const at of step.captures) {
    events.push({ at, type: 'capture' });
  }

  return events.sort(compareEvents);
}

module.exports = {
  buildStepTimeline,
};

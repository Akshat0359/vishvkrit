const path = require('path');

const harnessRoot = path.resolve(__dirname, '..');
const workspaceRoot = path.resolve(harnessRoot, '..');

module.exports = {
  harnessRoot,
  workspaceRoot,
  sessionFile: path.join(workspaceRoot, '.action-harness-session.json'),
  defaultOutputRoot: path.join(workspaceRoot, 'state', 'output'),
  defaultRecordingRoot: path.join(workspaceRoot, 'recordings'),
};

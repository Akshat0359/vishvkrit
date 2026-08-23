# Action Harness

`action-harness` is a generic, turn-based CLI harness for browser games and canvas apps.

The agent controls the game by calling the CLI with JSON. Each command must include an
`action_name`; that name becomes the output folder:

```text
state/output/<action_name>/
```

Recording is independent from the turn loop. Start once with `record:true`, perform as many
CLI turns as needed, then stop. The WebM path is returned by the `stop` response.

## Setup

```sh
cd action-harness
npm install
npm test
```

## Start

Start a browser session from a local file:

```sh
node action-harness/bin/action-harness.js '{
  "action": "start",
  "action_name": "run-start",
  "file": "sunnyland-platformer/index.html",
  "record": true,
  "keyAliases": {
    "left": "a",
    "right": "d",
    "jump": "w"
  }
}'
```

Start from a URL:

```sh
node action-harness/bin/action-harness.js '{
  "action": "start",
  "action_name": "run-start",
  "url": "http://localhost:3000",
  "record": true
}'
```

Useful `start` options:

- `url` or `file`: required target.
- `record`: enable Playwright WebM recording.
- `headless`: defaults to `true`; set `false` to watch the browser.
- `viewport`: defaults to `{ "width": 1024, "height": 620 }`.
- `videoSize`: defaults to the viewport.
- `keyAliases`: maps semantic names used in steps to real Playwright keys.
- `stateExpression`: optional JavaScript expression evaluated in the page for custom state.
- `outputRoot`: defaults to `state/output`.
- `outDir`: defaults to `recordings/action-harness-run-<timestamp>`.

## Turn Commands

Inspect state:

```sh
node action-harness/bin/action-harness.js '{
  "action": "state",
  "action_name": "turn-001-state"
}'
```

Capture a screenshot:

```sh
node action-harness/bin/action-harness.js '{
  "action": "screenshot",
  "action_name": "turn-001-screen",
  "name": "screen"
}'
```

Execute timed controls:

```sh
node action-harness/bin/action-harness.js '{
  "action": "step",
  "action_name": "turn-002-jump-right",
  "duration": 1200,
  "commands": [
    { "from": 0, "to": 900, "key": "right" },
    { "from": 150, "to": 230, "key": "jump" }
  ],
  "captures": [0, 600, 1200]
}'
```

Mouse clicks are also supported:

```sh
node action-harness/bin/action-harness.js '{
  "action": "step",
  "action_name": "turn-003-click-start",
  "duration": 500,
  "clicks": [
    { "at": 100, "x": 512, "y": 310 }
  ]
}'
```

Navigate or reset:

```sh
node action-harness/bin/action-harness.js '{"action":"reset","action_name":"reset-001"}'
```

Stop and finalize the recording:

```sh
node action-harness/bin/action-harness.js '{"action":"stop","action_name":"run-stop"}'
```

## State

By default, every response includes generic browser state:

- URL and title.
- Viewport dimensions.
- Active element summary.
- Canvas positions and sizes.

For game-specific state, pass a `stateExpression` on `start` or on an individual command.
It must be a JavaScript expression evaluated inside the page. A function expression is usually
the most convenient:

```json
{
  "stateExpression": "() => ({ score: window.score, lives: window.lives })"
}
```

For Sunnyland specifically:

```json
{
  "stateExpression": "() => ({ player: { x: Math.round(player.x), y: Math.round(player.y) }, gems: gemCount })"
}
```

If the expression throws, the response still includes generic state plus `customError`.

## Output Layout

Each turn writes:

- `response.json`: the main CLI response.
- `*.png`: screenshots captured during that command.
- `NNN-<action_name>.json`: detailed step log for `step` actions.

The active session is tracked in:

```text
.action-harness-session.json
```

This file is removed by `stop`.

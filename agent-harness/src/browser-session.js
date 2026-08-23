const fs = require('fs');
const path = require('path');
const { chromium } = require('playwright');
const { ensureDir, safeName, sleep, timestamp } = require('./file-utils');
const { targetUrl } = require('./protocol');
const { readPageState } = require('./state-reader');

class BrowserSession {
  constructor(config, paths) {
    this.config = config;
    this.paths = paths;
    this.browser = null;
    this.context = null;
    this.page = null;
    this.launchUrl = targetUrl(config);
    this.stateExpression = config.stateExpression || null;
    this.videoDir = null;
  }

  async start() {
    ensureDir(this.paths.runDir);
    if (this.config.record) {
      this.videoDir = ensureDir(path.join(this.paths.runDir, 'video'));
    }

    this.browser = await chromium.launch({
      headless: this.config.headless !== false,
    });
    this.context = await this.browser.newContext({
      viewport: this.config.viewport || { width: 1024, height: 620 },
      ...(this.config.record
        ? {
            recordVideo: {
              dir: this.videoDir,
              size: this.config.videoSize || this.config.viewport || { width: 1024, height: 620 },
            },
          }
        : {}),
    });
    this.page = await this.context.newPage();
    this.page.on('console', (msg) => {
      fs.appendFileSync(path.join(this.paths.runDir, 'browser-console.log'), `${msg.type()} ${msg.text()}\n`);
    });
    await this.navigate({ url: this.launchUrl, waitAfterLoad: this.config.waitAfterLoad });
  }

  async navigate(input) {
    const url = input.url || (input.file ? targetUrl(input) : this.launchUrl);
    const waitUntil = input.waitUntil || this.config.waitUntil || 'load';
    await this.page.goto(url, { waitUntil });
    await sleep(Number(input.waitAfterLoad ?? this.config.waitAfterLoad ?? 700));
  }

  async screenshot(outputDir, name) {
    const fileName = `${safeName(name || `capture-${timestamp()}`)}.png`;
    const file = path.join(outputDir, fileName);
    await this.page.screenshot({ path: file, fullPage: Boolean(this.config.fullPageScreenshots) });
    return file;
  }

  async keyDown(key) {
    await this.page.keyboard.down(key);
  }

  async keyUp(key) {
    await this.page.keyboard.up(key);
  }

  async click(click) {
    await this.page.mouse.click(click.x, click.y, {
      button: click.button,
      clickCount: click.clickCount,
    });
  }

  async state(expression) {
    return readPageState(this.page, expression || this.stateExpression);
  }

  async close() {
    const video = this.page ? this.page.video() : null;
    if (this.context) await this.context.close();
    const videoPath = video ? await video.path() : null;
    if (this.browser) await this.browser.close();
    return videoPath;
  }
}

module.exports = {
  BrowserSession,
};

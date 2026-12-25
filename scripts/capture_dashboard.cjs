// Capture a rendered Streamlit page through Chrome DevTools, after content loads.
const { spawn, spawnSync } = require('child_process');
const fs = require('fs');
const [url, output, expected, profile, port, action, size] = process.argv.slice(2);
const browser = 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const child = spawn(browser, ['--headless', '--disable-gpu', '--no-first-run', '--hide-scrollbars', '--force-device-scale-factor=1', `--window-size=${size || '1440,1000'}`, '--remote-allow-origins=*', `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, url], { windowsHide: true, stdio: 'ignore' });
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function main() {
  let targets;
  for (let i = 0; i < 80; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (targets.length) break; } catch (_) {}
    await delay(250);
  }
  if (!targets || !targets.length) throw new Error('Browser debugging endpoint did not start');
  const page = targets.find(target => target.type === 'page') || targets[0];
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let sequence = 0;
  const pending = new Map();
  ws.onmessage = event => { const data = JSON.parse(event.data); if (data.id && pending.has(data.id)) { const [resolve, reject] = pending.get(data.id); pending.delete(data.id); data.error ? reject(new Error(data.error.message)) : resolve(data.result); } };
  function call(method, params = {}) { return new Promise((resolve, reject) => { const id = ++sequence; pending.set(id, [resolve, reject]); ws.send(JSON.stringify({ id, method, params })); }); }
  await call('Page.enable');
  let ready = false;
  for (let i = 0; i < 120; i++) {
    const result = await call('Runtime.evaluate', { expression: `document.body && document.body.innerText.includes(${JSON.stringify(expected)})`, returnByValue: true });
    if (result.result.value) { ready = true; break; }
    await delay(500);
  }
  if (!ready) throw new Error(`Page content did not render: ${expected}`);
  if (action === 'explain' || action === 'predict') {
    const label = action === 'explain' ? 'Compute global importance' : 'Predict';
    const outputText = action === 'explain' ? 'Output space:' : 'Predicted class';
    let clicked = false;
    for (let i = 0; i < 120; i++) {
      const result = await call('Runtime.evaluate', { expression: `(()=>{const b=[...document.querySelectorAll('button')].find(x => x.innerText.trim() === ${JSON.stringify(label)}); if(!b)return false; b.click(); return true})()`, returnByValue: true });
      if (result.result.value) { clicked = true; break; }
      await delay(500);
    }
    if (!clicked) throw new Error(`${label} button did not render`);
    let explained = false;
    for (let i = 0; i < 180; i++) {
      const result = await call('Runtime.evaluate', { expression: `document.body && document.body.innerText.includes(${JSON.stringify(outputText)})`, returnByValue: true });
      if (result.result.value) { explained = true; break; }
      await delay(500);
    }
    if (!explained) throw new Error(`${label} result did not render`);
  }
  // Streamlit streams components after the heading; wait for the final API calls.
  await delay(7000);
  if (process.env.MODELFORGE_CAPTURE_DIAGNOSTIC === '1') {
    const details = await call('Runtime.evaluate', { expression: "[...document.querySelectorAll('[data-testid*=Vega], [data-testid*=vega]')].map(e => e.outerHTML).join('\\n')", returnByValue: true });
    fs.writeFileSync(`${profile}.chart.html`, details.result.value || '');
  }
  const screenshot = await call('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  fs.writeFileSync(output, Buffer.from(screenshot.data, 'base64'));
  ws.close();
  console.log(`Captured ${expected}`);
}
main().catch(error => { console.error(error.message); process.exitCode = 1; }).finally(() => {
  if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' });
  else child.kill();
});

const paths = {
  folder: 'M3 19V5h7l2 3h9v11z', moon: 'M20 14a8.5 8.5 0 0 1-10-10A8.5 8.5 0 1 0 20 14Z',
  sun: 'M7 12a5 5 0 1 0 10 0 5 5 0 1 0-10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1',
  search: 'M3 10a7 7 0 1 0 14 0 7 7 0 1 0-14 0m12 5 6 6',
  compare: 'M3 7h17l-4-4m5 14H4l4 4', down: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  chart: 'M3 3v17h18M6 14l5-6 4 4 6-7', box: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M8 5l9 5',
  link: 'M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-2 2m3 6a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l2-2',
  copy: 'M9 8h11v13H9zM5 16H4V3h11v1', menu: 'M3 6h18M3 12h18M3 18h18',
  completed: 'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0m6 0 3 3 5-6',
  running: 'M2 12h5l3-9 4 18 3-9h5', failed: 'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0m10-5v6m0 3v.2',
  sync: 'M3 11a9 9 0 0 1 15-6l2 2m0-5v5h-5M21 13a9 9 0 0 1-15 6l-2-2m0 5v-5h5'
}
export const icon = name => '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' +
  (Object.hasOwn(paths, name) ? paths[name] : paths.failed) + '"/></svg>'
export const el = id => document.getElementById(id)
export const esc = value => String(value ?? '').replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';')
export const num = (v, digits = 0) => Number.isFinite(v)
  ? v.toLocaleString('en-US', {maximumFractionDigits: digits, minimumFractionDigits: digits}) : 'N/A'
export const stamp = ts => new Date(ts).toLocaleString('en-US', {
  month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit'
})
export const url = r => '/api/runs/' + encodeURIComponent(r.run)
export const title = r => esc(r.label || r.run)
export const state = r => icon(r.status) + ' ' + esc(r.status)
export const recipe = r => ({hybrid25: 'Hybrid 25M', tiny: 'Tiny', small: 'Small'})[r.arch] || esc(r.arch)
export const command = cmd => `<div class="cmd"><code>${esc(cmd)}</code><button aria-label="Copy command"
  title="Copy command" data-copy>${icon('copy')}</button></div>`

export function checkpoints(r, current, all) {
  const parent = all.find(x => x.run === r.parent)
  const resume = r.run === current
  const details = [
    ['Saved at', stamp(r.ended_at || r.started_at)], ['Step', num(r.step)],
    ['Model', recipe(r)], ['Context', num(r.seq_len)], ['Batch', r.batch], ['Device', esc(r.device?.toUpperCase())]
  ].filter(([, v]) => v != null && v !== '' && v !== 'N/A')
  let message = 'No finished checkpoint for this run.'
  if (r.status === 'running') message = 'Weights will be available when training finishes.'
  return `<article class="sheet">
    <div class="row"><h2>${resume ? 'Current checkpoint' : 'Checkpoint'}</h2>
    ${r.checkpoint ? `<a class="action" href="${url(r)}/weights.safetensors" download>${icon('down')}Weights</a>` : ''}</div>
    <p><code>runs/${esc(r.run)}</code></p>
    ${parent ? `<p>Continued from <button class="text" data-run="${esc(parent.run)}">${title(parent)}</button></p>` : ''}
    ${r.checkpoint ? `<dl>${details.map(([key,v]) => `<div><dt>${key}</dt><dd>${v}</dd></div>`).join('')}</dl>
      <h3>Generate from this checkpoint</h3>${command('marrow generate "runs/' + r.run + '" --prompt "A red bird"')}
      ${resume ? '<h3>Continue training</h3>' + command('marrow resume --steps 10') :
      '<p>Resume uses your current checkpoint. Selecting a run here leaves it unchanged.</p>'}
      <p>The download contains weights only. Keep the project directory to resume training.</p>` : `<p>${message}</p>`}
    </article>`
}

const tools = {
  tensorboard: ['TensorBoard', 'uv run --no-project --with tensorboard==2.22.0 tensorboard --logdir runs/tracking/tensorboard --host 127.0.0.1'],
  wandb: ['Weights & Biases', null],
  mlflow: ['MLflow', 'uv run --no-project --with mlflow==3.19.0 mlflow ui --backend-store-uri sqlite:///runs/tracking/mlflow.db --host 127.0.0.1']
}
export function integrations(r) {
  const t = r.tracking || {}
  const active = new Set(t.targets || r.trackers)
  return `<article class="sheet"><div class="row"><h2>Local tracking</h2>
    <strong>${esc(t.status === 'ok' ? 'Saved' : t.status || 'Off')}</strong></div>
    <p>${active.size ? num(t.logged || 0) + ' steps logged, ' + num(t.dropped || 0) + ' dropped' :
      'Add --track to your next training command to save metrics for other tools.'}</p>
    ${t.message ? `<p class="warning">${esc(t.message)}</p>` : ''}
    ${Object.entries(tools).map(([id, [name, launch]]) => `
      <section class="target"><div class="row"><h3>${name}</h3><span>${active.has(id)
        ? (id === 'wandb' ? 'Offline' : 'Local') : 'Off'}</span></div>
        ${active.has(id) ? `<p><code>${esc(t.paths?.[id])}</code></p>
          ${t.ids?.[id] ? `<p>Run ID <code>${esc(t.ids[id])}</code></p>` : ''}
          ${launch ? command(launch) : '<p>Saved offline. No metrics are uploaded.</p>'}` :
          command('marrow train --track ' + id)}
      </section>`).join('')}
    <h3>Start a run with all three</h3>${command('marrow train --track all')}
    <p>Run these commands from the project directory. The first use downloads optional packages with uv.</p>
    </article>`
}

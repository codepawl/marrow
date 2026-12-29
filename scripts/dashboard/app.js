import {el, esc, num, icon, stamp, title, state, recipe, url, command, integrations, checkpoints} from './ui.js'
import {plot} from './charts.js'

let index = {runs:[]}
let chosen = ''
let other = ''
let lastIndex = ''
let epoch = 0
let panel = 'metrics'
let busy = false
const records = new Map()
const find = id => index.runs.find(r => r.run === id)
const active = () => find(chosen)
const isMobile = () => window.matchMedia('(max-width: 760px)').matches
const assign = (id, value) => { el(id).textContent = value }
const render = (id, value) => {
  if (el(id).innerHTML !== value) el(id).innerHTML = value
}

document.querySelectorAll('[data-icon]').forEach(node => { node.outerHTML = icon(node.dataset.icon) })
el('start').innerHTML = command('marrow train')
function theme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  el('theme').innerHTML = dark ? icon('sun') + ' Light mode' : icon('moon') + ' Dark mode'
}
theme(localStorage.theme === 'dark')
el('theme').onclick = () => {
  theme(document.documentElement.dataset.theme !== 'dark')
  localStorage.theme = document.documentElement.dataset.theme
}

function list() {
  const q = el('search').value.trim().toLowerCase()
  const rows = index.runs.filter(r => [r.label,r.run,r.arch,r.status].join(' ').toLowerCase().includes(q))
  assign('count', index.runs.length)
  const focused = document.activeElement?.dataset.run
  const html = rows.map(r => `<button data-run="${esc(r.run)}" aria-pressed="${r.run === chosen}"
      title="${esc(r.run)} (${esc(r.status)})">
      ${icon(r.status)}<span><strong>${title(r)}</strong>
      <small>Step ${num(r.step)}<time>${stamp(r.started_at)}</time></small></span>
    </button>`).join('') || '<p>' + (q ? 'No matching runs' : 'No runs yet') + '</p>'
  render('runs', html)
  if (focused) el('runs').querySelector('[data-run="' + CSS.escape(focused) + '"]')?.focus({preventScroll:true})
}
function drawer(open) {
  document.querySelector('aside').classList.toggle('open', open)
  el('drawer').setAttribute('aria-expanded', String(open))
}
el('drawer').onclick = () => drawer(el('drawer').getAttribute('aria-expanded') !== 'true')
el('search').oninput = list
el('follow').onchange = () => {
  if (el('follow').checked) select(index.runs[0]?.run, true)
}

function select(id, follow = false) {
  el('follow').checked = follow
  if (id === other) other = chosen
  chosen = id
  drawer(false)
  update()
}
el('compare').onchange = () => {
  other = el('compare').value
  if (other) el('follow').checked = false
  tab('metrics')
}
function tab(id) {
  panel = id
  document.querySelectorAll('nav button').forEach(b => {
    b.setAttribute('aria-pressed', String(b.dataset.panel === id))
    el(b.dataset.panel).hidden = b.dataset.panel !== id
  })
  update()
}
document.addEventListener('click', async event => {
  const b = event.target.closest('button')
  if (!b) return
  if (b.dataset.run) select(b.dataset.run)
  if (b.dataset.panel) tab(b.dataset.panel)
  if (b.hasAttribute('data-copy')) {
    const code = b.previousElementSibling
    try {
      await navigator.clipboard.writeText(code.textContent)
      b.innerHTML = icon('completed') + ' Copied'
      b.setAttribute('aria-label','Command copied')
    } catch {
      window.getSelection().selectAllChildren(code)
      b.textContent = 'Selected'
    }
    setTimeout(() => {
      b.innerHTML = icon('copy')
      b.setAttribute('aria-label','Copy command')
    }, 1800)
  }
})
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && isMobile()) drawer(false)
})

function stats(r) {
  const end = (r.start_step || 0) + r.steps
  const step = num(r.step) + (end ? ' <small>/ ' + num(end) + '</small>' : '')
  const progress = r.steps ? Math.max(0, Math.min(100, 100 * r.step / end)) : 0
  const latest = r.latest || {}
  const rate = latest.lr
  const fields = [
    ['Step', step, r.steps ? `<progress aria-label="Run progress" value="${progress}" max="100"></progress>` : ''],
    ['Loss', num(latest.loss, 4)],
    ['Throughput', num(latest.tok_s) + ' <small>tok/s</small>'],
    ['Learning rate', Number.isFinite(rate) ? (+rate.toPrecision(4)).toString() : 'N/A']
  ]
  render('stats', fields.map(([label,value,extra]) =>
    `<div><span>${label}</span><strong>${value}</strong>${extra || ''}</div>`).join(''))
}

async function data(r) {
  const saved = records.get(r.run)
  if (saved && saved.version === r.version) return {...saved, r}
  const result = r.metrics ? await get(url(r)) : {points:[]}
  const entry = {...result, version:r.version, r}
  if (records.size >= 4) records.delete(records.keys().next().value)
  records.set(r.run, entry)
  return entry
}
function update() {
  const turn = ++epoch
  const r = active()
  list()
  el('workspace').hidden = !r
  el('empty').hidden = !!r
  if (!r) return
  assign('label', r.label || r.run)
  const detail = [recipe(r), esc(r.device?.toUpperCase()), r.seq_len && 'Context ' + num(r.seq_len),
    r.batch && 'Batch ' + num(r.batch)].filter(Boolean)
  render('details', `<span class="status">${state(r)}</span>` + detail.map(s => '<span>'+s+'</span>').join(''))
  const status = r.tracking?.status
  const pending = status === 'starting' || status === 'running'
  const issue = status === 'error' || status === 'interrupted'
  el('pending').hidden = !issue && !(r.checkpoint && pending)
  assign('pending', issue ? 'Tracking incomplete. Check Integrations for details.' :
    'Checkpoint saved. Writing metrics to local trackers…')
  const candidates = index.runs.filter(x => x.run !== chosen && x.latest)
  if (!candidates.some(x => x.run === other)) other = ''
  const names = new Set()
  const duplicates = new Set()
  for (const item of index.runs) {
    if (names.has(item.label)) duplicates.add(item.label)
    names.add(item.label)
  }
  const opts = '<option value="">Compare</option>' + candidates.map(x => {
    const shortId = duplicates.has(x.label) ? ' (' + esc(x.run.slice(-5)) + ')' : ''
    return `<option value="${esc(x.run)}">${title(x)}${shortId}</option>`
  }).join('')
  if (el('compare').dataset.options !== opts) {
    el('compare').dataset.options = opts
    el('compare').innerHTML = opts
  }
  el('compare').value = other
  el('compare').disabled = !candidates.length
  el('compare').parentNode.title = candidates.length ? 'Compare with another run' : 'Train a second run to compare'
  el('export').hidden = !r.metrics
  el('export').href = url(r) + '/metrics.jsonl'
  el('export').download = r.run + '.jsonl'
  if (panel === 'checkpoints') return render(panel, checkpoints(r, index.current, index.runs))
  if (panel === 'tracking') return render(panel, integrations(r))
  stats(r)
  const entries = [r, find(other)].filter(Boolean)
  Promise.all(entries.map(data)).then(values => {
    if (turn === epoch) plot(values)
  }).catch(() => {
    if (turn === epoch) {
      lastIndex = ''
      el('plots').dataset.key = ''
      assign('plots', 'Metrics unavailable. Retrying…')
    }
  })
}

async function get(path) {
  const result = await fetch(path, {cache:'no-store', signal:AbortSignal.timeout(10000)})
  if (!result.ok) throw new Error('Unavailable')
  return result.json()
}
async function poll() {
  if (busy || document.hidden) return
  busy = true
  try {
    const value = await get('/api/runs')
    const text = JSON.stringify(value)
    el('notice').hidden = true
    const live = value.runs.some(r => r.status === 'running')
    render('connection', icon(live ? 'running' : 'sync') + (live ? 'Live' : 'Up to date'))
    if (text !== lastIndex) {
      index = value
      if (!active() || el('follow').checked) chosen = index.runs[0]?.run
      assign('project', value.project)
      document.title = value.project + ' | Marrow'
      update()
      lastIndex = text
    }
  } catch {
    assign('connection', 'Reconnecting')
    assign('notice', 'Connection lost. Showing the last update while we reconnect.')
    el('notice').hidden = false
  } finally {
    busy = false
  }
}
document.addEventListener('visibilitychange', poll)
setInterval(poll, 500)
poll()

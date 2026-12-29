import {el, esc, num, title} from './ui.js'

const ns = 'http://www.w3.org/2000/svg'
const fields = [
  ['loss', 'Training loss', 4],
  ['tok_s', 'Throughput', 1, 'tok/s'],
  ['grad_norm', 'Gradient norm', 4],
  ['vram_bytes', 'GPU memory', 1, 'MiB', 1048576]
]
let smooth = false
let relative = false
let last = []
let selection

function series(points, key, unit, offset) {
  let avg
  return points.filter(p => Number.isFinite(p[key])).map(p => {
    const raw = p[key] / unit
    avg = avg == null || !smooth ? raw : avg * 0.85 + raw * 0.15
    return {x:p.step - offset, y:avg, raw, step:p.step}
  })
}

function draw(host, entries, [key, name, digits, suffix = '', unit = 1]) {
  const curves = entries.map(({r, points}) => series(points, key, unit, relative ? r.start_step || 0 : 0))
  const values = curves.flat()
  const w = host.clientWidth
  if (!w || !values.length) return
  const h = host.clientHeight
  const compact = w < 490
  const left = compact ? 44 : 62, top = 12, bottom = h - 30, right = w - 18
  const xs = values.map(v => v.x), ys = values.map(v => v.y)
  const min = Math.min(...ys)
  const max = Math.max(...ys)
  const gap = (max - min || Math.abs(max) || 1) * 0.08
  const floor = min >= 0 ? Math.max(0, min - gap) : min - gap
  const ceil = max + gap
  const start = Math.min(...xs)
  const end = Math.max(start + 1, ...xs)
  const scaleX = x => left + (right - left) * (x - start) / (end - start)
  const scaleY = y => bottom - (bottom - top) * (y - floor) / (ceil - floor)
  const pos = v => scaleX(v.x).toFixed(2) + ',' + scaleY(v.y).toFixed(2)
  const label = (x, y, s, anchor) => `<text x="${x}" y="${y}" text-anchor="${anchor}">${s}</text>`
  const svg = host.querySelector('svg')
  svg.setAttribute('viewBox', '0 0 ' + w + ' ' + h)
  const grid = h > 205 ? 5 : 3
  let html = ''
  for (let i = 0; i <= grid; i++) {
    const v = floor + (ceil - floor) * i / grid
    const y = scaleY(v)
    const short = Math.abs(v) >= 10000 ? num(v/1000, 1) + 'k' :
      num(v, Math.min(6, Math.max(0, Math.ceil(-Math.log10((ceil-floor)/grid)) + 1)))
    html += `<path class="grid" d="M${left} ${y}H${right}"/>` + label(left-9, y+4, short, 'end')
  }
  const ticks = Math.min(end-start, compact ? 4 : 8)
  for (let i = 0; i <= ticks; i++) {
    const x = Math.round(start + (end - start) * i / ticks)
    html += label(scaleX(x), bottom+22, x >= 10000 ? +(x/1000).toFixed(2)+'k' : num(x), 'middle')
  }
  for (const i of curves.keys()) {
    const curve = curves[i]
    if (!curve.length) continue
    const d = 'M' + curve.map(pos).join('L')
    const tip = curve.at(-1)
    if (i === 0) html += `<path class="fill" d="${d}V${bottom}H${scaleX(curve[0].x)}Z"/>`
    html += `<g class="line${i}"><path d="${d}"/><circle cx="${scaleX(tip.x)}" cy="${scaleY(tip.y)}" r="4"/></g>`
  }
  svg.innerHTML = html
  const tip = host.querySelector('output')
  const hide = () => {
    tip.hidden = true
    svg.querySelector('.cursor')?.remove()
    if (selection?.host === host) selection = null
  }
  function show(x) {
    const closest = values.reduce((a,b) => Math.abs(a.x-x) < Math.abs(b.x-x) ? a : b)
    const px = scaleX(closest.x)
    selection = {host, x:closest.x}
    svg.querySelector('.cursor')?.remove()
    const cursor = document.createElementNS(ns, 'g')
    cursor.setAttribute('class','cursor')
    let marks = `<path d="M${px} ${top}V${bottom}"/>`
    let info = '<b>' + (relative ? 'Update ' : 'Step ') + num(closest.x) + '</b>'
    curves.forEach((curve,i) => {
      const v = curve.find(v => v.x === closest.x)
      if (!v) return
      marks += `<g class="line${i}"><circle cx="${px}" cy="${scaleY(v.y)}" r="5"/></g>`
      info += `<div>${title(entries[i].r)} <b>${num(v.raw, digits)}</b> ${suffix}</div>`
      if (smooth) info += '<div>Smoothed ' + num(v.y, digits) + '</div>'
    })
    cursor.innerHTML = marks
    svg.append(cursor)
    tip.innerHTML = info
    tip.hidden = false
    tip.style.left = Math.max(0, Math.min(w-tip.offsetWidth, px < w/2 ? px+12 : px-tip.offsetWidth-12)) + 'px'
  }
  host.onpointermove = e => show(start + (e.clientX - host.getBoundingClientRect().left - left) *
    (end - start) / (right - left))
  host.onpointerleave = host.onblur = hide
  host.onkeydown = e => {
    if (e.key === 'Escape') return hide()
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
    e.preventDefault()
    const here = selection?.host === host ? selection.x : end
    const prev = Math.max(start, ...xs.filter(v => v < here))
    const next = Math.min(end, ...xs.filter(v => v > here))
    show(({ArrowLeft:prev,ArrowRight:next,Home:start,End:end})[e.key])
  }
  if (selection?.host === host) show(selection.x)
}

function paint() {
  for (const field of fields) {
    const host = el('plot-' + field[0])
    if (host) draw(host, last, field)
  }
}
const observer = new ResizeObserver(paint)
observer.observe(el('plots'))

export function plot(entries) {
  last = entries
  const visible = fields.filter(([key]) => entries.some(e => e.points.some(p =>
    Number.isFinite(p[key]) && (key !== 'vram_bytes' || p[key] > 0))))
  const host = el('plots')
  if (!visible.length) {
    host.dataset.key = ''
    host.innerHTML = '<p class="sheet">' + (entries[0].r.status === 'running' ?
      'Waiting for the first logged step.' : 'No metrics were recorded for this run.') + '</p>'
    return
  }
  const compare = entries.length > 1
  const key = JSON.stringify([entries.map(e => [e.r.run,e.r.label]), visible])
  if (host.dataset.key !== key) {
    if (!compare) relative = false
    selection = null
    host.dataset.key = key
    const legend = entries.map(({r}, i) => `<span class="key line${i}"><svg aria-hidden="true" viewBox="0 0 22 4"><path d="M1 2h20"/></svg>${title(r)}</span>`).join('')
    host.innerHTML = visible.map(([key,name,,unit], i) => `<article class="sheet chart">
      <div class="row"><h2>${name} ${unit ? '<small>' + esc(unit) + '</small>' : ''}</h2>
      ${!i ? `<div class="settings">${compare ? '<label><input type="checkbox" id="relative">Align starts</label>' : ''}
        <label title="Exponential moving average with weight 0.85 on prior history">
          <input type="checkbox" id="smooth">Smooth</label></div>` : ''}</div>
      ${compare ? '<div class="legend">' + legend + '</div>' : ''}
      <div tabindex="0" class="plot" id="plot-${key}" role="group" aria-label="${name}. Arrow keys inspect steps.">
        <svg role="img" aria-label="${name} by step"></svg><output hidden></output>
      </div><div class="axis"></div>
    </article>`).join('')
    el('smooth').checked = smooth
    el('smooth').onchange = e => {
      smooth = e.target.checked
      paint()
    }
    if (compare) {
      el('relative').checked = relative
      el('relative').onchange = e => {
        relative = e.target.checked
        plot(last)
      }
    }
  }
  host.querySelectorAll('.axis').forEach(node => { node.textContent = relative ? 'Update within run' : 'Step' })
  el('sampling').textContent = entries.some(e => e.sampled)
    ? 'Long history sampled for display. Use Export JSONL for all steps.' : ''
  paint()
}

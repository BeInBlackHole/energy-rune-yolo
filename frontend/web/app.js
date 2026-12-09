'use strict';

const $ = id => document.getElementById(id);
const form = $('config');
const states = {preparing: '准备中', running: '训练中', stopping: '正在停止', complete: '已完成',
  stopped: '已停止', failed: '失败', interrupted: '已中断'};
const terminal = new Set(['complete', 'stopped', 'failed', 'interrupted']);
let context, selected, current, saving = false, online = false, polling = false;

async function request(path, body) {
  const response = await fetch(path, body === undefined ? undefined : {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Session-Token': context.token},
    body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `请求失败 (${response.status})`);
  return data;
}

function connection(ok) {
  online = ok;
  $('connection').className = `connection ${ok ? 'online' : 'offline'}`;
  $('connection').textContent = ok ? '本机服务已连接' : '本机服务未连接';
  ready();
}

function error(message = '') {
  $('form-error').textContent = message;
  $('form-error').hidden = !message;
}

function mode() { return new FormData(form).get('mode'); }

function ready() {
  const preset = context?.modes[mode()];
  $('start').disabled = !online || saving || Boolean(context?.active || preset?.error) || !$('weights').value;
}

function presetChanged() {
  if (!context) return;
  const preset = context.modes[mode()];
  const oldValue = $('weights').value;
  const options = preset.weights.map(key => {
    const weight = context.weights[key];
    const option = new Option(weight.label + (weight.available ? '' : '（文件缺失）'), key);
    option.disabled = !weight.available;
    return option;
  });
  $('weights').replaceChildren(...options);
  $('weights').value = options.find(option => option.value === oldValue && !option.disabled)?.value ||
    options.find(option => !option.disabled)?.value || '';
  $('dataset-name').textContent = preset.label;
  $('dataset-count').textContent = preset.error || `训练 ${preset.counts.train.toLocaleString()} 帧 · 验证 ${preset.counts.val.toLocaleString()} 帧`;
  $('dataset-path').textContent = preset.path;
  $('dataset').classList.toggle('invalid', Boolean(preset.error));
  ready();
}

function statusBadge(state) {
  const span = document.createElement('span');
  span.className = `status ${state}`;
  span.textContent = states[state] || '待启动';
  return span;
}

function runHistory() {
  const list = $('run-list');
  if (!context.runs.length) {
    const text = document.createElement('p');
    text.className = 'muted';
    text.textContent = '暂无训练记录。启动训练后，结果会保存在这里。';
    list.replaceChildren(text);
    return;
  }
  list.replaceChildren(...context.runs.map(job => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'run-item';
    button.setAttribute('aria-current', String(job.id === selected));
    const name = document.createElement('strong');
    name.textContent = job.spec.name;
    const date = document.createElement('time');
    date.dateTime = job.created;
    date.textContent = new Intl.DateTimeFormat('zh-CN', {month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit'}).format(new Date(job.created));
    button.append(name, date, statusBadge(job.status));
    button.addEventListener('click', async () => {
      selected = job.id;
      runHistory();
      await loadSelected();
      $('progress').scrollIntoView({block: 'start', behavior: 'smooth'});
    });
    return button;
  }));
}

function format(value) { return Number.isFinite(value) ? value.toFixed(3) : '—'; }

function render(job) {
  current = job;
  const latest = job.metrics.at(-1);
  const epoch = latest?.epoch || 0;
  const target = job.spec.epochs;
  const percent = job.status === 'complete' ? 100 : Math.min(100, Math.round(100 * epoch / target));
  $('run-name').textContent = `${job.spec.name} · ${job.message}`;
  $('status').className = `status ${job.status}`;
  $('status').textContent = states[job.status];
  $('epoch-text').textContent = `已记录 ${epoch} / ${target} 轮`;
  $('percent').textContent = `${percent}%`;
  $('progress-bar').value = percent;
  for (const key of ['map50', 'map', 'pose']) $(key).textContent = format(latest?.[key]);
  const log = $('log');
  const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 35;
  if (log.textContent !== (job.log || job.message)) {
    log.textContent = job.log || job.message;
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  $('stop').hidden = !['preparing', 'running', 'stopping'].includes(job.status);
  $('stop').disabled = job.status === 'stopping';
  $('receipt').hidden = false;
  $('receipt-text').textContent = `${context.weights[job.spec.weight].label} · ${job.spec.epochs} 轮 · 批大小 ${job.spec.batch} · ${job.spec.imgsz} px · Mosaic ${job.spec.mosaic}`;
  const links = $('artifacts');
  links.hidden = !job.artifacts.length;
  if (links.dataset.key !== `${job.id}:${job.artifacts.join()}`) {
    const labels = {weights: '下载最佳权重', last: '下载最后一轮权重', metrics: '下载指标 CSV'};
    const path = document.createElement('p');
    path.className = 'result-path';
    path.textContent = job.directory;
    links.replaceChildren(...job.artifacts.map(key => {
      const link = document.createElement('a');
      link.href = `/api/runs/${job.id}/files/${key}`;
      link.textContent = labels[key];
      return link;
    }), path);
    links.dataset.key = `${job.id}:${job.artifacts.join()}`;
  }
  draw();
}

function draw() {
  const canvas = $('chart');
  const bounds = canvas.getBoundingClientRect();
  const px = window.devicePixelRatio || 1;
  const w = bounds.width, h = bounds.height;
  canvas.width = w * px;
  canvas.height = h * px;
  const ctx = canvas.getContext('2d');
  ctx.scale(px, px);
  const rows = current?.metrics || [];
  $('chart-empty').hidden = Boolean(rows.length);
  if (!rows.length || w < 80) return;
  const left = 39, right = w - 12, top = 11, bottom = h - 24;
  const x = epoch => left + (right - left) * (epoch - 1) / Math.max(1, rows.at(-1).epoch - 1);
  const y = value => bottom - (bottom - top) * Math.min(1, Math.max(0, value));
  ctx.font = '11px Segoe UI, sans-serif';
  ctx.fillStyle = '#59708e';
  ctx.strokeStyle = '#e2e9f4';
  for (const v of [0, 0.25, 0.5, 0.75, 1]) {
    const line = y(v);
    ctx.beginPath(); ctx.moveTo(left, line); ctx.lineTo(right, line); ctx.stroke();
    ctx.fillText(v.toFixed(2), 3, line + 3);
  }
  ctx.fillText('第 1 轮', left, h - 5);
  if (rows.length > 1) {
    const label = `第 ${rows.at(-1).epoch} 轮`;
    ctx.fillText(label, right - ctx.measureText(label).width, h - 5);
  }
  ctx.beginPath();
  for (const [i, row] of rows.entries()) {
    if (!i) ctx.moveTo(x(row.epoch), y(row.map));
    else ctx.lineTo(x(row.epoch), y(row.map));
  }
  ctx.strokeStyle = '#2469ec'; ctx.lineWidth = 2; ctx.stroke();
  ctx.beginPath(); ctx.arc(x(rows.at(-1).epoch), y(rows.at(-1).map), 3.5, 0, 2 * Math.PI);
  ctx.fillStyle = '#2469ec'; ctx.fill();
}

async function setup() {
  context = await request('/api/bootstrap');
  if (!selected) selected = context.active || context.runs[0]?.id;
  $('output-path').textContent = context.output;
  connection(true);
  presetChanged();
  runHistory();
}

async function loadSelected() {
  if (!selected) return;
  const id = selected;
  const job = await request(`/api/runs/${id}`);
  if (id === selected) render(job);
}

async function poll() {
  if (polling || saving) return;
  polling = true;
  try {
    if (!context || !online) await setup();
    if (!context.active) {
      const status = await request('/api/status');
      if (status.active) {
        await setup();
        if (!current) selected = context.active;
      }
    }
    if (context.active) {
      const active = await request(`/api/runs/${context.active}`);
      if (selected === active.id) render(active);
      if (terminal.has(active.status)) await setup();
      else {
        const row = context.runs.find(job => job.id === active.id);
        if (!row) await setup();
        else if (row.status !== active.status) {
          row.status = active.status;
          runHistory();
        }
      }
    } else if (selected && !current) await loadSelected();
    connection(true);
  } catch (err) {
    connection(false);
  } finally {
    polling = false;
  }
}

form.addEventListener('change', event => {
  error();
  if (event.target.name === 'mode') presetChanged();
  ready();
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  error();
  const spec = Object.fromEntries(new FormData(form));
  for (const key of ['epochs', 'batch', 'imgsz', 'mosaic']) spec[key] = Number(spec[key]);
  saving = true;
  ready();
  try {
    const {id} = await request('/api/runs', spec);
    selected = id;
    await setup();
    await loadSelected();
  } catch (err) {
    error(err.message);
  } finally {
    saving = false;
    ready();
  }
});

$('stop').addEventListener('click', async () => {
  if (!current || !window.confirm('停止这次训练？已经生成的结果会保留。')) return;
  $('stop').disabled = true;
  try {
    await request(`/api/runs/${current.id}/stop`, {});
    await loadSelected();
  } catch (err) {
    error(err.message);
    $('stop').disabled = false;
  }
});

new ResizeObserver(draw).observe($('chart'));
poll();
setInterval(poll, 1700);

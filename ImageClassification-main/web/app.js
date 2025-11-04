const API = 'http://127.0.0.1:8000';

const fileInput = document.getElementById('file');
const drop = document.getElementById('drop');
const preview = document.getElementById('preview');
const predictBtn = document.getElementById('predict');
const result = document.getElementById('result');
const statusEl = document.getElementById('status');

let currentFile = null;

// drag & drop
['dragenter','dragover'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); e.stopPropagation(); drop.style.borderColor = '#6aa3ff';
}));
['dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault(); e.stopPropagation(); drop.style.borderColor = '#24315d';
}));
drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('drop', e => {
  const f = e.dataTransfer.files[0];
  if (!f) return;
  setFile(f);
});

// file input
fileInput.addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  setFile(f);
});

function setFile(f){
  currentFile = f;
  preview.src = URL.createObjectURL(f);
  preview.style.display = 'block';
  result.innerHTML = '';
  statusEl.textContent = '';
}

predictBtn.addEventListener('click', async () => {
  if (!currentFile) return alert('Choose an image first.');

  const fd = new FormData();
  fd.append('file', currentFile);

  statusEl.textContent = 'Predicting…';
  predictBtn.disabled = true;

  try {
    const res = await fetch(`${API}/predict`, { method: 'POST', body: fd });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    renderPreds(data.topk || []);
    statusEl.textContent = 'Done';
  } catch (err) {
    statusEl.textContent = 'Error';
    result.innerHTML = `<div class="row"><div class="label">Request failed</div><div class="score">${err.message}</div></div>`;
  } finally {
    predictBtn.disabled = false;
  }
});

function renderPreds(items){
  result.innerHTML = '';
  items.forEach(({class: label, confidence}) => {
    const row = document.createElement('div'); row.className = 'row';
    const lab = document.createElement('div'); lab.className = 'label'; lab.textContent = label.replaceAll('_',' ');
    const bar = document.createElement('div'); bar.className = 'bar';
    const fill = document.createElement('div'); fill.className = 'fill';
    const pct = Math.max(0, Math.min(100, confidence * 100));
    fill.style.width = '0%'; // animate
    requestAnimationFrame(() => { fill.style.width = pct.toFixed(2) + '%'; });
    const score = document.createElement('div'); score.className = 'score'; score.textContent = pct.toFixed(2) + '%';
    bar.appendChild(fill);
    row.append(lab, bar, score);
    result.appendChild(row);
  });
}

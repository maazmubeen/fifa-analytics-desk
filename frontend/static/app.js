const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('file-input');
const dropzoneText = document.getElementById('dropzone-text');
const trainBtn = document.getElementById('train-btn');
const trainError = document.getElementById('train-error');

const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');

const panelResults = document.getElementById('panel-results');
const panelPredict = document.getElementById('panel-predict');

let selectedFile = null;
let lastTrainResponse = null;

// ---------------------------------------------------------------- Upload UI
['dragover', 'dragenter'].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add('dragover'); })
);
['dragleave', 'drop'].forEach(evt =>
  dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove('dragover'); })
);
dropzone.addEventListener('drop', e => {
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});
fileInput.addEventListener('change', e => {
  const file = e.target.files[0];
  if (file) setFile(file);
});

function setFile(file) {
  selectedFile = file;
  dropzoneText.textContent = file.name;
  trainBtn.disabled = false;
  trainError.textContent = '';
}

// ---------------------------------------------------------------- Train
trainBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  trainBtn.disabled = true;
  trainBtn.textContent = 'Training...';
  trainError.textContent = '';

  const formData = new FormData();
  formData.append('file', selectedFile);

  try {
    const res = await fetch('/api/train', { method: 'POST', body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Training failed');

    lastTrainResponse = data;
    renderResults(data);
    renderPredictForm(data);

    statusDot.classList.add('on');
    statusText.textContent = `MODEL READY \u2014 ${data.target_mode.toUpperCase()}`;
  } catch (err) {
    trainError.textContent = err.message;
  } finally {
    trainBtn.disabled = false;
    trainBtn.textContent = 'Train model';
  }
});

// ---------------------------------------------------------------- Results rendering
function renderResults(data) {
  panelResults.hidden = false;

  document.getElementById('target-mode-label').textContent =
    data.target_mode.replace('_', ' ').toUpperCase();
  document.getElementById('accuracy-digits').textContent =
    (data.models[data.best_model].accuracy * 100).toFixed(1) + '%';
  document.getElementById('best-model-label').textContent = `best model \u2014 ${data.best_model}`;

  const tbody = document.getElementById('model-table-body');
  tbody.innerHTML = '';
  Object.entries(data.models).forEach(([name, m]) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${name}</td><td>${(m.accuracy * 100).toFixed(1)}%</td>`;
    tbody.appendChild(tr);
  });

  renderConfusionMatrix(data.models[data.best_model].confusion_matrix, data.target_names);
  renderFeatureImportance(data.feature_importances);

  panelResults.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderConfusionMatrix(matrix, labels) {
  const container = document.getElementById('confusion-matrix');
  container.innerHTML = '';
  const max = Math.max(...matrix.flat());

  const grid = document.createElement('div');
  grid.style.display = 'grid';
  grid.style.gridTemplateColumns = `70px repeat(${labels.length}, 1fr)`;
  grid.style.gap = '4px';

  grid.appendChild(document.createElement('div'));
  labels.forEach(l => {
    const el = document.createElement('div');
    el.className = 'cm-label';
    el.textContent = l;
    grid.appendChild(el);
  });

  matrix.forEach((row, i) => {
    const rowLabel = document.createElement('div');
    rowLabel.className = 'cm-label';
    rowLabel.textContent = labels[i];
    grid.appendChild(rowLabel);

    row.forEach(val => {
      const cell = document.createElement('div');
      cell.className = 'cm-cell';
      const intensity = max ? val / max : 0;
      cell.style.background = `rgba(242, 183, 5, ${0.12 + intensity * 0.6})`;
      cell.textContent = val;
      grid.appendChild(cell);
    });
  });

  container.appendChild(grid);
}

function renderFeatureImportance(importances) {
  const container = document.getElementById('feature-importance');
  container.innerHTML = '';
  if (!importances || importances.length === 0) {
    container.innerHTML = '<p style="color:var(--text-dim); font-size:13px;">Feature importance is only available for the Random Forest model when it is the best performer.</p>';
    return;
  }
  const max = importances[0].importance;
  importances.slice(0, 10).forEach(({ feature, importance }) => {
    const row = document.createElement('div');
    row.className = 'fi-row';
    row.innerHTML = `
      <div class="fi-name" title="${feature}">${feature}</div>
      <div class="fi-bar-track"><div class="fi-bar-fill" style="width:${(importance / max) * 100}%"></div></div>
      <div class="fi-value">${(importance * 100).toFixed(1)}%</div>
    `;
    container.appendChild(row);
  });
}

// ---------------------------------------------------------------- Predict form
function renderPredictForm(data) {
  panelPredict.hidden = false;
  const form = document.getElementById('predict-form');
  form.innerHTML = '';

  data.feature_order.forEach(col => {
    const meta = data.feature_meta[col];
    const field = document.createElement('div');
    field.className = 'field';

    const label = document.createElement('label');
    label.textContent = col;
    label.setAttribute('for', `f-${col}`);
    field.appendChild(label);

    if (meta.type === 'categorical') {
      const select = document.createElement('select');
      select.id = `f-${col}`;
      select.name = col;
      meta.options.forEach(opt => {
        const option = document.createElement('option');
        option.value = opt;
        option.textContent = opt;
        select.appendChild(option);
      });
      field.appendChild(select);
    } else {
      const input = document.createElement('input');
      input.type = 'number';
      input.step = 'any';
      input.id = `f-${col}`;
      input.name = col;
      input.value = meta.default.toFixed(2);
      input.min = meta.min;
      input.max = meta.max;
      field.appendChild(input);
    }
    form.appendChild(field);
  });

  const submit = document.createElement('button');
  submit.type = 'submit';
  submit.className = 'btn btn--primary predict-form__submit';
  submit.textContent = 'Run prediction';
  form.appendChild(submit);

  form.onsubmit = handlePredictSubmit;
}

async function handlePredictSubmit(e) {
  e.preventDefault();
  const form = e.target;
  const payload = {};
  lastTrainResponse.feature_order.forEach(col => {
    const el = document.getElementById(`f-${col}`);
    payload[col] = el.value;
  });

  const submitBtn = form.querySelector('button[type="submit"]');
  submitBtn.disabled = true;
  submitBtn.textContent = 'Running...';

  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || 'Prediction failed');
    renderPredictResult(data);
  } catch (err) {
    document.getElementById('predict-result').innerHTML =
      `<div class="predict-result__placeholder" style="color:var(--loss)">${err.message}</div>`;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = 'Run prediction';
  }
}

function renderPredictResult(data) {
  const container = document.getElementById('predict-result');
  let html = `
    <div class="predict-result__label">PREDICTED OUTCOME</div>
    <div class="predict-result__value">${data.prediction}</div>
  `;
  if (data.probabilities) {
    const max = Math.max(...Object.values(data.probabilities));
    html += '<div style="display:flex; flex-direction:column; gap:8px; margin-top:8px;">';
    Object.entries(data.probabilities)
      .sort((a, b) => b[1] - a[1])
      .forEach(([label, p]) => {
        html += `
          <div class="prob-row">
            <div class="prob-name">${label}</div>
            <div class="prob-track"><div class="prob-fill" style="width:${(p / max) * 100}%"></div></div>
            <div class="prob-value">${(p * 100).toFixed(1)}%</div>
          </div>
        `;
      });
    html += '</div>';
  }
  container.innerHTML = html;
}

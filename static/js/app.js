const $ = (selector) => document.querySelector(selector);

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (char) => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  }[char]));
}

function chartDefaults() {
  if (!window.Chart) return;
  Chart.defaults.color = '#cbd5e1';
  Chart.defaults.borderColor = 'rgba(255,255,255,.08)';
  Chart.defaults.font.family = 'Inter, sans-serif';
}

async function loadAnalytics() {
  const labelCanvas = $('#labelChart');
  if (!labelCanvas) return;
  const response = await fetch('/api/analytics');
  const data = await response.json();
  new Chart(labelCanvas, {
    type: 'doughnut',
    data: {
      labels: ['REAL', 'FAKE', 'MISLEADING'],
      datasets: [{ data: [data.labels.REAL, data.labels.FAKE, data.labels.MISLEADING], backgroundColor: ['#18f2b2', '#f43f5e', '#f7c948'] }]
    },
    options: { plugins: { legend: { position: 'bottom' } }, cutout: '68%' }
  });
  const qualityValues = ['accuracy', 'precision', 'recall', 'f1'].map((key) => Number.isFinite(data.quality[key]) ? data.quality[key] : 0);
  new Chart($('#qualityChart'), {
    type: 'bar',
    data: {
      labels: ['Accuracy', 'Precision', 'Recall', 'F1'],
      datasets: [{ label: data.quality_source || 'Validation quality', data: qualityValues, backgroundColor: '#18f2b2' }]
    },
    options: { scales: { y: { min: 0, max: 100 } } }
  });
}

function initHeroChart() {
  const canvas = $('#heroChart');
  if (!canvas) return;
  new Chart(canvas, {
    type: 'line',
    data: {
      labels: ['Claim', 'Sources', 'References', 'Image', 'Notes'],
      datasets: [{ label: 'Review signals', data: [38, 72, 61, 44, 56], borderColor: '#18f2b2', backgroundColor: 'rgba(24,242,178,.12)', fill: true, tension: .42 }]
    },
    options: { plugins: { legend: { display: false } } }
  });
}

function renderResult(result) {
  const color = result.label === 'REAL' ? 'text-neon' : result.label === 'FAKE' ? 'text-rose-300' : 'text-solar';
  const terms = result.suspicious_terms.length ? result.suspicious_terms.map((term) => `<span class="badge">${escapeHtml(term)}</span>`).join(' ') : '<span class="text-slate-400">No major suspicious terms detected.</span>';
  const evidence = result.live_evidence || { status: 'UNAVAILABLE', score: 0, matches: [], message: 'Live evidence unavailable.' };
  const matches = evidence.matches.length ? evidence.matches.map((item) => `
    <a class="block rounded-lg border border-white/10 bg-white/5 p-3 hover:border-neon/40" href="${escapeHtml(item.url)}" target="_blank" rel="noreferrer">
      <span class="text-xs font-bold uppercase tracking-wide text-neon">${escapeHtml(item.source || 'Source')} · ${escapeHtml(item.score)}%</span>
      <span class="mt-1 block text-sm text-slate-200">${escapeHtml(item.title)}</span>
    </a>
  `).join('') : '<p class="text-sm text-slate-400">No live source matches returned.</p>';
  $('#resultPanel').innerHTML = `
    <div class="flex items-start justify-between gap-4">
      <div>
        <p class="text-sm text-slate-400">Assessment</p>
        <h3 class="mt-1 text-4xl font-black ${color}">${result.label}</h3>
      </div>
      <div class="text-right">
        <p class="text-sm text-slate-400">Confidence</p>
        <p class="mt-1 text-3xl font-black">${result.confidence}%</p>
      </div>
    </div>
    <div class="mt-5 grid gap-3 sm:grid-cols-4">
      <div class="metric-tile"><span>Text</span><strong>${result.text_score}%</strong></div>
      <div class="metric-tile"><span>Clickbait</span><strong>${result.clickbait_score}%</strong></div>
      <div class="metric-tile"><span>Image</span><strong>${result.image_score ?? 'N/A'}</strong></div>
      <div class="metric-tile"><span>Live</span><strong>${escapeHtml(evidence.score)}%</strong></div>
    </div>
    <p class="mt-5 leading-7 text-slate-300">${escapeHtml(result.explanation)}</p>
    <div class="mt-4 flex flex-wrap gap-2">${terms}</div>
    <div class="mt-5 rounded-lg border border-white/10 bg-slate-950/50 p-4">
      <div class="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <p class="text-sm font-bold text-white">Recent Source Evidence</p>
          <p class="text-xs text-slate-400">${escapeHtml(evidence.status)} · ${escapeHtml(evidence.message)}</p>
        </div>
        <span class="badge">${escapeHtml(evidence.query || 'recent trusted sources')}</span>
      </div>
      <div class="space-y-2">${matches}</div>
    </div>
  `;
}

function initPredictionForm() {
  const form = $('#predictionForm');
  if (!form) return;
  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    $('#scanState').textContent = 'Scanning';
    $('#resultPanel').innerHTML = '<div class="scan-loader"></div><p class="mt-4 text-slate-300">Running text, image, reference, and fusion checks...</p>';
    const response = await fetch('/api/predict', { method: 'POST', body: new FormData(form) });
    const payload = await response.json();
    $('#scanState').textContent = response.ok ? 'Complete' : 'Needs input';
    if (!response.ok) {
      $('#resultPanel').innerHTML = `<p class="text-rose-200">${payload.error || 'Prediction failed.'}</p>`;
      return;
    }
    renderResult(payload);
  });
}

function initAdminCharts() {
  if (!window.adminMetrics || !$('#adminQuality')) return;
  const q = window.adminMetrics.quality;
  const qualityValues = ['accuracy', 'precision', 'recall', 'f1'].map((key) => Number.isFinite(q[key]) ? q[key] : 0);
  new Chart($('#adminQuality'), {
    type: 'radar',
    data: { labels: ['Accuracy', 'Precision', 'Recall', 'F1'], datasets: [{ label: window.adminMetrics.quality_source || 'Model quality', data: qualityValues, borderColor: '#18f2b2', backgroundColor: 'rgba(24,242,178,.14)' }] },
    options: { scales: { r: { min: 0, max: 100 } } }
  });
  new Chart($('#adminMatrix'), {
    type: 'bar',
    data: { labels: ['REAL', 'FAKE', 'MISLEADING'], datasets: window.adminMetrics.confusion_matrix.map((row, idx) => ({ label: ['REAL', 'FAKE', 'MISLEADING'][idx], data: row })) },
    options: { responsive: true }
  });
}

function initTheme() {
  const button = $('#themeToggle');
  if (!button) return;
  button.addEventListener('click', () => {
    document.body.classList.toggle('light');
    document.documentElement.classList.toggle('dark', !document.body.classList.contains('light'));
  });
}

chartDefaults();
initHeroChart();
initPredictionForm();
loadAnalytics();
initAdminCharts();
initTheme();

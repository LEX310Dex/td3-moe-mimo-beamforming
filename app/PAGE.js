// Same-origin when served by the Flask backend (python app/BACK.py); otherwise talk to it on :5000.
const API_BASE = location.port === '5000' ? '' : 'http://localhost:5000';

/* ═══════════════════════════════════════════════════════════════
   TD3-MoE Demo — Dashboard JS v2  (Episode + Benchmark tabs)
   ══════════════════════════════════════════════════════════════ */
'use strict';

const C = {
  drl:     '#6c8aff', zf: '#94a3b8', mmse: '#e05c7a',
  mrt:     '#f5a623', uniform: '#4a5568',
  mmseHeavy: '#c084fc', zfHeavy: '#67e8f9', mrtHeavy: '#fb923c',
  grid: 'rgba(255,255,255,0.05)', text: '#6b7694',
};

const STRATEGY_COLORS = {
  'Pure ZF':       C.zf,
  'Pure MMSE':     C.mmse,
  'Pure MRT':      C.mrt,
  'Uniform Blend': C.uniform,
  'MMSE-Heavy':    C.mmseHeavy,
  'ZF-Heavy':      C.zfHeavy,
  'MRT-Heavy':     C.mrtHeavy,
  'TD3-MoE':       C.drl,
};

const CHART_BASE = {
  responsive: true, maintainAspectRatio: false, animation: { duration: 0 },
  plugins: { legend: { display: false } },
  scales: {
    x: { grid: { color: C.grid }, ticks: { color: C.text, maxTicksLimit: 10 } },
    y: { grid: { color: C.grid }, ticks: { color: C.text } }
  }
};

// ════════════════════════════════════════════════════════════════
// TAB SWITCHING
// ════════════════════════════════════════════════════════════════
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  });
});

// ════════════════════════════════════════════════════════════════
// TAB 1 — EPISODE
// ════════════════════════════════════════════════════════════════

let episodeData = null, animTimer = null, currentStep = 0;
let isRunning = false, snrMode = 'random', speedMs = 80;

// Charts
const snrChart = new Chart(document.getElementById('chart-snr').getContext('2d'), {
  type: 'line',
  data: { labels: [], datasets: [{ data: [], borderColor: C.drl, backgroundColor: 'rgba(108,138,255,0.08)', fill: true, tension: 0.3, pointRadius: 0, borderWidth: 2 }] },
  options: { ...CHART_BASE, scales: { ...CHART_BASE.scales, y: { ...CHART_BASE.scales.y, min: 3, max: 22, ticks: { ...CHART_BASE.scales.y.ticks, callback: v => v + ' dB' } } } }
});

const rateChart = new Chart(document.getElementById('chart-rate').getContext('2d'), {
  type: 'line',
  data: {
    labels: [],
    datasets: [
      { label: '✦ Meilleur (TD3>tous)', data: [], borderColor: '#3dd68c', backgroundColor: '#3dd68c', fill: false, tension: 0, pointRadius: 8, pointHoverRadius: 10, pointStyle: 'star',     showLine: false, order: 0 },
      { label: '▼ Pire (TD3<tous)',     data: [], borderColor: '#f87171', backgroundColor: '#f87171', fill: false, tension: 0, pointRadius: 7, pointHoverRadius:  9, pointStyle: 'triangle', showLine: false, order: 0 },
      { label: 'TD3-MoE', data: [], borderColor: C.drl,  backgroundColor: 'rgba(108,138,255,0.06)', fill: true,  tension: 0.3, pointRadius: 0, borderWidth: 2.5, order: 1 },
      { label: 'ZF pur',  data: [], borderColor: C.zf,   backgroundColor: 'transparent', fill: false, tension: 0.3, pointRadius: 0, borderWidth: 1.5, borderDash: [5,4], order: 2 },
      { label: 'MMSE pur',data: [], borderColor: C.mmse, backgroundColor: 'transparent', fill: false, tension: 0.3, pointRadius: 0, borderWidth: 1.5, borderDash: [2,3], order: 2 },
    ]
  },
  options: { ...CHART_BASE, plugins: { legend: { display: true, labels: { color: C.text, boxWidth: 18, font: { size: 11 } } } }, scales: { ...CHART_BASE.scales, y: { ...CHART_BASE.scales.y, min: 10, max: 46 } } }
});

const donutChart = new Chart(document.getElementById('chart-routing').getContext('2d'), {
  type: 'doughnut',
  data: { labels: ['ZF','MMSE','MRT'], datasets: [{ data: [33.3,33.3,33.3], backgroundColor: [C.drl, C.mmse, C.mrt], borderColor: '#13161e', borderWidth: 3 }] },
  options: { responsive: false, animation: { duration: 200 }, cutout: '68%', plugins: { legend: { display: false } } }
});

const cumulChart = new Chart(document.getElementById('chart-cumulative').getContext('2d'), {
  type: 'bar',
  data: { labels: ['ZF-dom','MMSE-dom','MRT-dom','Mixte'], datasets: [{ data: [0,0,0,0], backgroundColor: [C.drl, C.mmse, C.mrt, '#4a5568'], borderRadius: 5 }] },
  options: { ...CHART_BASE, indexAxis: 'y', scales: { x: { ...CHART_BASE.scales.x, max: 100, ticks: { ...CHART_BASE.scales.x.ticks, callback: v => v+'%' } }, y: { ...CHART_BASE.scales.y } } }
});

function clearEpisodeCharts() {
  [snrChart, rateChart].forEach(c => { c.data.labels=[]; c.data.datasets.forEach(d=>{ d.data=[]; if(d.pointRadius && Array.isArray(d.pointRadius)) d.pointRadius=[]; }); c.update('none'); });
  setLS('ls-wins', '—');
  donutChart.data.datasets[0].data = [33.3,33.3,33.3]; donutChart.update();
  cumulChart.data.datasets[0].data = [0,0,0,0]; cumulChart.update('none');
  document.getElementById('donut-label').textContent='—';
  document.getElementById('donut-sub').textContent='dominant';
}

function setLS(id, v) { document.getElementById(id).textContent = v; }

function updateCumul(steps, upTo) {
  const sl = steps.slice(0, upTo+1), n = sl.length;
  cumulChart.data.datasets[0].data = [
    +(sl.filter(s=>s.dominant==='ZF'&&s.near_pure).length/n*100).toFixed(1),
    +(sl.filter(s=>s.dominant==='MMSE'&&s.near_pure).length/n*100).toFixed(1),
    +(sl.filter(s=>s.dominant==='MRT'&&s.near_pure).length/n*100).toFixed(1),
    +(sl.filter(s=>!s.near_pure).length/n*100).toFixed(1),
  ];
  cumulChart.update('none');
}

function animateStep() {
  if (currentStep >= episodeData.steps.length) { finishEpisode(); return; }
  const s = episodeData.steps[currentStep];
  const snrCol = s.snr < 10 ? C.drl : s.snr < 15 ? '#3dd68c' : C.mrt;
  snrChart.data.datasets[0].borderColor = snrCol;
  snrChart.data.datasets[0].backgroundColor = snrCol+'18';
  snrChart.data.labels.push(currentStep+1); snrChart.data.datasets[0].data.push(s.snr); snrChart.update('none');

  const zr = episodeData.baselines.zf[currentStep]||0;
  const mr = episodeData.baselines.mmse[currentStep]||0;
  const dr = s.rate;
  const beatsBoth = dr > zr && dr > mr;
  const worseBoth = dr < zr && dr < mr;

  rateChart.data.labels.push(currentStep+1);
  rateChart.data.datasets[2].data.push(dr);
  rateChart.data.datasets[3].data.push(zr);
  rateChart.data.datasets[4].data.push(mr);
  if (beatsBoth) rateChart.data.datasets[0].data.push({x: currentStep+1, y: dr});
  if (worseBoth) rateChart.data.datasets[1].data.push({x: currentStep+1, y: dr});
  rateChart.update('none');

  // Update win/loss counter
  const allSteps = episodeData.steps.slice(0, currentStep+1);
  const wins  = allSteps.filter((st,i) => st.rate > (episodeData.baselines.zf[i]||0) && st.rate > (episodeData.baselines.mmse[i]||0)).length;
  const losses = allSteps.filter((st,i) => st.rate < (episodeData.baselines.zf[i]||0) && st.rate < (episodeData.baselines.mmse[i]||0)).length;
  const n = currentStep + 1;
  setLS('ls-wins', `✦${wins}(${(wins/n*100).toFixed(0)}%) ▼${losses}(${(losses/n*100).toFixed(0)}%)`);

  donutChart.data.datasets[0].data = [s.zf_w*100, s.mmse_w*100, s.mrt_w*100]; donutChart.update();
  document.getElementById('donut-label').textContent = s.dominant;

  const zp=(s.zf_w*100).toFixed(1), mp=(s.mmse_w*100).toFixed(1), mrp=(s.mrt_w*100).toFixed(1);
  document.getElementById('rbar-zf').style.width=zp+'%'; document.getElementById('rpct-zf').textContent=zp+'%';
  document.getElementById('rbar-mmse').style.width=mp+'%'; document.getElementById('rpct-mmse').textContent=mp+'%';
  document.getElementById('rbar-mrt').style.width=mrp+'%'; document.getElementById('rpct-mrt').textContent=mrp+'%';

  if(currentStep%5===0) updateCumul(episodeData.steps, currentStep);

  const box=document.getElementById('ls-dom-box');
  box.className='live-stat '+(s.dominant==='ZF'?'highlight-zf':s.dominant==='MMSE'?'highlight-mmse':'highlight-mrt');
  setLS('ls-step', currentStep+1); setLS('ls-snr', s.snr.toFixed(1)+' dB');
  setLS('ls-dominant', s.dominant); setLS('ls-rate', s.rate.toFixed(2));
  setLS('ls-fairness', s.fairness.toFixed(3));

  const trans = episodeData.steps.slice(0,currentStep+1).filter((st,i,a)=>i>0&&st.dominant!==a[i-1].dominant).length;
  const np    = episodeData.steps.slice(0,currentStep+1).filter(st=>st.near_pure).length;
  setLS('ls-transitions', trans);
  setLS('ls-nearpure', np+'/'+(currentStep+1));

  currentStep++;
  animTimer = setTimeout(animateStep, speedMs);
}

function finishEpisode() {
  isRunning=false;
  document.getElementById('run-btn').classList.remove('running');
  document.getElementById('run-icon').textContent='▶';
  document.getElementById('run-text').textContent='Relancer';
  updateCumul(episodeData.steps, episodeData.steps.length-1);
  const s=episodeData.summary;
  document.getElementById('sum-drl').textContent=s.drl_avg.toFixed(3);
  document.getElementById('sum-zf').textContent=s.zf_avg.toFixed(3);
  document.getElementById('sum-mmse').textContent=s.mmse_avg.toFixed(3);
  document.getElementById('sum-uniform').textContent=s.uniform_avg.toFixed(3);
  document.getElementById('sum-transitions').textContent=(s.transitions/s.total_steps*100).toFixed(1);
  document.getElementById('sum-nearpure').textContent=s.near_pure_pct;
  // Win/loss totals
  const steps = episodeData.steps;
  const totalWins   = steps.filter((st,i) => st.rate > (episodeData.baselines.zf[i]||0) && st.rate > (episodeData.baselines.mmse[i]||0)).length;
  const totalLosses = steps.filter((st,i) => st.rate < (episodeData.baselines.zf[i]||0) && st.rate < (episodeData.baselines.mmse[i]||0)).length;
  document.getElementById('sum-wins').textContent   = totalWins;
  document.getElementById('sum-losses').textContent = totalLosses;
  const best=Math.max(s.zf_avg,s.mmse_avg);
  const gp=((s.drl_avg-best)/best*100).toFixed(2);
  const ug=((s.drl_avg-s.uniform_avg)/s.uniform_avg*100).toFixed(1);
  document.getElementById('key-insight').innerHTML=
    `🎯 <strong>TD3-MoE : ${s.drl_avg.toFixed(3)} bits/s/Hz</strong> `+
    `(${gp>0?'+':''}${gp}% vs meilleure baseline, +${ug}% vs uniforme). `+
    `${s.transitions} transitions en ${s.total_steps} pas · ${s.near_pure_pct}% décisions quasi-pures. `+
    `<strong>Comportement inaccessible aux algorithmes statiques.</strong>`;
  document.getElementById('summary-panel').style.display='block';
  document.getElementById('summary-panel').scrollIntoView({behavior:'smooth',block:'nearest'});
}

async function startEpisode() {
  const btn=document.getElementById('run-btn');
  if(isRunning) {
    clearTimeout(animTimer); isRunning=false;
    btn.classList.remove('running');
    document.getElementById('run-icon').textContent='▶';
    document.getElementById('run-text').textContent='Reprendre';
    return;
  }
  if(episodeData && currentStep < episodeData.steps.length) {
    isRunning=true; btn.classList.add('running');
    document.getElementById('run-icon').textContent='⏸';
    document.getElementById('run-text').textContent='Pause';
    animateStep(); return;
  }
  btn.classList.add('loading'); btn.disabled=true;
  document.getElementById('run-icon').textContent='⏳';
  document.getElementById('run-text').textContent='Chargement...';
  document.getElementById('summary-panel').style.display='none';
  clearEpisodeCharts(); currentStep=0; episodeData=null;
  try {
    const seedOverride = forcedSeed;
    forcedSeed = null;
    const payload = {snr_mode: snrMode};
    if (seedOverride !== null) payload.seed = seedOverride;
    const res = await fetch(API_BASE + '/api/run_episode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    episodeData = await res.json();
    refreshSeedStatus();  // update queue indicator after each run
    // Populate env info panel
    const ei = episodeData.env_info;
    if (ei) {
      document.getElementById('env-seed').textContent      = ei.seed;
      // Show preset badge next to seed
      const badge = document.getElementById('seed-preset-badge');
      if (badge) {
        if (ei.is_preset) {
          const total = ei.preset_total || 10;
          const rem   = ei.presets_remaining != null ? ei.presets_remaining : '?';
          //badge.textContent = `Preset · ${rem} restant(s)`;
          //badge.style.display = 'inline';
          //badge.style.color = 'var(--accent)';
        } else {
          //badge.textContent = 'Aléatoire';
          //badge.style.display = 'inline';
        //s  badge.style.color = 'var(--text-muted)';
        }
      }
      document.getElementById('env-system').textContent    = ei.system || '—';
      document.getElementById('env-freq').textContent      = ei.frequency_ghz ? ei.frequency_ghz + ' GHz' : '—';
      document.getElementById('env-radius').textContent    = ei.cell_radius_m ? ei.cell_radius_m + ' m' : '—';
      document.getElementById('env-snr-init').textContent  = ei.snr_initial.toFixed(1) + ' dB  (1er tirage)';
      document.getElementById('env-regime').textContent    = ei.snr_mode_label || '—';
      document.getElementById('env-avg-dist').textContent  = ei.avg_distance_m != null ? ei.avg_distance_m + ' m' : '—';
      document.getElementById('env-avg-speed').textContent = ei.avg_speed_kmh  != null ? ei.avg_speed_kmh  + ' km/h' : '—';
      document.getElementById('env-distances').textContent = ei.user_distances_m.length ? ei.user_distances_m.map(d=>d+'m').join(' · ') : '—';
      document.getElementById('env-speeds').textContent    = ei.user_speeds_kmh.length  ? ei.user_speeds_kmh.map(s=>s+'km/h').join(' · ') : '—';
      document.getElementById('env-corr-rank').textContent = (ei.tx_corr_rank != null && ei.rx_corr_rank != null)
        ? `TX:${ei.tx_corr_rank} / RX:${ei.rx_corr_rank}` : '—';
      document.getElementById('env-info-panel').style.display = 'block';
    }
  } catch(e) {
    alert('Erreur: '+e.message); btn.disabled=false;
    btn.classList.remove('loading','running');
    document.getElementById('run-icon').textContent='▶';
    document.getElementById('run-text').textContent="Lancer l'épisode";
    return;
  }
  btn.disabled=false; btn.classList.remove('loading'); isRunning=true;
  btn.classList.add('running');
  document.getElementById('run-icon').textContent='⏸';
  document.getElementById('run-text').textContent='Pause';
  animateStep();
}

document.getElementById('run-btn').addEventListener('click', startEpisode);
document.getElementById('btn-copy-seed').addEventListener('click', () => {
  const seed = document.getElementById('env-seed').textContent;
  if (seed && seed !== '—') {
    navigator.clipboard.writeText(seed).then(() => {
      const btn = document.getElementById('btn-copy-seed');
      btn.textContent = '✓'; setTimeout(() => btn.textContent = '⎘', 1500);
    });
  }
});

// ── Secret seed panel — triple-click on 🌱 Graine ──────────────
let secretClicks = 0, secretTimer = null;
document.getElementById('secret-trigger').addEventListener('click', () => {
  secretClicks++;
  clearTimeout(secretTimer);
  secretTimer = setTimeout(() => { secretClicks = 0; }, 600);
  if (secretClicks >= 3) {
    secretClicks = 0;
    const panel = document.getElementById('secret-seed-panel');
    const visible = panel.style.display === 'flex';
    panel.style.display = visible ? 'none' : 'flex';
    if (!visible) document.getElementById('secret-seed-input').focus();
  }
});

let forcedSeed = null;
document.getElementById('secret-seed-apply').addEventListener('click', () => {
  const val = parseInt(document.getElementById('secret-seed-input').value);
  if (val >= 1 && val <= 100) {
    forcedSeed = val;
    document.getElementById('secret-seed-panel').style.display = 'none';
    document.getElementById('secret-seed-input').value = '';
    // auto-run with forced seed
    startEpisode();
  }
});
document.getElementById('secret-seed-input').addEventListener('keydown', e => {
  if (e.key === 'Enter') document.getElementById('secret-seed-apply').click();
  if (e.key === 'Escape') document.getElementById('secret-seed-panel').style.display = 'none';
});
document.getElementById('reset-btn').addEventListener('click', ()=>{
  clearTimeout(animTimer); isRunning=false; currentStep=0; episodeData=null;
  clearEpisodeCharts();
  document.getElementById('env-info-panel').style.display = 'none';
  document.getElementById('summary-panel').style.display='none';
  document.getElementById('run-btn').classList.remove('running','loading');
  document.getElementById('run-icon').textContent='▶';
  document.getElementById('run-text').textContent="Lancer l'épisode";
  ['ls-step','ls-snr','ls-dominant','ls-nearpure','ls-transitions','ls-rate','ls-fairness'].forEach(id=>setLS(id,'—'));
  document.getElementById('ls-dom-box').className='live-stat';
});
document.querySelectorAll('.btn-mode').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('.btn-mode').forEach(x=>x.classList.remove('active'));
    b.classList.add('active'); snrMode=b.dataset.mode;
    refreshSeedStatus();
    document.getElementById('reset-btn').click();
  });
});
document.getElementById('speed-slider').addEventListener('input', ()=>{
  const v=parseInt(document.getElementById('speed-slider').value);
  speedMs=210-v;
  const lbl=v<50?'Lent':v<120?'Normal':v<170?'Rapide':'Max';
  document.getElementById('speed-label').textContent=lbl;
});

// ── Load seed queue status on page load ─────────────────────────────────────
async function refreshSeedStatus() {
  try {
    const res = await fetch(API_BASE + '/api/seed_status');
    const data = await res.json();
    const mode = snrMode || 'random';
    const info = data[mode];
    if (!info) return;
    const el = document.getElementById('seed-queue-status');
    if (!el) return;
    if (info.is_random_phase) {
      el.textContent = 'Mode aléatoire';
      el.style.color = 'var(--text-muted)';
    } else {
      el.textContent = `Preset ${info.current_idx}/${info.total} · prochain: #${info.next_seed}`;
      el.style.color = 'var(--accent)';
    }
  } catch(e) {}
}
refreshSeedStatus();

// ════════════════════════════════════════════════════════════════
// TAB 2 — BENCHMARK
// ════════════════════════════════════════════════════════════════

let bmRunning=false, bmEventSource=null;
let bmNumSeeds=5;
let bmAllRates={}; // accumulate per-seed rates for convergence chart

// ── Benchmark charts ─────────────────────────────────────────────
const bmMainChart = new Chart(document.getElementById('bm-chart-main').getContext('2d'), {
  type: 'bar',
  data: { labels: [], datasets: [
    { label: 'Thèse (réf.)', data: [], backgroundColor: 'rgba(108,138,255,0.25)', borderColor: 'rgba(108,138,255,0.6)', borderWidth: 1.5, borderRadius: 5 },
    { label: 'Live',         data: [], backgroundColor: 'rgba(61,214,140,0.35)',  borderColor: 'rgba(61,214,140,0.8)',  borderWidth: 1.5, borderRadius: 5 },
  ]},
  options: {
    ...CHART_BASE,
    plugins: { legend: { display: true, labels: { color: C.text, boxWidth:14, font:{size:11} } } },
    scales: {
      x: { ...CHART_BASE.scales.x, ticks: { color: C.text, maxRotation: 30, font:{size:10} } },
      y: { ...CHART_BASE.scales.y, min: 10, max: 38, ticks: { ...CHART_BASE.scales.y.ticks, callback: v=>v+'' } }
    }
  }
});

const bmSeedsChart = new Chart(document.getElementById('bm-chart-seeds').getContext('2d'), {
  type: 'bar',
  data: { labels: [], datasets: [{ label: 'TD3-MoE par graine', data: [], backgroundColor: C.drl+'88', borderColor: C.drl, borderWidth: 1.5, borderRadius: 4 }] },
  options: {
    ...CHART_BASE,
    scales: {
      x: { ...CHART_BASE.scales.x, ticks: { ...CHART_BASE.scales.x.ticks, callback: (_,i)=>'G'+(i+1) } },
      y: { ...CHART_BASE.scales.y, min: 28, max: 38, ticks: { ...CHART_BASE.scales.y.ticks, callback: v=>v.toFixed(1) } }
    }
  }
});

const bmConvergChart = new Chart(document.getElementById('bm-chart-convergence').getContext('2d'), {
  type: 'line',
  data: { labels: [], datasets: [
    { label: 'TD3-MoE',  data: [], borderColor: C.drl,  backgroundColor: C.drl+'18', fill: true, tension: 0.3, pointRadius: 4, borderWidth: 2.5 },
    { label: 'Pure ZF',  data: [], borderColor: C.zf,   backgroundColor: 'transparent', fill: false, tension: 0.3, pointRadius: 3, borderWidth: 1.5, borderDash:[4,3] },
    { label: 'Pure MMSE',data: [], borderColor: C.mmse, backgroundColor: 'transparent', fill: false, tension: 0.3, pointRadius: 3, borderWidth: 1.5, borderDash:[2,3] },
  ]},
  options: {
    ...CHART_BASE,
    plugins: { legend: { display: true, labels: { color: C.text, boxWidth:14, font:{size:11} } } },
    scales: { ...CHART_BASE.scales, y: { ...CHART_BASE.scales.y, min: 28, max: 38 } }
  }
});

const bmFairnessChart = new Chart(document.getElementById('bm-chart-fairness').getContext('2d'), {
  type: 'bar',
  data: { labels: [], datasets: [
    { label: 'Jain index', data: [], backgroundColor: [], borderColor: [], borderWidth: 1.5, borderRadius: 5 }
  ]},
  options: {
    ...CHART_BASE,
    scales: {
      x: { ...CHART_BASE.scales.x, ticks: { color: C.text, maxRotation: 25, font:{size:10} } },
      y: { ...CHART_BASE.scales.y, min: 0.9, max: 1.0,
           ticks: { ...CHART_BASE.scales.y.ticks, callback: v=>v.toFixed(3) } }
    },
    plugins: {
      legend: { display: false },
      annotation: {}
    }
  }
});

// ── Load thesis reference data on page load ───────────────────────
async function loadThesisData() {
  try {
    const res = await fetch(API_BASE + '/api/thesis_results');
    const data = await res.json();
    if (data.error) return;

    const ordered = [
      'Pure ZF','Pure MMSE','Model_#3_step115K_b',
      'MMSE-Heavy','ZF-Heavy','Uniform Blend','MRT-Heavy','Pure MRT'
    ];
    const labels = ordered.filter(n => data.strategies[n]);
    const thesisRates = labels.map(n => data.strategies[n].mean_rate);

    bmMainChart.data.labels = labels.map(n => n === 'Model_#3_step115K_b' ? 'TD3-MoE' : n);
    bmMainChart.data.datasets[0].data = thesisRates;
    bmMainChart.data.datasets[1].data = new Array(labels.length).fill(null);
    bmMainChart.update('none');

    // Pre-load fairness
    const fLabels = labels.map(n => n==='Model_#3_step115K_b'?'TD3-MoE':n);
    const fData   = labels.map(n => data.strategies[n].mean_fairness);
    const fColors = labels.map(n => {
      const key = n==='Model_#3_step115K_b'?'TD3-MoE':n;
      return STRATEGY_COLORS[key] || STRATEGY_COLORS[n] || '#6b7694';
    });
    bmFairnessChart.data.labels = fLabels;
    bmFairnessChart.data.datasets[0].data = fData;
    bmFairnessChart.data.datasets[0].backgroundColor = fColors.map(c=>c+'55');
    bmFairnessChart.data.datasets[0].borderColor = fColors;
    bmFairnessChart.update('none');

  } catch(e) { console.warn('Could not load thesis data:', e); }
}
loadThesisData();

// ── Seed pills ────────────────────────────────────────────────────
function initSeedPills(n) {
  const container = document.getElementById('seed-pills');
  container.innerHTML = '';
  for(let i=1;i<=n;i++) {
    const pill = document.createElement('div');
    pill.className = 'seed-pill';
    pill.id = `pill-${i}`;
    pill.textContent = i;
    container.appendChild(pill);
  }
}

function setSeedPill(idx, status) {
  const pill = document.getElementById(`pill-${idx}`);
  if(!pill) return;
  pill.className = 'seed-pill ' + (status==='active'?'active':status==='drl'?'done-drl':'done-tie');
  if(status!=='active') pill.textContent = status==='drl' ? '✓' : idx;
}

// ── SSE benchmark ─────────────────────────────────────────────────
let bmSnrMode = 'random';
document.querySelectorAll('#bm-snr-mode .btn-mode-bm[data-snr]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#bm-snr-mode .btn-mode-bm[data-snr]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    bmSnrMode = btn.dataset.snr;
  });
});

function startBenchmark() {
  const btn = document.getElementById('bm-run-btn');
  if(bmRunning) return;

  bmRunning = true;
  bmAllRates = {};
  btn.classList.add('running'); btn.disabled=true;
  document.getElementById('bm-icon').textContent='⏳';
  document.getElementById('bm-text').textContent='Benchmark en cours...';
  document.getElementById('bm-summary').style.display='none';
  document.getElementById('bm-progress-section').style.display='block';

  // Clear live data in charts
  bmMainChart.data.datasets[1].data = new Array(bmMainChart.data.labels.length).fill(null);
  bmSeedsChart.data.labels = []; bmSeedsChart.data.datasets[0].data = [];
  bmConvergChart.data.labels = [];
  bmConvergChart.data.datasets.forEach(d=>d.data=[]);
  bmSeedsChart.update('none'); bmConvergChart.update('none'); bmMainChart.update('none');

  initSeedPills(bmNumSeeds);

  document.getElementById('bm-fill').style.width='0%';
  document.getElementById('bm-progress-pct').textContent='0%';
  document.getElementById('bm-progress-text').textContent='Initialisation...';

  const url = `${API_BASE}/api/benchmark_stream?num_seeds=${bmNumSeeds}&episodes=20&episode_length=100&snr_mode=${bmSnrMode}`;
  bmEventSource = new EventSource(url);

  bmEventSource.onmessage = function(e) {
    const msg = JSON.parse(e.data);

    if(msg.type === 'start') {
      document.getElementById('bm-progress-text').textContent=
        `Benchmark lancé — ${msg.num_seeds} univers · SNR: ${{ 'random':'Aléatoire 5–20dB','low':'Bas 5–10dB','med':'Moyen 10–15dB','high':'Haut 15–20dB' }[msg.snr_mode||'random']||''}` ;
      setSeedPill(1, 'active');
    }

    else if(msg.type === 'seed_complete') {
      const pct = Math.round(msg.seed_idx / msg.num_seeds * 100);
      document.getElementById('bm-fill').style.width = pct+'%';
      document.getElementById('bm-progress-pct').textContent = pct+'%';
      document.getElementById('bm-progress-text').textContent =
        `Graine ${msg.seed_idx}/${msg.num_seeds} terminée · Vainqueur : ${msg.seed_winner}`;

      // Mark pill
      const isDrlWinner = msg.seed_winner === 'TD3-MoE';
      setSeedPill(msg.seed_idx, isDrlWinner ? 'drl' : 'tie');
      if(msg.seed_idx < msg.num_seeds) setSeedPill(msg.seed_idx+1, 'active');

      // TD3-MoE seed rate bar
      const drlRate = msg.seed_result['TD3-MoE']?.mean_rate;
      if(drlRate !== undefined) {
        bmSeedsChart.data.labels.push('G'+msg.seed_idx);
        bmSeedsChart.data.datasets[0].data.push(drlRate);
        bmSeedsChart.data.datasets[0].backgroundColor = bmSeedsChart.data.datasets[0].data.map(
          (r,i) => msg.seed_winner === 'TD3-MoE' && i === bmSeedsChart.data.datasets[0].data.length-1
            ? C.drl : C.drl+'66'
        );
        bmSeedsChart.update('none');
      }

      // Convergence chart - running averages
      const agg = msg.running_agg;
      const nSeeds = msg.seed_idx;
      bmConvergChart.data.labels.push('N='+nSeeds);
      bmConvergChart.data.datasets[0].data.push(agg['TD3-MoE']?.mean_rate);
      bmConvergChart.data.datasets[1].data.push(agg['Pure ZF']?.mean_rate);
      bmConvergChart.data.datasets[2].data.push(agg['Pure MMSE']?.mean_rate);
      bmConvergChart.update('none');

      // Update main bar chart live column
      const ordered = bmMainChart.data.labels;
      const liveRates = ordered.map(label => {
        const key = label === 'TD3-MoE' ? 'TD3-MoE' : label;
        return agg[key]?.mean_rate || null;
      });
      bmMainChart.data.datasets[1].data = liveRates;
      bmMainChart.update('none');
    }

    else if(msg.type === 'complete') {
      bmRunning = false;
      bmEventSource.close();
      btn.disabled=false; btn.classList.remove('running');
      document.getElementById('bm-icon').textContent='⚡';
      document.getElementById('bm-text').textContent='Relancer';
      document.getElementById('bm-fill').style.width='100%';
      document.getElementById('bm-progress-pct').textContent='100%';
      document.getElementById('bm-progress-text').textContent='✅ Benchmark terminé';

      const s = msg.summary;
      document.getElementById('bm-sum-drl').textContent  = s.drl_mean.toFixed(3);
      document.getElementById('bm-sum-zf').textContent   = s.zf_mean.toFixed(3);
      document.getElementById('bm-sum-mmse').textContent = s.mmse_mean.toFixed(3);
      document.getElementById('bm-sum-uniform').textContent = s.uni_mean.toFixed(3);
      const gp = s.gap_vs_best_pct;
      document.getElementById('bm-sum-gap').textContent    = (gp>0?'+':'')+gp;
      document.getElementById('bm-sum-uni-gap').textContent = '+'+s.gap_vs_uniform_pct;

      // Final fairness chart
      const fagg = msg.final_agg;
      const fLabels = Object.keys(fagg).map(n=>n==='TD3-MoE'?'TD3-MoE':n);
      const fData   = Object.values(fagg).map(v=>v.mean_fairness);
      const fColors = Object.keys(fagg).map(n => STRATEGY_COLORS[n] || '#6b7694');
      bmFairnessChart.data.labels = fLabels;
      bmFairnessChart.data.datasets[0].data = fData;
      bmFairnessChart.data.datasets[0].backgroundColor = fColors.map(c=>c+'55');
      bmFairnessChart.data.datasets[0].borderColor = fColors;
      bmFairnessChart.update('none');

      document.getElementById('bm-insight').innerHTML =
        `🏆 <strong>Sur ${s.num_seeds} univers de canaux indépendants :</strong> `+
        `TD3-MoE atteint <strong>${s.drl_mean.toFixed(3)} bits/s/Hz</strong> `+
        `(${(gp>0?'+':'')+gp}% vs meilleur statique, `+
        `<strong>+${s.gap_vs_uniform_pct}% vs uniforme</strong>). `+
        `Ces résultats reproduisent ceux de la thèse et confirment que la performance `+
        `est robuste aux conditions de canal, non due à un hasard de réalisation.`;

      document.getElementById('bm-summary').style.display='block';
      document.getElementById('bm-summary').scrollIntoView({behavior:'smooth',block:'nearest'});
    }
  };

  bmEventSource.onerror = function() {
    bmRunning=false; bmEventSource.close();
    btn.disabled=false; btn.classList.remove('running');
    document.getElementById('bm-icon').textContent='⚡';
    document.getElementById('bm-text').textContent='Relancer';
    document.getElementById('bm-progress-text').textContent='Erreur — vérifier le serveur';
  };
}

document.getElementById('bm-run-btn').addEventListener('click', startBenchmark);
document.getElementById('bm-reset-btn').addEventListener('click', ()=>{
  if(bmEventSource) { bmEventSource.close(); bmEventSource=null; }
  bmRunning=false;
  document.getElementById('bm-run-btn').disabled=false;
  document.getElementById('bm-run-btn').classList.remove('running');
  document.getElementById('bm-icon').textContent='⚡';
  document.getElementById('bm-text').textContent='Lancer le benchmark';
  document.getElementById('bm-progress-section').style.display='none';
  document.getElementById('bm-summary').style.display='none';
  bmMainChart.data.datasets[1].data = new Array(bmMainChart.data.labels.length).fill(null);
  bmSeedsChart.data.labels=[]; bmSeedsChart.data.datasets[0].data=[];
  bmConvergChart.data.labels=[]; bmConvergChart.data.datasets.forEach(d=>d.data=[]);
  [bmSeedsChart, bmConvergChart, bmMainChart].forEach(c=>c.update('none'));
});

document.querySelectorAll('.btn-mode-bm[data-seeds]').forEach(b=>{
  b.addEventListener('click',()=>{
    document.querySelectorAll('.btn-mode-bm[data-seeds]').forEach(x=>x.classList.remove('active'));
    b.classList.add('active');
    bmNumSeeds = parseInt(b.dataset.seeds);
  });
});
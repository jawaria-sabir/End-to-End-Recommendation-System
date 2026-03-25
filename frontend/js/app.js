/**
 * app.js  –  CineRec frontend
 * Pure vanilla JS, no dependencies.
 */
(function () {
"use strict";

const API = "";

// ── State ──────────────────────────────────────────────────────────────────
let token = localStorage.getItem("cr_tok") || "";
let user  = localStorage.getItem("cr_usr") || "";
let allItems     = [];
let allUsers     = [];
let currentUser  = null;
let currentModel = "hybrid";
let compareUser  = null;

// ── Boot ───────────────────────────────────────────────────────────────────
window.addEventListener("DOMContentLoaded", () => {
  bindLogin(); // Added this to ensure the button works on load
  animateBoot();
});

function animateBoot() {
  const fill = $("bb-fill");
  const msg  = $("boot-msg");
  const steps = [
    [0,   "Initialising…"],
    [20,  "Loading item catalogue…"],
    [45,  "Checking model state…"],
    [70,  "Connecting to backend…"],
    [95,  "Ready"],
  ];
  let idx = 0;
  const tick = setInterval(() => {
    if (idx >= steps.length) { clearInterval(tick); return; }
    fill.style.width = steps[idx][0] + "%";
    msg.textContent  = steps[idx][1];
    idx++;
  }, 350);

  setTimeout(() => {
    $("boot").style.opacity = "0";
    setTimeout(() => {
      $("boot").classList.add("hidden");
      if (!token) showModal("modal-login");
      else         initApp();
    }, 600);
  }, 2400);
}

let _appInited = false;
async function initApp() {
  $("app").classList.remove("hidden");
  $("modal-login").classList.add("hidden");

  if (!_appInited) {
    _appInited = true;
    bindNav();
    bindLogin();
    bindSearch();
    bindDomain();
  }

  // Poll until model is ready
  await waitForModel();

  // Load global data
  try {
    const iu = await api("/api/items");
    allItems = iu.items || [];
    const uu = await api("/api/users");
    allUsers = uu.users || [];
    populateUserSelects();
  } catch(e) { console.error("Data load:", e); }

  // Initial views
  loadTrending();
  loadCatalog();
  loadAnalytics();
}

async function waitForModel() {
  let attempts = 0;
  while (true) {
    try {
      const s = await api("/api/status");
      if (s.status === "ready" || s.trained) {
        $("training-overlay").classList.add("hidden");
        updateModelBadge(s);
        return s;
      }
      if (s.status === "error") {
        $("training-overlay").classList.add("hidden");
        toast("Model training failed", "err");
        return;
      }
      // Show training overlay
      $("training-overlay").classList.remove("hidden");
      const logEl = $("to-log");
      logEl.innerHTML = (s.log || []).map(l =>
        `<div class="tl-line${l.startsWith("✅")?" done":""}">${esc(l)}</div>`
      ).join("");
      logEl.scrollTop = logEl.scrollHeight;
      attempts = 0;
    } catch(e) {
      attempts++;
      console.warn("Status poll failed:", e.message);
      if (attempts > 10) {
        $("training-overlay").classList.add("hidden");
        toast("Cannot reach server. Is backend running?", "err");
        return;
      }
    }
    await sleep(1800);
  }
}

function updateModelBadge(s) {
  const m = s.metrics || {};
  const dot = $("sf-dot"); const lbl = $("sf-lbl");
  dot.className = "sf-dot on";
  lbl.textContent = `Trained · RMSE ${m.rmse || "—"}`;
}

// ── Auth ───────────────────────────────────────────────────────────────────
function bindLogin() {
  $("li-btn").addEventListener("click", doLogin);
  [$("li-u"), $("li-p")].forEach(el => el.addEventListener("keydown", e => e.key === "Enter" && doLogin()));
  $("logout-btn").addEventListener("click", doLogout);
}

async function doLogin() {
  const u = $("li-u").value.trim(), p = $("li-p").value;
  if (!u || !p) { toast("Enter credentials", "err"); return; }
  $("li-btn").textContent = "Signing in…";
  try {
    const r = await api("/api/auth/login", "POST", {username: u, password: p});
    token = r.token; user = u;
    localStorage.setItem("cr_tok", token);
    localStorage.setItem("cr_usr", user);
    hideModal("modal-login");
    initApp();
    toast(`Welcome, ${u}`, "ok");
  } catch(e) {
    toast(e.message || "Login failed", "err");
  } finally {
    $("li-btn").textContent = "Sign In →";
  }
}

function doLogout() {
  token = ""; user = "";
  localStorage.removeItem("cr_tok"); localStorage.removeItem("cr_usr");
  $("app").classList.add("hidden");
  showModal("modal-login");
}

// ── Navigation ─────────────────────────────────────────────────────────────
function bindNav() {
  document.querySelectorAll(".sn").forEach(btn => {
    btn.addEventListener("click", () => showView(btn.dataset.view));
  });
}

function showView(name) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".sn").forEach(b => b.classList.toggle("active", b.dataset.view === name));
  const el = $("view-" + name);
  if (el) el.classList.add("active");

  if (name === "recommend" && allUsers.length) loadRecs();
  if (name === "compare"   && allUsers.length) loadCompare();
}

// ── Search ─────────────────────────────────────────────────────────────────
function bindSearch() {
  let timer;
  $("search-box").addEventListener("input", e => {
    clearTimeout(timer);
    const q = e.target.value.trim();
    if (!q) { $("search-results").classList.add("hidden"); return; }
    timer = setTimeout(() => doSearch(q), 300);
  });
}

async function doSearch(q) {
  try {
    const r = await api("/api/items?q=" + encodeURIComponent(q));
    $("search-ttl").textContent = `"${q}" — ${r.items.length} results`;
    $("search-grid").innerHTML = r.items.map(renderCard).join("");
    $("search-results").classList.remove("hidden");
    bindCardClicks($("search-grid"));
  } catch {}
}

// ── Trending & hero ────────────────────────────────────────────────────────
async function loadTrending() {
  try {
    const r = await api("/api/trending?n=16");
    const items = r.trending;

    // Hero strip (top 5)
    $("hero-row").innerHTML = items.slice(0, 5).map(it => `
      <div class="hero-card" data-id="${it.item_id}">
        <div class="hero-card-bg"></div>
        <div class="hero-emoji">${it.emoji}</div>
        <div class="hero-info">
          <div class="hero-title">${esc(it.title)}</div>
          <div class="hero-year">${it.year} · ★ ${it.avg_rating}</div>
        </div>
      </div>
    `).join("");

    // Main grid
    $("trending-grid").innerHTML = items.map(renderCard).join("");
    bindCardClicks($("trending-grid"));
    document.querySelectorAll(".hero-card").forEach(c =>
      c.addEventListener("click", () => openDrawer(parseInt(c.dataset.id)))
    );
  } catch(e) { toast("Failed to load trending", "err"); }
}

// ── Recommendations ────────────────────────────────────────────────────────
function bindDomain() {
  // User select
  $("rec-user").addEventListener("change", () => {
    currentUser = parseInt($("rec-user").value);
    loadRecs();
  });
  $("cmp-user").addEventListener("change", () => {
    compareUser = parseInt($("cmp-user").value);
    loadCompare();
  });

  // Model tabs
  document.querySelectorAll(".mt").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".mt").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentModel = btn.dataset.model;
      $("rec-badge").textContent = currentModel.toUpperCase();
      loadRecs();
    });
  });

  // Retrain
  $("retrain-btn").addEventListener("click", async () => {
    try {
      await api("/api/train", "POST", null, true);
      toast("Retraining started…", "inf");
      $("training-overlay").classList.remove("hidden");
      await waitForModel();
      loadAnalytics();
    } catch(e) { toast(e.message, "err"); }
  });

  // Catalog filters
  let catTimer;
  $("cat-search").addEventListener("input", () => { clearTimeout(catTimer); catTimer = setTimeout(filterCatalog, 200); });
  $("cat-genre").addEventListener("change", filterCatalog);
}

function populateUserSelects() {
  ["rec-user", "cmp-user"].forEach(selId => {
    const sel = $(selId);
    sel.innerHTML = allUsers.slice(0, 100).map(u =>
      `<option value="${u}">User ${u}</option>`
    ).join("");
  });
  currentUser = allUsers[0] || 1;
  compareUser = allUsers[0] || 1;
}

async function loadRecs() {
  if (!currentUser) return;
  const grid = $("rec-grid");
  grid.innerHTML = '<p class="empty">Loading…</p>';

  // Load profile
  try {
    const p = await api(`/api/users/${currentUser}`);
    if (p.exists) {
      const card = $("profile-card");
      const topFive = (p.top_rated || []).slice(0, 5);
      card.className = "profile-card";
      card.innerHTML = `
        <div class="pc-av">${String(currentUser).slice(-2)}</div>
        <div>
          <div class="pc-name">User ${currentUser}</div>
          <div class="pc-meta">${p.n_rated} ratings · avg ★${p.avg_rating}</div>
        </div>
        <div class="pc-hist">
          ${topFive.map(r => `<span class="ph-chip top">${r.emoji} ${esc(r.title.slice(0,16))}</span>`).join("")}
        </div>`;
    }
  } catch {}

  try {
    const r = await api(`/api/recommend/${currentUser}?model=${currentModel}&n=12`);
    grid.innerHTML = r.recommendations.map(renderCard).join("");
    bindCardClicks(grid);
  } catch(e) {
    grid.innerHTML = `<p class="empty">${e.message}</p>`;
  }
}

// ── Catalog ────────────────────────────────────────────────────────────────
function loadCatalog() {
  // Populate genre filter
  const genres = new Set();
  allItems.forEach(it => String(it.genres).split("|").forEach(g => genres.add(g.trim())));
  $("cat-genre").innerHTML = '<option value="">All Genres</option>' +
    [...genres].sort().map(g => `<option value="${g}">${g}</option>`).join("");
  filterCatalog();
}

function filterCatalog() {
  const q  = ($("cat-search").value || "").toLowerCase();
  const g  = $("cat-genre").value;
  const filtered = allItems.filter(it => {
    const titleMatch = !q || it.title.toLowerCase().includes(q);
    const genreMatch = !g || String(it.genres).includes(g);
    return titleMatch && genreMatch;
  });
  $("catalog-list").innerHTML = filtered.map(it => `
    <div class="cl-row" data-id="${it.item_id}">
      <div class="cl-emoji">${it.emoji}</div>
      <div class="cl-info">
        <div class="cl-title">${esc(it.title)}</div>
        <div class="cl-meta">${String(it.genres).replace(/\|/g," · ")}</div>
      </div>
      <div class="cl-year">${it.year}</div>
      <div class="cl-rating">★ ${it.avg_rating}</div>
    </div>`).join("") || '<p class="empty">No results</p>';

  $("catalog-list").querySelectorAll(".cl-row").forEach(r =>
    r.addEventListener("click", () => openDrawer(parseInt(r.dataset.id)))
  );
}

// ── Analytics ──────────────────────────────────────────────────────────────
async function loadAnalytics() {
  try {
    const s = await api("/api/status");
    const m = s.metrics || {};
    setText("kv-u",    m.n_users   || "—");
    setText("kv-i",    m.n_items   || "—");
    setText("kv-r",    m.n_ratings ? m.n_ratings.toLocaleString() : "—");
    setText("kv-rmse", m.rmse      || "—");
    setText("kv-als",  m.als_s ? m.als_s + "s" : "—");
    setText("kv-ncf",  m.ncf_s ? m.ncf_s + "s" : "—");

    // Pipeline diagram
    $("pipeline").innerHTML = [
      ["ALS",     "Alternating Least Squares · 40 factors · 18 iters"],
      ["SVD",     "Truncated SVD · 50 components · " + (m.svd_expl ? (m.svd_expl*100).toFixed(1)+"% var explained" : "—")],
      ["NCF",     "NeuMF Neural CF · 32-dim embeddings · Adam · " + (m.ncf_loss ? "loss="+m.ncf_loss : "—")],
      ["Content", "TF-IDF genre vectors · cosine similarity"],
      ["Hybrid",  "35·ALS + 30·SVD + 20·NCF + 15·Content · RMSE=" + (m.rmse || "—")],
    ].map(([n, d]) => `<div class="pl-step"><div class="pl-name">${n}</div><div class="pl-desc">${d}</div></div>`).join("");

    // Training log
    $("tlog").innerHTML = (s.log || []).map(l =>
      `<div class="tl-line${l.startsWith("✅") ? " done" : ""}">${esc(l)}</div>`
    ).join("") || '<div class="tl-line">— No log yet —</div>';
  } catch {}
}

// ── Model Compare ──────────────────────────────────────────────────────────
async function loadCompare() {
  if (!compareUser) return;
  const models = ["als","svd","ncf","content","hybrid"];
  await Promise.all(models.map(async m => {
    const el = $("cmp-" + m);
    el.innerHTML = '<p class="empty" style="padding:12px;font-size:.72rem">…</p>';
    try {
      const r = await api(`/api/recommend/${compareUser}?model=${m}&n=8`);
      el.innerHTML = r.recommendations.map((it, i) => `
        <div class="cmp-item" data-id="${it.item_id}">
          <span class="ci-rank">${i+1}</span>
          <span class="ci-emoji">${it.emoji}</span>
          <span class="ci-title">${esc(it.title)}</span>
          <span class="ci-score">${it.score ? it.score.toFixed(2) : ""}</span>
        </div>`).join("");
      el.querySelectorAll(".cmp-item").forEach(c =>
        c.addEventListener("click", () => openDrawer(parseInt(c.dataset.id)))
      );
    } catch {}
  }));
}

// ── Item detail drawer ─────────────────────────────────────────────────────
async function openDrawer(itemId) {
  const drawer = $("drawer");
  const bg     = $("d-bg");
  drawer.classList.remove("hidden");
  bg.classList.remove("hidden");
  $("d-body").innerHTML = '<p class="empty">Loading…</p>';

  try {
    const d = await api(`/api/items/${itemId}`);
    const similar = d.similar || [];
    $("d-body").innerHTML = `
      <span class="dr-emoji">${d.emoji}</span>
      <h2 class="dr-title">${esc(d.title)}</h2>
      <div class="dr-genres">${String(d.genres).replace(/\|/g," · ")}</div>
      <div class="dr-meta">
        <div class="dr-stat"><span class="dr-sv">${d.year}</span><span class="dr-sl">Year</span></div>
        <div class="dr-stat"><span class="dr-sv">★${d.avg_rating}</span><span class="dr-sl">Rating</span></div>
        <div class="dr-stat"><span class="dr-sv">${d.n_ratings || "—"}</span><span class="dr-sl">Rated by</span></div>
        ${d.mean_rating ? `<div class="dr-stat"><span class="dr-sv">★${d.mean_rating}</span><span class="dr-sl">Avg User</span></div>` : ""}
      </div>
      ${similar.length ? `
        <div class="dr-sec">
          <h4>Similar Movies</h4>
          <div class="dr-sim-list">
            ${similar.map(s => `
              <div class="sim-row" data-id="${s.item_id}">
                <span class="sr-emoji">${s.emoji}</span>
                <span class="sr-title">${esc(s.title)}</span>
                <span class="sr-genre">${String(s.genres).split(" · ")[0]}</span>
              </div>`).join("")}
          </div>
        </div>` : ""}`;

    // Similar click navigates
    $("d-body").querySelectorAll(".sim-row").forEach(r =>
      r.addEventListener("click", () => openDrawer(parseInt(r.dataset.id)))
    );
  } catch(e) {
    $("d-body").innerHTML = `<p class="empty">${e.message}</p>`;
  }

  $("d-close").onclick = closeDrawer;
  bg.onclick            = closeDrawer;
}

function closeDrawer() {
  $("drawer").classList.add("hidden");
  $("d-bg").classList.add("hidden");
}

// ── Card renderer ──────────────────────────────────────────────────────────
function renderCard(it) {
  const score = it.score != null ? it.score : it.avg_rating;
  const cls   = score > 4.5 ? "hi" : "md";
  const nr    = it.n_ratings != null ? `${it.n_ratings} ratings` : "";
  return `<div class="mc" data-id="${it.item_id}">
    <span class="mc-emoji">${it.emoji}</span>
    <div class="mc-title">${esc(it.title)}</div>
    <div class="mc-genres">${String(it.genres).replace(/\|/g," · ")}</div>
    <div class="mc-footer">
      <span class="mc-year">${it.year}</span>
      <span class="mc-nr">${nr}</span>
      <span class="mc-score ${cls}">★ ${parseFloat(score).toFixed(2)}</span>
    </div>
  </div>`;
}

function bindCardClicks(container) {
  container.querySelectorAll(".mc").forEach(c =>
    c.addEventListener("click", () => openDrawer(parseInt(c.dataset.id)))
  );
}

// ── API ────────────────────────────────────────────────────────────────────
async function api(path, method = "GET", body = null, requireAuth = false) {
  const opts = { method, headers: { "Content-Type": "application/json" } };
  if (token) opts.headers["Authorization"] = "Bearer " + token;
  if (body) opts.body = JSON.stringify(body);
  let r;
  try {
    r = await fetch(path, opts);
  } catch(e) {
    throw new Error("Network error – is the server running on port 5000?");
  }
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
  return d;
}

// ── Modals ─────────────────────────────────────────────────────────────────
function showModal(id) { $(id).classList.remove("hidden"); }
function hideModal(id) { $(id).classList.add("hidden"); }

// ── Toast ──────────────────────────────────────────────────────────────────
function toast(msg, type = "inf") {
  const el = document.createElement("div");
  el.className = "toast " + type;
  el.textContent = msg;
  $("toasts").appendChild(el);
  requestAnimationFrame(() => el.classList.add("show"));
  setTimeout(() => { el.classList.remove("show"); setTimeout(() => el.remove(), 400); }, 3500);
}

// ── Helpers ────────────────────────────────────────────────────────────────
const $       = id => document.getElementById(id);
const setText = (id, v) => { const e = $(id); if (e) e.textContent = v; };
const sleep   = ms => new Promise(r => setTimeout(r, ms));
const esc     = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");

}());

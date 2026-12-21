/* Dhawq storefront — vanilla JS, hash routing, RTL. */
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (n, d = 2) => Number(n).toLocaleString("en-US", { maximumFractionDigits: d });
const money = (n) => `${fmt(n)} <small>د.أ</small>`;
const pct = (x) => `${fmt(x * 100, 1)}%`;
const SOURCE_AR = { als: "عوامل كامنة (ALS)", itemknn: "منتجات مترابطة", content: "تشابه المحتوى", popular: "الرائج الآن" };
const MODEL_AR = {
  popular: ["الأكثر رواجاً", "خط الأساس: نفس القائمة للجميع"], content: ["تشابه المحتوى", "تضمينات Gemini للوصف"],
  itemknn: ["تصفية تعاونية (منتج-منتج)", "تشابه جيب التمام"], als: ["عوامل كامنة ALS", "تحليل مصفوفة التفاعلات"],
  hybrid: ["الهجين (ذوق)", "مزج مضبوط على بيانات التحقق"], hybrid_diverse: ["الهجين + تنويع MMR", "ما يُعرض فعلاً للعميل"],
};
const EV_AR = { view: "مشاهدة", cart: "سلة", purchase: "شراء" };

const state = {
  user: Number(localStorage.getItem("dhawq_user")) || null,
  users: [], cats: [], cart: JSON.parse(localStorage.getItem("dhawq_cart") || "[]"),
  recIds: new Set(JSON.parse(sessionStorage.getItem("dhawq_rec") || "[]")), chat: [],
};

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined });
  if (!r.ok) {
    let msg = `خطأ ${r.status}`;
    try { const j = await r.json(); msg = typeof j.detail === "string" ? j.detail : msg; } catch { /* ignore */ }
    throw new Error(msg);
  }
  return r.json();
}
function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg; $("#toasts").append(t);
  setTimeout(() => t.remove(), 2600);
}
const track = (pid, type) => api("/api/events", { method: "POST", body: { user_id: state.user, product_id: pid, type } }).catch(() => {});

/* ---------- users */
async function initUsers() {
  state.users = await api("/api/demo-users");
  const valid = state.user && (state.users.some((u) => u.id === state.user) || state.user >= 100000);
  if (!valid) setUser(state.users[0].id, false);
  renderWho();
}
function setUser(id, rerender = true) {
  state.user = id; localStorage.setItem("dhawq_user", id);
  state.chat = []; renderChat();
  if (rerender) { renderWho(); route(); }
}
async function renderWho() {
  let u = state.users.find((x) => x.id === state.user);
  if (!u) { try { const p = await api(`/api/users/${state.user}`); u = { id: p.id, name: p.name, persona: p.live ? "زائر جديد — يتعلم منك" : p.persona }; } catch { u = { name: "…", persona: "" }; } }
  $("#who-name").textContent = u.name;
  $("#who-persona").textContent = u.persona;
  $("#who-avatar").textContent = u.name.trim()[0] || "؟";
  $("#who-list").innerHTML = state.users.map((x) => `
    <button class="who-item ${x.id === state.user ? "on" : ""}" data-uid="${x.id}" type="button">
      <span class="avatar">${esc(x.name[0])}</span>
      <span><b>${esc(x.name)}</b><small>${esc(x.persona)} · ${esc(x.city)} · ${x.purchases} مشتريات</small></span>
    </button>`).join("");
}
$("#who-btn").addEventListener("click", (e) => { e.stopPropagation(); $("#who-menu").hidden = !$("#who-menu").hidden; });
document.addEventListener("click", (e) => {
  if (!e.target.closest("#who")) $("#who-menu").hidden = true;
  if (!e.target.closest(".reason") && !e.target.closest("#why")) $("#why").hidden = true;
});
$("#who-list").addEventListener("click", (e) => {
  const b = e.target.closest("[data-uid]"); if (!b) return;
  $("#who-menu").hidden = true; setUser(Number(b.dataset.uid));
  toast(`تتصفح الآن كـ ${b.querySelector("b").textContent}`);
});
$("#who-visitor").addEventListener("click", async () => {
  $("#who-menu").hidden = true;
  const v = await api("/api/visitor", { method: "POST" });
  setUser(v.id); toast("زائر جديد بدون سجل — تصفّح منتجين أو ثلاثة وارجع للرئيسية");
  location.hash = "#/";
});

/* ---------- cart */
function saveCart() {
  localStorage.setItem("dhawq_cart", JSON.stringify(state.cart));
  const n = state.cart.reduce((a, b) => a + b.qty, 0);
  $("#cart-count").hidden = !n; $("#cart-count").textContent = n;
}
function addToCart(id) {
  const line = state.cart.find((l) => l.id === id);
  if (line) line.qty += 1; else state.cart.push({ id, qty: 1, from_rec: state.recIds.has(id) });
  saveCart(); track(id, "cart"); toast("أُضيف إلى السلة");
}
function markRec(id) { state.recIds.add(id); sessionStorage.setItem("dhawq_rec", JSON.stringify([...state.recIds])); }

/* ---------- cards */
function card(p, { reason = true, rec = false } = {}) {
  const sale = p.old_price ? `<span class="sale">-${Math.round((1 - p.price / p.old_price) * 100)}%</span>` : "";
  const why = reason && p.reason ? `<button class="reason" type="button" data-why='${esc(JSON.stringify({ mix: p.mix, reason: p.reason, source: p.source }))}'>
      <span>${esc(p.reason)}</span><i>لماذا؟</i></button>` : "";
  return `<article class="card">
    <a href="#/p/${p.id}" ${rec ? `data-rec="${p.id}"` : ""}>
      <div class="img"><img src="/static/img/products/${p.id}.webp" alt="" loading="lazy" onerror="this.style.visibility='hidden'"></div>
    </a>${sale}
    <button class="add" type="button" data-add="${p.id}" title="أضف للسلة" aria-label="أضف ${esc(p.name)} للسلة">
      <svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg></button>
    <div class="body">
      <span class="cat">${esc(p.category_ar)}</span>
      <a class="name" href="#/p/${p.id}" ${rec ? `data-rec="${p.id}"` : ""}>${esc(p.name)}</a>
      ${why}
      <div class="meta"><span class="price num">${money(p.price)}${p.old_price ? `<span class="old">${fmt(p.old_price)}</span>` : ""}</span>
      <span class="stars num">${p.rating}</span></div>
    </div></article>`;
}
document.addEventListener("click", (e) => {
  const add = e.target.closest("[data-add]");
  if (add) { e.preventDefault(); addToCart(Number(add.dataset.add)); return; }
  const rec = e.target.closest("[data-rec]");
  if (rec) markRec(Number(rec.dataset.rec));
  const w = e.target.closest(".reason[data-why]");
  if (w) { e.preventDefault(); showWhy(w, JSON.parse(w.dataset.why)); }
});
function showWhy(el, d) {
  const box = $("#why");
  const rows = Object.entries(d.mix || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `
    <div class="row"><span>${SOURCE_AR[k] || k}</span><div class="bar"><i style="width:${v * 100}%"></i></div><b class="num">${Math.round(v * 100)}%</b></div>`).join("");
  box.innerHTML = `<h4>لماذا هذه التوصية؟</h4><p>${esc(d.reason)}</p>${rows}
    <p style="margin:10px 0 0;font-size:12px">مساهمة كل نموذج في ترتيب هذا المنتج لك.</p>`;
  box.hidden = false;
  const r = el.getBoundingClientRect();
  box.style.top = `${Math.min(r.bottom + 6, innerHeight - box.offsetHeight - 10)}px`;
  box.style.left = `${Math.max(10, Math.min(r.left, innerWidth - 290))}px`;
}

/* ---------- views */
const view = $("#view");
const skeleton = (n = 6) => `<div class="grid">${Array.from({ length: n }, () => '<div class="skeleton" style="height:300px"></div>').join("")}</div>`;

async function renderHome() {
  view.innerHTML = skeleton(8);
  const h = await api(`/api/home?user_id=${state.user}`);
  const u = h.user;
  const tops = u.top_categories.length
    ? u.top_categories.map((c) => `<div class="row"><span>${esc(c.name)}</span><div class="bar"><i style="width:${c.share * 100}%"></i></div><b class="num">${Math.round(c.share * 100)}%</b></div>`).join("")
    : `<p class="empty">لا يوجد سجل بعد. افتح أي منتج يعجبك، وستتشكّل ملامح ذوقك هنا وتتغير التوصيات فوراً.</p>`;
  view.innerHTML = `
    <section class="hero">
      <div class="hello">
        <h1>أهلاً ${esc(u.name.split(" ")[0])} 👋</h1>
        <p>${u.stats.views ? "اخترنا لك هذه الصفحة بناءً على ما شاهدته واشتريته وعلى عملاء ذوقهم قريب من ذوقك." : "هذه صفحة عامة الآن، وكل نقرة منك تعلّم المتجر ذوقك."}</p>
        <div class="tags"><span>${esc(u.persona)}</span><span>${esc(u.city)}</span>${u.stats.purchases ? `<span>${u.stats.purchases} مشتريات</span>` : ""}</div>
      </div>
      <div class="taste"><h3>ملامح ذوقك كما يراها المتجر</h3>${tops}
        <div class="stats"><span><b class="num">${u.stats.views}</b> مشاهدة</span><span><b class="num">${u.stats.purchases}</b> شراء</span><span><b class="num">${fmt(u.stats.spend, 0)}</b> د.أ إنفاق</span></div>
      </div>
    </section>
    ${h.sections.map((s) => `
      <section class="section" id="sec-${s.key}">
        <div class="sec-head"><h2>${esc(s.title)}</h2><p>${esc(s.subtitle)}</p>${s.key === "for_you" ? '<span class="live">تتحدّث مباشرة</span>' : ""}</div>
        <div class="rail">${s.items.map((p) => card(p, { rec: s.key === "for_you" || s.key === "because" })).join("")}</div>
      </section>`).join("")}`;
}

async function renderProduct(id) {
  view.innerHTML = skeleton(4);
  const d = await api(`/api/products/${id}?user_id=${state.user}`);
  const p = d.product;
  track(p.id, "view");
  const stock = p.stock < 10 ? `<span class="stock low">باقي ${p.stock} قطع فقط</span>` : `<span class="stock">متوفر</span>`;
  const together = d.together.slice(0, 2);
  const bundleTotal = p.price + together.reduce((a, t) => a + t.price, 0);
  view.innerHTML = `
    <div class="crumbs"><a href="#/">الرئيسية</a> › <a href="#/c/${p.category}">${esc(p.category_ar)}</a> › ${esc(p.name)}</div>
    <section class="pdp">
      <div class="gal"><img src="/static/img/products/${p.id}.webp" alt="${esc(p.name)}"></div>
      <div>
        <span class="brand">${esc(p.brand || p.category_ar)}</span>
        <h1>${esc(p.name)}</h1>
        <span class="stars num">${p.rating} من 5</span>
        <div class="big-price num">${money(p.price)}${p.old_price ? `<span class="old">${fmt(p.old_price)} د.أ</span>` : ""}</div>
        ${stock}
        <p class="desc">${esc(p.description)}</p>
        <div class="chips">${p.tags.map((t) => `<span class="chip">${esc(t)}</span>`).join("")}
          ${p.occasions.map((t) => `<span class="chip ok">${esc(t)}</span>`).join("")}<span class="chip">لـ ${esc(p.audience)}</span></div>
        <div class="buy-row"><button class="btn" data-add="${p.id}">أضف إلى السلة</button>
          <a class="btn ghost" href="#/cart">إلى السلة</a></div>
      </div>
    </section>
    ${together.length ? `
    <section class="bundle">
      <h3>يُشترى عادةً معه</h3>
      <p class="sub">من سلال العملاء في المتجر: قاعدة ارتباط (lift) تقيس كم مرة أكثر من الصدفة يُشترى المنتجان معاً.</p>
      <div class="bundle-row">
        <div class="mini"><div class="img"><img src="/static/img/products/${p.id}.webp" alt=""></div><span class="n">${esc(p.name)}</span><b class="num">${fmt(p.price)} د.أ</b></div>
        ${together.map((t) => `<span class="plus">+</span>
          <a class="mini" href="#/p/${t.id}" data-rec="${t.id}"><div class="img"><img src="/static/img/products/${t.id}.webp" alt=""></div>
          <span class="n">${esc(t.name)}</span><b class="num">${fmt(t.price)} د.أ</b><span class="lift">أكثر من الصدفة ×${fmt(t.lift, 1)}</span></a>`).join("")}
        <div class="bundle-total"><small>المجموع</small><b class="num">${fmt(bundleTotal)} د.أ</b>
          <button class="btn accent" id="add-bundle" type="button">أضف الكل</button></div>
      </div>
    </section>` : ""}
    <section class="section"><div class="sec-head"><h2>منتجات مشابهة</h2><p>تشابه المحتوى + سلوك العملاء</p></div>
      <div class="rail">${d.similar.map((x) => card(x, { rec: true })).join("")}</div></section>`;
  $("#add-bundle")?.addEventListener("click", () => {
    [p.id, ...together.map((t) => t.id)].forEach((i, n) => { if (n) markRec(i); addToCart(i); });
  });
}

async function renderCategory(cat, sort = "personal") {
  view.innerHTML = skeleton(8);
  const items = await api(`/api/catalog?category=${encodeURIComponent(cat)}&sort=${sort}&user_id=${state.user}`);
  const name = state.cats.find((c) => c.key === cat)?.name || "";
  view.innerHTML = `
    <div class="toolbar"><h1>${esc(name)}</h1><span class="count">${items.length} منتج</span>
      <select id="sort" aria-label="الترتيب">
        <option value="personal">مرتّب حسب ذوقك</option><option value="price_asc">الأرخص أولاً</option>
        <option value="price_desc">الأغلى أولاً</option><option value="rating">الأعلى تقييماً</option></select></div>
    <div class="grid">${items.map((p) => card(p)).join("")}</div>`;
  $("#sort").value = sort;
  $("#sort").addEventListener("change", (e) => renderCategory(cat, e.target.value));
}

async function renderSearch(q) {
  $("#search-q").value = q;
  view.innerHTML = `<div class="understood"><span class="q">«${esc(q)}»</span><span class="lbl">جارٍ الفهم…</span></div>${skeleton(8)}`;
  const r = await api(`/api/search?q=${encodeURIComponent(q)}&user_id=${state.user}`);
  const engine = r.engine === "ai" ? "فهم بالذكاء الاصطناعي + بحث دلالي" : r.semantic ? "قواعد عربية + بحث دلالي" : "قواعد عربية (بدون اتصال)";
  view.innerHTML = `
    <div class="understood"><span class="q">«${esc(r.query)}»</span>
      <span class="lbl">${r.chips.length ? "فهمنا طلبك هكذا:" : "بحث دلالي في كل المتجر"}</span>
      ${r.chips.map((c) => `<span class="chip ok">${esc(c)}</span>`).join("")}
      <span class="engine ${r.engine === "ai" ? "" : "local"}">${engine}</span></div>
    ${r.items.length ? `<div class="toolbar"><span class="count">${r.total} نتيجة</span></div><div class="grid">${r.items.map((p) => card(p)).join("")}</div>`
    : `<div class="empty-state"><b>ما لقينا نتائج مطابقة</b>جرّب كلمات أخرى أو ارفع الميزانية، أو اسأل «مساعد ذوق».</div>`}`;
}

async function renderCart(done) {
  if (done) {
    view.innerHTML = `<div class="done"><div class="ok">✓</div><h2>تم تأكيد طلبك رقم #${done.order_id}</h2>
      <p>المجموع ${fmt(done.total)} د.أ. هذا متجر تجريبي فلا يوجد دفع حقيقي، لكن الشراء سُجّل وأثّر على توصياتك.</p>
      <a class="btn" href="#/">شاهد كيف تغيّرت توصياتك</a></div>`;
    return;
  }
  if (!state.cart.length) {
    view.innerHTML = `<div class="empty-state"><b>سلتك فارغة</b>ابدأ من <a href="#/" style="color:var(--brand)">الصفحة الرئيسية</a>.</div>`;
    return;
  }
  view.innerHTML = skeleton(3);
  const ids = state.cart.map((l) => l.id);
  const [all, addons] = await Promise.all([api("/api/catalog"), api(`/api/cart/addons?ids=${ids.join(",")}`)]);
  const byId = Object.fromEntries(all.map((p) => [p.id, p]));
  state.cart = state.cart.filter((l) => byId[l.id]);
  const total = state.cart.reduce((a, l) => a + byId[l.id].price * l.qty, 0);
  view.innerHTML = `
    <div class="toolbar"><h1>السلة</h1><span class="count">${state.cart.length} منتجات</span></div>
    <div class="cart">
      <div class="cart-list">${state.cart.map((l) => { const p = byId[l.id]; return `
        <div class="line"><div class="img"><img src="/static/img/products/${p.id}.webp" alt=""></div>
          <div><a class="n" href="#/p/${p.id}">${esc(p.name)}</a><div class="num">${fmt(p.price)} د.أ</div>
            ${l.from_rec ? '<span class="from">جاء من التوصيات</span>' : ""}</div>
          <div class="qty"><button data-q="${p.id}" data-d="1" type="button">+</button><span class="num">${l.qty}</span><button data-q="${p.id}" data-d="-1" type="button">−</button></div>
          <b class="num">${fmt(p.price * l.qty)}</b></div>`; }).join("")}</div>
      <aside class="summary"><span class="lbl">المجموع</span>
        <div class="tot num"><span>${fmt(total)} د.أ</span></div>
        <button class="btn" id="checkout" type="button">إتمام الطلب</button>
        <p class="note">متجر تجريبي: لا يوجد دفع. يُسجَّل الطلب كعملية شراء ويدخل في تدريب النموذج.</p></aside>
    </div>
    ${addons.length ? `<section class="section"><div class="sec-head"><h2>يكمّل سلتك</h2><p>منتجات يشتريها العملاء عادةً مع ما في سلتك</p></div>
      <div class="rail">${addons.map((p) => card(p, { rec: true })).join("")}</div></section>` : ""}`;
  view.querySelectorAll("[data-q]").forEach((b) => b.addEventListener("click", () => {
    const l = state.cart.find((x) => x.id === Number(b.dataset.q));
    l.qty += Number(b.dataset.d);
    if (l.qty <= 0) state.cart = state.cart.filter((x) => x !== l);
    saveCart(); renderCart();
  }));
  $("#checkout").addEventListener("click", async (e) => {
    e.target.disabled = true;
    try {
      const r = await api("/api/checkout", { method: "POST", body: { user_id: state.user, items: state.cart } });
      state.cart = []; saveCart(); renderCart(r);
    } catch (err) { toast(err.message); e.target.disabled = false; }
  });
}

/* ---------- admin */
function lineChart(el, values, start) {
  const w = el.clientWidth || 700, h = 210, pad = { l: 44, r: 10, t: 12, b: 26 };
  const max = Math.max(...values, 1), n = values.length;
  const x = (i) => pad.l + (i / Math.max(n - 1, 1)) * (w - pad.l - pad.r);
  const y = (v) => pad.t + (1 - v / max) * (h - pad.t - pad.b);
  const pts = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  const ticks = [0, 0.5, 1].map((f) => Math.round(max * f));
  const days = [0, Math.floor(n / 3), Math.floor((2 * n) / 3), n - 1].map((i) => {
    const d = new Date((start + i * 86400) * 1000); return { i, t: `${d.getDate()}/${d.getMonth() + 1}` };
  });
  el.innerHTML = `<svg class="chart" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    ${ticks.map((t) => `<line x1="${pad.l}" x2="${w - pad.r}" y1="${y(t)}" y2="${y(t)}" stroke="#eee8dd"/><text x="${pad.l - 6}" y="${y(t) + 4}" text-anchor="end">${fmt(t, 0)}</text>`).join("")}
    ${days.map((d, j) => `<text x="${x(d.i)}" y="${h - 6}" text-anchor="${j === 0 ? "start" : j === days.length - 1 ? "end" : "middle"}">${d.t}</text>`).join("")}
    <polygon points="${pad.l},${y(0)} ${pts} ${x(n - 1)},${y(0)}" fill="rgba(21,122,116,.12)"/>
    <polyline points="${pts}" fill="none" stroke="#0f5d5a" stroke-width="2"/></svg>`;
}

async function renderAdmin() {
  view.innerHTML = skeleton(6);
  const o = await api("/api/admin/overview");
  const k = o.kpi, ev = o.evaluation;
  const models = ev ? ["popular", "content", "als", "itemknn", "hybrid", "hybrid_diverse"].filter((m) => ev.test[m]) : [];
  const maxN = ev ? Math.max(...models.map((m) => ev.test[m].ndcg)) : 1;
  const maxH = ev ? Math.max(...models.map((m) => ev.test[m].hit_rate)) : 1;
  const ab = ev?.ab_test;
  const wts = o.model.weights, wmax = Math.max(...Object.values(wts), 0.01);
  const catMax = Math.max(...o.by_category.map((c) => c.revenue), 1);
  const best = ev ? models.reduce((a, m) => (ev.test[m].ndcg > ev.test[a].ndcg ? m : a), models[0]) : null;
  const uplift = ev ? Math.round((ev.test.hybrid.ndcg / ev.test.popular.ndcg - 1) * 100) : 0;
  view.innerHTML = `
    <div class="adm-head"><div><h1>لوحة إدارة ذوق</h1><span class="sub">أداء المتجر ومحرك التوصيات. النموذج دُرّب على ${fmt(o.model.events, 0)} تفاعل في ${o.model.seconds} ثانية.</span></div>
      <div class="acts"><button class="btn ghost" id="retrain" type="button">إعادة تدريب النموذج</button></div></div>
    <div class="kpis">
      <div class="kpi"><small>العملاء</small><b class="num">${fmt(k.customers, 0)}</b></div>
      <div class="kpi"><small>الإيرادات (90 يوم)</small><b class="num">${fmt(k.revenue, 0)}</b> <small>د.أ</small></div>
      <div class="kpi"><small>عمليات الشراء</small><b class="num">${fmt(k.orders, 0)}</b></div>
      <div class="kpi"><small>متوسط قيمة القطعة</small><b class="num">${fmt(k.aov)}</b> <small>د.أ</small></div>
      <div class="kpi"><small>مشاهدة ← سلة</small><b class="num">${pct(k.view_to_cart)}</b></div>
      <div class="kpi"><small>سلة ← شراء</small><b class="num">${pct(k.cart_to_buy)}</b></div>
    </div>
    <div class="panels">
      <div class="panel s7 models"><h3>مقارنة النماذج على بيانات لم يرها النموذج</h3>
        <p class="hint">${ev ? `التدريب على أيام 1–80 والاختبار على مشتريات أيام 81–90 لـ ${ev.test.users} عميل. أفضل 10 توصيات. الهجين أفضل من «الأكثر رواجاً» بـ ${uplift}% في NDCG.` : "التقييم يعمل في الخلفية…"}</p>
        <div class="row head"><span>النموذج</span><span>NDCG@10 (جودة الترتيب)</span><span>Hit rate (أصاب مشترى واحد على الأقل)</span></div>
        ${models.map((m) => { const t = ev.test[m]; return `<div class="row ${m === best ? "best" : ""}">
          <span class="nm"><b>${MODEL_AR[m][0]}</b><small>${MODEL_AR[m][1]}</small></span>
          <div class="hbar"><div class="t"><i style="width:${(t.ndcg / maxN) * 100}%"></i></div><span class="num">${t.ndcg.toFixed(3)}</span></div>
          <div class="hbar"><div class="t"><i style="width:${(t.hit_rate / maxH) * 100}%"></i></div><span class="num">${pct(t.hit_rate)}</span></div></div>`; }).join("")}
      </div>
      <div class="panel s5"><h3>اختبار A/B (محاكاة)</h3>
        <p class="hint">${ab ? `${fmt(ab.visits_per_arm, 0)} زيارة لكل مجموعة. العملاء الافتراضيون يقررون حسب تفضيلاتهم الخفية، والنموذج لا يراها.` : ""}</p>
        ${ab ? `<div class="ab">
          <div class="arm"><h4>A: الأكثر رواجاً</h4>${abRows(ab.control)}</div>
          <div class="arm t"><h4>B: توصيات ذوق</h4>${abRows(ab.treatment)}</div></div>
          <div class="uplift"><span>نقرات ↑ ${ab.uplift.ctr}%</span><span>تحويل ↑ ${ab.uplift.conversion}%</span><span>إيراد/زيارة ↑ ${ab.uplift.revenue_per_visit}%</span></div>
          <div class="note-box">هذه نتيجة محاكاة لعملاء افتراضيين، وليست نتيجة متجر حقيقي. في متجر حقيقي تُقاس بنفس الطريقة على زوار فعليين.</div>` : "…"}
      </div>
      <div class="panel s8"><h3>الإيرادات اليومية</h3><p class="hint">آخر 90 يوماً بالدينار، تشمل طلبات الزوار الحقيقيين.</p><div id="rev"></div></div>
      <div class="panel s4 weights"><h3>أوزان المزج الحالية</h3><p class="hint">اختيرت آلياً بالبحث الشبكي على بيانات تحقق منفصلة (أيام 71–80).</p>
        ${Object.entries(wts).map(([m, w]) => `<div class="row"><span>${SOURCE_AR[m]}</span><div class="t"><i style="width:${(w / wmax) * 100}%"></i></div><b class="num">${w}</b></div>`).join("")}
        <div class="note-box">تنويع MMR: لا أكثر من 3 منتجات من نفس الفئة في «مختارة لك». يتنازل عن جزء صغير من الدقة مقابل تغطية ${ev ? pct(ev.test.hybrid_diverse?.coverage ?? ev.test.hybrid.coverage) : "…"} من الكتالوج.</div></div>
      <div class="panel s7"><h3>يُشترى معاً (قواعد الارتباط)</h3><p class="hint">من ${fmt(o.model.baskets, 0)} سلة. Lift = كم مرة أكثر من الصدفة.</p>
        <div class="pairs">${o.pairs.slice(0, 7).map((p) => `<div class="pair">
          <a class="im" href="#/p/${p.a.id}"><img src="/static/img/products/${p.a.id}.webp" alt=""></a><span class="n">${esc(p.a.name)}</span><span>+</span>
          <a class="im" href="#/p/${p.b.id}"><img src="/static/img/products/${p.b.id}.webp" alt=""></a><span class="n">${esc(p.b.name)}</span>
          <span class="l num">×${p.lift} · ${p.count} سلال</span></div>`).join("")}</div></div>
      <div class="panel s5"><h3>الإيرادات حسب الفئة</h3><p class="hint">أعلى 10 فئات.</p>
        ${o.by_category.map((c) => `<div class="cbar"><span>${esc(c.name)}</span><div class="t"><i style="width:${(c.revenue / catMax) * 100}%"></i></div><b class="num">${fmt(c.revenue, 0)}</b></div>`).join("")}</div>
      <div class="panel s4"><h3>رائج الآن</h3><p class="hint">تفاعل موزون بتلاشي زمني (نصف عمر 14 يوماً).</p>
        <div class="list">${o.trending.map((p, i) => `<a class="it" href="#/p/${p.id}"><i class="num">${i + 1}</i><span>${esc(p.name)}</span><b class="num">${fmt(p.price)}</b></a>`).join("")}</div></div>
      <div class="panel s4"><h3>شرائح العملاء</h3><p class="hint">9 أنماط شراء في المحاكاة.</p>
        <div class="list">${o.personas.map((p) => `<div class="it"><i></i><span>${esc(p.name)}</span><b class="num">${p.count}</b></div>`).join("")}</div></div>
      <div class="panel s4"><h3>نشاط مباشر</h3><p class="hint">تفاعلات الزوار الحقيقيين على هذا الخادم.</p>
        <div class="feed">${o.live_events.length ? o.live_events.map((e) => `<div class="ev"><span class="tag ${e.type}">${EV_AR[e.type]}</span><span>${esc(e.product || "")}</span><small class="num">${new Date(e.ts * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" })}</small></div>`).join("")
        : '<p class="hint">لا يوجد نشاط بعد. تصفّح المتجر كزائر جديد وارجع هنا.</p>'}</div></div>
    </div>`;
  lineChart($("#rev"), o.revenue_series.values, o.revenue_series.start);
  $("#retrain").addEventListener("click", async (e) => {
    e.target.disabled = true; e.target.textContent = "جارٍ التدريب…";
    try { const m = await api("/api/admin/retrain", { method: "POST" }); toast(`تم التدريب على ${fmt(m.events, 0)} تفاعل في ${m.seconds} ثانية`); renderAdmin(); }
    catch (err) { toast(err.message); e.target.disabled = false; }
  });
}
function abRows(a) {
  return `<div class="m"><span>نسبة النقر</span><b>${pct(a.ctr)}</b></div><div class="m"><span>نقرات/زيارة</span><b>${a.clicks_per_visit}</b></div>
    <div class="m"><span>تحويل لشراء</span><b>${pct(a.conversion)}</b></div><div class="m"><span>إيراد/زيارة</span><b>${a.revenue_per_visit} د.أ</b></div>`;
}

/* ---------- chat assistant */
const SUGG = ["هدية لأمي تحت 30 دينار", "بدي لابتوب للدراسة", "شو بتنصحني للجيم؟", "عطر رجالي فخم"];
function renderChat(pending = false) {
  const body = $("#chat-body");
  const hello = `<div class="msg bot">أهلاً! أنا مساعد ذوق 🛍️ احكيلي شو بدك: لمين، المناسبة والميزانية، وبطلعلك أنسب الخيارات من المتجر.</div>`;
  body.innerHTML = hello + state.chat.map((m) => `<div class="msg ${m.role === "user" ? "me" : "bot"}">${esc(m.content)}</div>
    ${m.items?.length ? `<div class="msg-items">${m.items.map((p) => `<a class="pick" href="#/p/${p.id}" data-rec="${p.id}">
      <div class="img"><img src="/static/img/products/${p.id}.webp" alt=""></div><div><b>${esc(p.name)}</b><span class="price num">${fmt(p.price)} د.أ</span></div></a>`).join("")}</div>` : ""}`).join("")
    + (pending ? '<div class="msg bot typing">يكتب…</div>' : "");
  body.scrollTop = body.scrollHeight;
  $("#chat-sugg").innerHTML = state.chat.length ? "" : SUGG.map((s) => `<button type="button">${s}</button>`).join("");
}
async function sendChat(text) {
  text = text.trim(); if (!text) return;
  state.chat.push({ role: "user", content: text }); renderChat(true);
  try {
    const r = await api("/api/assistant", { method: "POST", body: { user_id: state.user, messages: state.chat.map(({ role, content }) => ({ role, content })) } });
    state.chat.push({ role: "assistant", content: r.reply, items: r.items });
    $("#chat-engine").textContent = r.engine === "ai" ? "مدعوم بـ Gemini · يقترح من منتجات المتجر فقط" : "وضع بدون اتصال: نتائج البحث مباشرة";
  } catch (e) { state.chat.push({ role: "assistant", content: `صار خطأ: ${e.message}` }); }
  renderChat();
}
$("#chat-fab").addEventListener("click", () => { $("#chat").hidden = false; $("#chat-fab").hidden = true; renderChat(); $("#chat-q").focus(); });
$("#chat-close").addEventListener("click", () => { $("#chat").hidden = true; $("#chat-fab").hidden = false; });
$("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); const v = $("#chat-q").value; $("#chat-q").value = ""; sendChat(v); });
$("#chat-sugg").addEventListener("click", (e) => { if (e.target.tagName === "BUTTON") sendChat(e.target.textContent); });

/* ---------- router */
$("#search-form").addEventListener("submit", (e) => {
  e.preventDefault(); const q = $("#search-q").value.trim();
  if (q) location.hash = `#/search?q=${encodeURIComponent(q)}`;
});
function renderCats(active) {
  $("#cats").innerHTML = `<a href="#/" class="${!active ? "on" : ""}">لك</a>` +
    state.cats.map((c) => `<a href="#/c/${c.key}" class="${c.key === active ? "on" : ""}">${esc(c.name)}</a>`).join("");
}
async function route() {
  const h = location.hash.slice(1) || "/";
  const [path, qs] = h.split("?");
  const parts = path.split("/").filter(Boolean);
  renderCats(parts[0] === "c" ? parts[1] : null);
  $("#why").hidden = true;
  scrollTo({ top: 0 });
  if (parts[0] !== "search") $("#search-q").value = "";
  try {
    if (parts[0] === "p") await renderProduct(Number(parts[1]));
    else if (parts[0] === "c") await renderCategory(parts[1]);
    else if (parts[0] === "search") await renderSearch(new URLSearchParams(qs).get("q") || "");
    else if (parts[0] === "cart") await renderCart();
    else if (parts[0] === "admin") await renderAdmin();
    else await renderHome();
  } catch (e) {
    view.innerHTML = `<div class="empty-state"><b>تعذّر التحميل</b>${esc(e.message)}</div>`;
  }
}
addEventListener("hashchange", route);

(async () => {
  saveCart();
  try {
    [state.cats] = await Promise.all([api("/api/categories"), initUsers()]);
  } catch (e) {
    view.innerHTML = `<div class="empty-state"><b>الخادم يبدأ…</b>حدّث الصفحة بعد لحظات.</div>`; return;
  }
  route();
})();

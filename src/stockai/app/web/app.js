/* StockAI viewer front-end. Talks to the local Python API (same origin). */
(() => {
  "use strict";
  const LW = window.LightweightCharts;
  const css = getComputedStyle(document.body);
  const C = (name) => css.getPropertyValue(name).trim();
  const COLORS = {
    up: C("--up"), down: C("--down"), text: C("--text-secondary"), grid: "#262626", axis: C("--axis"),
    surface: C("--surface-1"), ma5: C("--series-2"), ma20: C("--series-3"), ma60: C("--series-4"),
    ma120: C("--series-7"), line: C("--series-1"), bench: "#9c9c9c",
  };
  const MA = { ma5: 5, ma20: 20, ma60: 60, ma120: 120 };
  const state = {
    universe: null, current: null, data: null, range: "1Y",
    toggles: { ma5: true, ma20: true, ma60: true, ma120: false, volume: true, trades: true, relative: false },
    tab: "account", coefCache: {}, acct: "live", account: null, histFilter: "all",
    watch: new Set(JSON.parse(localStorage.getItem("stockai.watch") || "[]")),
    live: null, lastLive: {}, intra: null,
  };
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ── formatting ───────────────────────────────────────────────────────
  const nf0 = new Intl.NumberFormat("ko-KR", { maximumFractionDigits: 0 });
  const nf2 = new Intl.NumberFormat("ko-KR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const nf3 = new Intl.NumberFormat("ko-KR", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
  function fmtPrice(v, kind) {
    if (v == null || !isFinite(v)) return "—";
    if (kind === "rate") return nf3.format(v);
    const a = Math.abs(v);
    if (a >= 1000) return nf0.format(v);
    if (a >= 10) return nf2.format(v);
    return nf3.format(v);
  }
  const pct = (v, d = 2) => (v == null || !isFinite(v) ? "—" : `${v > 0 ? "+" : ""}${v.toFixed(d)}%`);
  const dirClass = (v) => (v > 0 ? "up" : v < 0 ? "down" : "");
  const arrow = (v) => (v > 0 ? "▲" : v < 0 ? "▼" : "−");
  function changeText(q) {
    if (!q || q.change == null) return "";
    if (q.kind === "rate") return `${arrow(q.change)} ${Math.abs(q.change).toFixed(3)}%p`;
    return `${arrow(q.change)} ${fmtPrice(Math.abs(q.change), q.kind)} (${pct(q.change_pct)})`;
  }
  const usd = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", minimumFractionDigits: 2, maximumFractionDigits: 2 });
  function money(v) {
    if (v == null || !isFinite(v)) return "—";
    const cur = (state.universe && state.universe.currency) || "USD";
    return cur === "KRW" ? `${nf0.format(Math.round(v))}원` : usd.format(v);
  }
  const benchLabel = () => (state.universe && state.universe.benchmark_label) || "지수";
  const benchId = () => (state.universe && state.universe.benchmark) || "SPX";

  // ── API ──────────────────────────────────────────────────────────────
  async function api(path, opts) {
    const r = await fetch(`/api/${path}`, opts);
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || r.statusText);
    return j;
  }
  function setStatus(msg, isError) {
    const el = $("status");
    el.textContent = msg || "";
    el.classList.toggle("error", !!isError);
  }

  // ── tooltip ──────────────────────────────────────────────────────────
  const tip = $("tooltip");
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-tip]");
    if (!t) { tip.hidden = true; return; }
    tip.innerHTML = t.getAttribute("data-tip");
    tip.hidden = false;
  });
  document.addEventListener("mousemove", (e) => {
    if (tip.hidden) return;
    const x = Math.min(e.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = Math.min(e.clientY + 14, window.innerHeight - tip.offsetHeight - 8);
    tip.style.left = `${x}px`; tip.style.top = `${y}px`;
  });

  // ── sparkline (inline SVG) ───────────────────────────────────────────
  function spark(values, color) {
    const v = (values || []).filter((x) => x != null && isFinite(x));
    if (v.length < 2) return "";
    const w = 100, h = 26, lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
    const pts = v.map((x, i) => `${(i / (v.length - 1) * w).toFixed(2)},${(h - 2 - (x - lo) / span * (h - 4)).toFixed(2)}`).join(" ");
    return `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true"><polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/></svg>`;
  }

  // ── main chart ───────────────────────────────────────────────────────
  const chartEl = $("chart");
  const chart = LW.createChart(chartEl, {
    autoSize: true,
    layout: {
      background: { type: "solid", color: COLORS.surface }, textColor: COLORS.text,
      fontFamily: 'system-ui, -apple-system, "Segoe UI", "Malgun Gothic", sans-serif', fontSize: 11,
      attributionLogo: true, panes: { separatorColor: "#303030", separatorHoverColor: "#474747" },
    },
    grid: { vertLines: { color: COLORS.grid }, horzLines: { color: COLORS.grid } },
    rightPriceScale: { borderColor: COLORS.axis },
    timeScale: { borderColor: COLORS.axis, rightOffset: 4 },
    crosshair: { mode: LW.CrosshairMode.Normal },
    localization: { locale: "ko-KR", dateFormat: "yyyy-MM-dd" },
  });
  const series = { candle: null, line: null, volume: null, relative: null, ma: {}, markers: null };

  function sma(rows, n) {
    const out = []; let sum = 0;
    for (let i = 0; i < rows.length; i++) {
      sum += rows[i].close;
      if (i >= n) sum -= rows[i - n].close;
      if (i >= n - 1) out.push({ time: rows[i].time, value: sum / n });
    }
    return out;
  }
  function clearSeries() {
    for (const key of ["candle", "line", "volume", "relative"]) {
      if (series[key]) { chart.removeSeries(series[key]); series[key] = null; }
    }
    for (const k of Object.keys(series.ma)) { chart.removeSeries(series.ma[k]); }
    series.ma = {}; series.markers = null;
  }
  function priceFormat(kind, rows) {
    const last = rows.length ? (rows[rows.length - 1].close ?? rows[rows.length - 1].value) : 1;
    if (kind === "rate") return { type: "price", precision: 3, minMove: 0.001 };
    if (Math.abs(last) >= 1000) return { type: "price", precision: 0, minMove: 1 };
    if (Math.abs(last) >= 10) return { type: "price", precision: 2, minMove: 0.01 };
    return { type: "price", precision: 4, minMove: 0.0001 };
  }

  function relativeData(rows, bench, startTime) {
    const b = new Map(bench.map((x) => [x.time, x.value]));
    let lastB = null; const ratio = [];
    for (const r of rows) {
      if (b.has(r.time)) lastB = b.get(r.time);
      if (lastB) ratio.push({ time: r.time, value: r.close / lastB });
    }
    const base = ratio.find((x) => x.time >= startTime) || ratio[0];
    return base ? ratio.map((x) => ({ time: x.time, value: 100 * x.value / base.value })) : [];
  }

  function rangeStart(rows) {
    if (!rows.length) return null;
    const last = new Date(rows[rows.length - 1].time);
    const months = { "1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36, "5Y": 60 }[state.range];
    if (!months) return rows[0].time;
    const d = new Date(last); d.setMonth(d.getMonth() - months);
    return d.toISOString().slice(0, 10);
  }
  function applyRange() {
    const d = state.data; if (!d || !d.rows.length || state.range === "1D") return;
    const rows = d.rows; const from = rangeStart(rows);
    if (state.range === "ALL") chart.timeScale().fitContent();
    else chart.timeScale().setVisibleRange({ from, to: rows[rows.length - 1].time });
    if (series.relative) series.relative.setData(relativeData(rows, d.benchmark, from));
  }

  function renderChart() {
    const d = state.data;
    clearSeries();
    chart.applyOptions({ timeScale: { timeVisible: false, minBarSpacing: 0.5 } });
    const empty = !d || !d.rows.length;
    $("chart-empty").hidden = !empty;
    if (empty) return;
    const pf = priceFormat(d.kindMeta, d.rows);
    if (d.kind === "candle") {
      series.candle = chart.addSeries(LW.CandlestickSeries, {
        upColor: COLORS.up, downColor: COLORS.down, wickUpColor: COLORS.up, wickDownColor: COLORS.down,
        borderVisible: false, priceFormat: pf, priceLineColor: "#9c9c9c",
      });
      series.candle.setData(d.rows.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
      for (const [k, n] of Object.entries(MA)) {
        if (!state.toggles[k]) continue;
        const s = chart.addSeries(LW.LineSeries, {
          color: COLORS[k], lineWidth: 2, priceLineVisible: false, lastValueVisible: false,
          crosshairMarkerVisible: false, priceFormat: pf,
        });
        s.setData(sma(d.rows, n));
        series.ma[k] = s;
      }
      const hasVolume = d.rows.some((r) => r.volume > 0);
      if (state.toggles.volume && hasVolume) {
        series.volume = chart.addSeries(LW.HistogramSeries, { priceFormat: { type: "volume" }, priceLineVisible: false, lastValueVisible: false }, 1);
        series.volume.setData(d.rows.map((r) => ({ time: r.time, value: r.volume, color: r.close >= r.open ? "rgba(235,98,99,.55)" : "rgba(51,140,237,.55)" })));
      }
      const live = d.live_trades || [];
      if (state.toggles.trades && (d.trades.length || live.length)) {
        const mk = (t, who) => ({
          time: t.date, position: t.side === "BUY" ? "belowBar" : "aboveBar",
          shape: t.side === "BUY" ? "arrowUp" : "arrowDown", color: t.side === "BUY" ? COLORS.up : COLORS.down,
          text: `${who} ${t.side === "BUY" ? "매수" : "매도"}${who === "실" && t.qty ? ` ${t.qty}주` : ""}`, size: who === "실" ? 2 : 1,
        });
        const ms = [...d.trades.map((t) => mk(t, "모")), ...live.map((t) => mk(t, "실"))]
          .sort((a, b) => (a.time < b.time ? -1 : a.time > b.time ? 1 : 0));
        series.markers = LW.createSeriesMarkers(series.candle, ms);
      }
    } else {
      series.line = chart.addSeries(LW.LineSeries, { color: COLORS.line, lineWidth: 2, priceFormat: pf });
      series.line.setData(d.rows.map((r) => ({ time: r.time, value: r.close })));
    }
    if (state.toggles.relative && d.benchmark.length) {
      const pane = series.volume ? 2 : 1;
      series.relative = chart.addSeries(LW.LineSeries, {
        color: COLORS.line, lineWidth: 2, priceLineVisible: false,
        priceFormat: { type: "price", precision: 1, minMove: 0.1 },
      }, pane);
      series.relative.createPriceLine({ price: 100, color: "#9c9c9c", lineWidth: 1, lineStyle: LW.LineStyle.Dashed, axisLabelVisible: false, title: "기준 100" });
    }
    try {
      const panes = chart.panes();
      if (panes[1]) panes[1].setHeight(series.volume ? 90 : 130);
      if (panes[2]) panes[2].setHeight(130);
    } catch (e) { /* older API */ }
    const notes = [];
    if (series.volume) notes.push("아래 첫 패널: 거래량");
    if (series.relative) notes.push(`${benchLabel()} 대비 상대성과: 선택 기간 시작 = 100, 100 위면 지수보다 강함`);
    if (d.kind === "candle") notes.push("양봉 빨강 · 음봉 파랑 (분할 조정 가격)");
    $("pane-notes").textContent = notes.join("  ·  ");
    applyRange();
    updateLegend(null);
  }

  function updateLegend(param) {
    if (state.range === "1D" && state.intra) return intraLegend(param);
    const d = state.data; if (!d || !d.rows.length) { $("legend").innerHTML = ""; return; }
    let idx = d.rows.length - 1;
    if (param && param.time) {
      const t = typeof param.time === "string" ? param.time : `${param.time.year}-${String(param.time.month).padStart(2, "0")}-${String(param.time.day).padStart(2, "0")}`;
      const i = d.index.get(t); if (i != null) idx = i;
    }
    const r = d.rows[idx]; const prev = d.rows[idx - 1];
    const parts = [`<span>${r.time}</span>`];
    if (d.kind === "candle") {
      const ch = prev ? (r.close / prev.close - 1) * 100 : null;
      parts.push(`시 <b>${fmtPrice(r.open, d.kindMeta)}</b>`, `고 <b>${fmtPrice(r.high, d.kindMeta)}</b>`,
        `저 <b>${fmtPrice(r.low, d.kindMeta)}</b>`, `종 <b>${fmtPrice(r.close, d.kindMeta)}</b>`,
        `<span class="${dirClass(ch)}">${arrow(ch)} ${pct(ch)}</span>`);
      if (r.volume) parts.push(`거래량 <b>${nf0.format(r.volume)}</b>`);
      for (const [k, n] of Object.entries(MA)) {
        if (!series.ma[k]) continue;
        const slice = d.rows.slice(Math.max(0, idx - n + 1), idx + 1);
        const v = slice.length === n ? slice.reduce((a, x) => a + x.close, 0) / n : null;
        parts.push(`<span><i class="key" style="--c:${COLORS[k]}"></i> MA${n} <b>${fmtPrice(v, d.kindMeta)}</b></span>`);
      }
    } else {
      parts.push(`값 <b>${fmtPrice(r.close, d.kindMeta)}</b>`);
    }
    $("legend").innerHTML = parts.join("");
  }
  chart.subscribeCrosshairMove((p) => updateLegend(p && p.point ? p : null));

  // ── selection & header ───────────────────────────────────────────────
  function findQuote(id) {
    const u = state.universe; if (!u) return null;
    return u.stocks.find((s) => s.id === id) || u.markets.find((m) => m.id === id) || (u.macro || []).find((m) => m.id === id) || null;
  }
  async function select(id) {
    state.current = id;
    document.querySelectorAll(".list li").forEach((li) => li.classList.toggle("on", li.dataset.id === id));
    chartEl.classList.add("loading");
    try {
      const d = await api(`ohlcv?id=${encodeURIComponent(id)}`);
      const q = findQuote(id) || quoteFromRows(d);
      const rows = d.kind === "candle" ? d.rows : d.rows.map((r) => ({ time: r.time, close: r.value }));
      state.data = { ...d, rows, kindMeta: q.kind || "price", index: new Map(rows.map((r, i) => [r.time, i])) };
      renderHeader(d, q);
      if (state.range === "1D") await loadIntraday(); else renderChart();
      if (state.tab === "coef") renderCoef();
      pollLive();
    } catch (e) {
      setStatus(`차트 불러오기 실패: ${e.message}`, true);
    } finally {
      chartEl.classList.remove("loading");
    }
  }
  function quoteFromRows(d) {
    const v = d.rows.map((r) => (r.value ?? r.close)).filter((x) => x != null);
    if (!v.length) return { name: d.label };
    const last = v[v.length - 1], prev = v.length > 1 ? v[v.length - 2] : last;
    return { name: d.label, last, kind: "level", change: last - prev, change_pct: prev ? (last / prev - 1) * 100 : null,
      date: d.rows[d.rows.length - 1].time };
  }
  function renderHeader(d, q) {
    const isStock = d.group === "stock";
    const star = $("star");
    star.setAttribute("aria-pressed", state.watch.has(d.id) ? "true" : "false");
    star.textContent = state.watch.has(d.id) ? "★" : "☆";
    const mine = [];
    if (d.holding) {
      const h = d.holding;
      mine.push(`<span data-tip="증권사 계좌 마지막 조회 기준">실계좌 ${h.qty}주 · 평균 ${fmtPrice(h.avg_price)} · <b class="${dirClass(h.pnl)}">${h.pnl >= 0 ? "+" : ""}${money(h.pnl)} (${pct(h.pnl_pct == null ? null : h.pnl_pct * 100)})</b></span>`);
    }
    if (d.paper_position) {
      const p = d.paper_position, r = p.last_price && p.entry_price ? (p.last_price / p.entry_price - 1) * 100 : null;
      mine.push(`<span>모의계좌 ${p.shares}주 · 평균 ${fmtPrice(p.entry_price)} · <b class="${dirClass(r)}">${pct(r)}</b></span>`);
    }
    $("my-pos").innerHTML = mine.join("");
    $("my-pos").hidden = !mine.length;
    $("title").textContent = q.name || d.label || d.id;
    $("subtitle").textContent = isStock ? `${d.id} · ${q.sector || ""}` : d.group === "composite"
      ? `복합 지표 (0~100, 50 = 3년 평균) · ${d.description || ""}` : `${d.id} · ${d.label}`;
    if (isStock && q.extra) {
      $("subtitle").insertAdjacentHTML("beforeend", ` · <span class="tag" data-tip="S&amp;P 500 밖에서 직접 추가한 종목. ${esc(q.added || "")}부터 신호·매매 대상 (과거 검증에는 제외)">추가 종목</span> <button class="link" id="btn-unextra">매매 대상에서 빼기</button>`);
      $("btn-unextra").addEventListener("click", () => changeExtra("universe_remove", d.id));
    }
    if (d.group === "stock" || d.group === "etf") {
      const inPicks = ((state.universe && state.universe.picks) || []).includes(d.id);
      $("subtitle").insertAdjacentHTML("beforeend", ` <button class="link pick-btn${inPicks ? " on" : ""}" id="btn-pick" data-tip="내 종목 칸: 직접 고른 종목에 실계좌 예산의 30%를 배정합니다. 종목 자신의 200일 평균선 위에 있을 때만 같은 금액으로 보유하고, 하락장 방어 비중도 똑같이 적용됩니다.">${inPicks ? "✓ 내 종목 칸 · 빼기" : "＋ 내 종목 칸"}</button>`);
      $("btn-pick").addEventListener("click", () => changePick(inPicks ? "picks_remove" : "picks_add", d.id));
    }
    $("last-price").textContent = fmtPrice(q.last, q.kind);
    const lc = $("last-change");
    lc.textContent = q.last != null ? `${changeText(q)}  ·  ${q.date || ""}` : "";
    lc.className = `last-change ${dirClass(q.change)}`;
    const box = $("signal-box");
    if (d.signal) {
      const s = d.signal;
      const cls = s.action === "매수" ? "buy" : s.action === "매도" ? "sell" : s.action === "보유" ? "hold" : "";
      box.hidden = false;
      box.innerHTML = `<div class="muted">${esc(d.signal_date)} 미국장 개장 전 신호 · 향후 ${5}거래일 예상</div>
        <div><b class="${dirClass(s.score)}">${pct(s.score * 100)}</b> <span class="badge ${cls}">${esc(s.action)}</span></div>
        <div class="muted">모델 ${pct(s.ml * 100)} · 팩터·뉴스 보정 ${pct(s.overlay * 100)}</div>
        ${d.validation && d.validation.kind === "rule" ? `<div data-tip="자동 연구가 채택한 규칙 전략입니다. 점수는 모델 예측이 아니라 규칙의 지표(모멘텀 수익률·세후 배당수익률 등)입니다.">규칙 전략: ${esc(d.validation.description || "")}</div>`
          : d.validation && d.validation.kind === "equal_weight" ? `<div data-tip="자동 연구에서 균등보유를 표본 외로 이긴 모델이 아직 없어, 모든 종목을 같은 비중으로 보유하는 기준 전략으로 운용 중입니다.">균등보유 운용 중 · 점수는 참고용</div>`
          : d.validation && !d.validation.passed ? `<div data-tip="표본 외 검증 기준(IC·샤프)을 통과하지 못한 모델입니다. 신호는 관찰용으로만 쓰세요.">⚠ 모델 검증 미통과 · 실험용 신호</div>` : ""}`;
    } else {
      box.hidden = true;
    }
  }


  // ── real-time quotes (display only; orders still run on the cloud schedule) ──
  const SESS = { pre: "장전", regular: "정규장", post: "장후", overnight: "야간", closed: "휴장" };
  const nyClock = new Intl.DateTimeFormat("ko-KR", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
  const krClock = new Intl.DateTimeFormat("ko-KR", { timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit", hour12: false });
  const hhmm = (sec) => new Date(sec * 1000).toISOString().slice(11, 16);
  let liveBusy = false;

  function liveIds() {
    const ids = [];
    if (state.current) ids.push(state.current);
    for (const t of state.watch) ids.push(t);
    const A = state.account;
    if (A && A.live) A.live.holdings.forEach((h) => ids.push(h.ticker));
    if (A && A.paper && A.paper.book) A.paper.book.positions.forEach((p) => ids.push(p.ticker));
    if (state.universe) state.universe.markets.forEach((m) => ids.push(m.id));
    return [...new Set(ids)].filter((i) => i && !i.startsWith("composite:")).slice(0, 80);
  }
  async function pollLive() {
    if (liveBusy || document.hidden || !state.universe) return;
    liveBusy = true;
    try {
      const r = await api(`live?ids=${encodeURIComponent(liveIds().join(","))}`);
      state.live = r;
      for (const [id, q] of Object.entries(r.quotes)) applyLive(id, q);
    } catch (e) { /* offline: the stored daily prices stay on screen */ }
    finally { liveBusy = false; renderLiveTag(); }
  }
  function flash(el, dir) {
    el.classList.remove("flash-up", "flash-down"); void el.offsetWidth;
    el.classList.add(dir === "up" ? "flash-up" : "flash-down");
  }
  function applyLive(id, q) {
    const base = findQuote(id); const kind = (base && base.kind) || "price";
    const before = state.lastLive[id];
    const dir = before != null && q.price !== before ? (q.price > before ? "up" : "down") : null;
    state.lastLive[id] = q.price;
    document.querySelectorAll(`.list li[data-id="${CSS.escape(id)}"]`).forEach((li) => {
      const px = li.querySelector(".px"), ch = li.querySelector(".chg");
      if (px) { px.textContent = fmtPrice(q.price, kind); if (dir) flash(px, dir); }
      if (ch && q.change != null) {
        ch.textContent = kind === "rate" ? `${arrow(q.change)}${Math.abs(q.change).toFixed(3)}` : pct(q.change_pct);
        ch.className = `chg ${dirClass(q.change)}`;
      }
    });
    if (id !== state.current) return;
    $("last-price").textContent = fmtPrice(q.price, kind);
    if (dir) flash($("last-price"), dir);
    if (q.change != null) {
      const lc = $("last-change");
      lc.textContent = changeText({ kind, change: q.change, change_pct: q.change_pct });
      lc.className = `last-change ${dirClass(q.change)}`;
    }
    if (state.range === "1D") liveIntraday(q); else liveDaily(q);
  }
  function liveDaily(q) {
    // daily candles are the regular session: extended-hours prices show in the header only
    const d = state.data; if (!d || !d.rows.length || q.session !== "regular") return;
    const rows = d.rows, last = rows[rows.length - 1];
    if (q.ny_date < last.time) return;
    let bar = last;
    if (q.ny_date > last.time) {
      const o = q.open_price ?? q.price;
      bar = { time: q.ny_date, open: o, high: Math.max(o, q.price), low: Math.min(o, q.price), close: q.price, volume: 0, live: true };
      rows.push(bar); d.index.set(bar.time, rows.length - 1);
    }
    bar.close = q.price;
    bar.high = Math.max(bar.high ?? q.price, q.price, q.day_high ?? -Infinity);
    bar.low = Math.min(bar.low ?? q.price, q.price, q.day_low ?? Infinity);
    if (series.candle) series.candle.update({ time: bar.time, open: bar.open, high: bar.high, low: bar.low, close: bar.close });
    if (series.line) series.line.update({ time: bar.time, value: bar.close });
    if (series.volume && bar.live && q.day_volume) {
      bar.volume = q.day_volume;
      series.volume.update({ time: bar.time, value: bar.volume, color: bar.close >= bar.open ? "rgba(235,98,99,.55)" : "rgba(51,140,237,.55)" });
    }
    updateLegend(null);
  }
  function liveIntraday(q) {
    const I = state.intra; if (!I || I.id !== state.current || !series.candle || q.wall == null) return;
    const t = Math.floor(q.wall / 60) * 60;
    const rows = I.rows, last = rows[rows.length - 1];
    if (last && t < last.time) return;
    let bar = last;
    if (!last || t > last.time) {
      bar = { time: t, open: q.price, high: q.price, low: q.price, close: q.price, volume: 0, session: q.session };
      rows.push(bar); I.index.set(t, rows.length - 1);
    }
    bar.close = q.price; bar.high = Math.max(bar.high, q.price); bar.low = Math.min(bar.low, q.price);
    series.candle.update({ time: bar.time, open: bar.open, high: bar.high, low: bar.low, close: bar.close });
    updateLegend(null);
  }
  function renderLiveTag() {
    const el = $("live-tag"), id = state.current, r = state.live;
    const q = r && id && r.quotes[id];
    const meta = id && state.universe && state.universe.macro && state.universe.macro.some((m) => m.id === id);
    if (!id || id.startsWith("composite:") || meta) { el.hidden = true; return; }
    el.hidden = false;
    if (!q) {
      el.className = "live-tag";
      el.innerHTML = `<i class="dot"></i>${r && r.status === "reconnecting" ? "실시간 연결 재시도 중" : "실시간 시세 받는 중…"}`;
      el.removeAttribute("data-tip");
      return;
    }
    const at = new Date(q.time), age = (Date.now() - at.getTime()) / 1000;
    const streaming = q.source === "stream" && age < 120;
    el.className = `live-tag ${streaming ? (q.session === "regular" ? "on" : "ext") : ""}`;
    const label = streaming ? `실시간 ${SESS[q.session] || ""}` : `${SESS[q.session] || ""} 마지막`;
    el.innerHTML = `<i class="dot"></i>${label} ${nyClock.format(at)} ET`;
    el.setAttribute("data-tip", `${streaming ? "Yahoo 실시간 체결" : "최근 1분봉 (실시간 체결이 없어서)"} · 한국시간 ${krClock.format(at)}<br>`
      + "장전 04:00 · 정규장 09:30~16:00 · 장후 ~20:00 · 그 밖 평일 밤 야간 (미국 동부시간)<br>"
      + "등락은 정규장 중엔 전일 종가, 장 밖에선 최근 정규장 종가 대비. 일봉은 정규장 기준입니다.<br>"
      + "표시용이며, 자동매매는 이 시세와 무관하게 정해진 시각에 클라우드에서 실행됩니다.");
  }
  setInterval(pollLive, 2000);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) pollLive(); });

  // ── 1일 차트 (1분봉) ──────────────────────────────────────────────────
  async function loadIntraday() {
    const id = state.current; if (!id) return;
    chartEl.classList.add("loading");
    try {
      const r = await api(`intraday?id=${encodeURIComponent(id)}`);
      if (id !== state.current || state.range !== "1D") return;
      state.intra = { id, date: r.date, rows: r.rows, index: new Map(r.rows.map((x, i) => [x.time, i])) };
      renderIntraday();
    } catch (e) {
      setStatus(`1일 차트: ${e.message}`, true);
      state.range = "1Y"; state.intra = null;
      $("ranges").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.range === "1Y"));
      renderChart();
    } finally {
      chartEl.classList.remove("loading");
    }
  }
  function renderIntraday() {
    const I = state.intra; clearSeries();
    $("chart-empty").hidden = I.rows.length > 0;
    if (!I.rows.length) return;
    chart.applyOptions({ timeScale: { timeVisible: true, secondsVisible: false, minBarSpacing: 0.2 } });
    const pf = priceFormat(state.data ? state.data.kindMeta : "price", I.rows);
    series.candle = chart.addSeries(LW.CandlestickSeries, {
      upColor: COLORS.up, downColor: COLORS.down, wickUpColor: COLORS.up, wickDownColor: COLORS.down,
      borderVisible: false, priceFormat: pf, priceLineColor: "#9c9c9c",
    });
    series.candle.setData(I.rows.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
    if (state.toggles.volume && I.rows.some((r) => r.volume > 0)) {
      series.volume = chart.addSeries(LW.HistogramSeries, { priceFormat: { type: "volume" }, priceLineVisible: false, lastValueVisible: false }, 1);
      series.volume.setData(I.rows.map((r) => ({ time: r.time, value: r.volume, color: r.close >= r.open ? "rgba(235,98,99,.55)" : "rgba(51,140,237,.55)" })));
    }
    const ms = []; let prev = null;
    for (const r of I.rows) {
      if (r.session !== prev) ms.push({ time: r.time, position: "aboveBar", shape: "circle", color: "#9c9c9c", text: SESS[r.session] || r.session, size: 0.6 });
      prev = r.session;
    }
    series.markers = LW.createSeriesMarkers(series.candle, ms);
    const sizePanes = () => { try { const p = chart.panes(); if (p[1]) { p[0].setStretchFactor(4); p[1].setStretchFactor(1); p[1].setHeight(90); } } catch (e) { /* older API */ } };
    sizePanes(); requestAnimationFrame(sizePanes);
    $("pane-notes").textContent = `${I.date} 1분봉 · 미국 동부시간 · 장전 04:00 · 정규장 09:30~16:00 · 장후 ~20:00 · 실시간 체결로 마지막 봉 갱신`;
    chart.timeScale().fitContent();
    updateLegend(null);
  }
  function intraLegend(param) {
    const I = state.intra; const rows = I.rows;
    if (!rows.length) { $("legend").innerHTML = ""; return; }
    let idx = rows.length - 1;
    if (param && typeof param.time === "number") { const i = I.index.get(param.time); if (i != null) idx = i; }
    const r = rows[idx], k = state.data ? state.data.kindMeta : "price";
    const day = new Date(r.time * 1000).toISOString().slice(0, 10);
    const parts = [`<span>${day} ${hhmm(r.time)} (미국 동부) · ${SESS[r.session] || ""}</span>`,
      `시 <b>${fmtPrice(r.open, k)}</b>`, `고 <b>${fmtPrice(r.high, k)}</b>`, `저 <b>${fmtPrice(r.low, k)}</b>`, `종 <b>${fmtPrice(r.close, k)}</b>`];
    if (r.volume) parts.push(`거래량 <b>${nf0.format(r.volume)}</b>`);
    $("legend").innerHTML = parts.join("");
  }

  // ── lists ────────────────────────────────────────────────────────────
  function listItem(q, isStock) {
    const li = document.createElement("li");
    li.dataset.id = q.id; li.tabIndex = 0; li.setAttribute("role", "option");
    li.dataset.search = `${q.name} ${q.id} ${q.sector || ""} ${q.label || ""}`.toLowerCase();
    const badge = isStock && q.action && q.action !== "-"
      ? `<span class="badge ${q.action === "매수" ? "buy" : q.action === "매도" ? "sell" : "hold"}">${esc(q.action)}</span>` : "";
    const score = isStock && q.score != null ? `<span data-tip="모델+팩터 보정 5거래일 예상 수익률">${pct(q.score * 100, 1)}</span>` : "";
    const chg = q.kind === "rate" ? (q.change != null ? `${arrow(q.change)}${Math.abs(q.change).toFixed(3)}` : "") : pct(q.change_pct);
    li.innerHTML = `<span class="nm">${esc(q.name)}</span><span class="px">${fmtPrice(q.last, q.kind)}</span>
      <span class="sub">${esc(isStock ? q.id.replace(/\.(KS|KQ)$/, "") : q.id)}${q.extra ? ' <span class="own" data-tip="S&amp;P 500 밖에서 추가한 종목">추가</span>' : ""} ${badge} ${score}</span>
      <span class="chg ${dirClass(q.change)}">${chg}</span>`;
    li.addEventListener("click", () => select(q.id));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter") select(q.id); });
    return li;
  }
  function renderLists() {
    const u = state.universe;
    const sl = $("stock-list"), ml = $("market-list"), xl = $("macro-list");
    sl.innerHTML = ""; ml.innerHTML = ""; xl.innerHTML = "";
    (u.macro || []).forEach((m) => xl.appendChild(listItem(m, false)));
    u.stocks.forEach((s) => sl.appendChild(listItem(s, true)));
    $("stock-count").textContent = `(${u.stocks.length})`;
    renderSideLists();
    u.markets.forEach((m) => ml.appendChild(listItem(m, false)));
    $("sig-date").textContent = u.signal_date ? `· 신호 ${u.signal_date}` : "";
    $("asof").textContent = u.as_of ? `시세 기준일 ${u.as_of} (미국 거래일)` : "저장된 시세 없음";
    $("rel-btn").textContent = `${benchLabel()} 대비`;
    filterLists();
    if (state.current) document.querySelectorAll(".list li").forEach((li) => li.classList.toggle("on", li.dataset.id === state.current));
  }
  function filterLists() {
    const q = $("search").value.trim().toLowerCase();
    document.querySelectorAll(".list li").forEach((li) => { li.hidden = q && !li.dataset.search.includes(q); });
    document.querySelectorAll(".fold").forEach((b) => { $(b.dataset.fold).hidden = !q && b.getAttribute("aria-expanded") === "false"; });
    // A US ticker that is not in the list can be added as a trading target (S&P 500 밖 종목)
    const box = $("add-row"), t = q.toUpperCase().replace(/\./g, "-");
    const known = state.universe && (findQuote(t) || state.universe.stocks.some((x) => x.id === t));
    if (/^[A-Z][A-Z0-9-]{0,9}$/.test(t) && !known) {
      box.innerHTML = `<button id="btn-extra" data-tip="Yahoo에서 미국 상장 여부를 확인하고 universe/extra.csv에 넣습니다. 추가한 날부터 신호·모의매매·자동주문 대상이 됩니다.">＋ <b>${esc(t)}</b> 매매 대상에 추가</button>
        <button id="btn-extra-pick" data-tip="매매 대상에 넣고, 실계좌 예산 30%의 내 종목 칸에도 넣습니다 (200일 평균선 위일 때 보유).">＋ <b>${esc(t)}</b> 내 종목 칸에 추가</button><div class="note">S&amp;P 500 밖 미국 종목·ETF (최대 100개)</div>`;
      box.hidden = false;
      $("btn-extra").onclick = () => changeExtra("universe_add", t);
      $("btn-extra-pick").onclick = () => changePick("picks_add", t);
    } else {
      box.hidden = true;
    }
  }
  async function changeExtra(action, ticker) {
    const adding = action === "universe_add";
    if (!adding && !confirm(`${ticker}를 매매 대상에서 뺄까요? 보유 중이면 다음 자동 실행에서 매도합니다.`)) return;
    setStatus(adding ? `${ticker} 확인·시세 받는 중…` : `${ticker} 제외 중…`);
    try {
      const r = await api(`${action}?ticker=${encodeURIComponent(ticker)}`, { method: "POST" });
      setStatus(r.message, !r.ok);
      if (!r.ok) return;
      $("search").value = "";
      await loadUniverse();
      filterLists();
      if (adding && findQuote(r.ticker)) await select(r.ticker);
    } catch (e) { setStatus(e.message, true); }
  }
  async function changePick(action, ticker) {
    const adding = action === "picks_add";
    const msg = adding
      ? `${ticker}를 내 종목 칸에 넣을까요?\n실계좌 예산의 30% 칸에서, 이 종목이 200일 평균선 위에 있으면 다음 자동 실행부터 실제로 삽니다.`
      : `${ticker}를 내 종목 칸에서 뺄까요? 이 칸으로 산 주식은 다음 자동 실행에서 매도합니다.`;
    if (!confirm(msg)) return;
    setStatus(adding ? `${ticker} 확인 중…` : `${ticker} 빼는 중…`);
    try {
      const r = await api(`${action}?ticker=${encodeURIComponent(ticker)}`, { method: "POST" });
      setStatus(r.message, !r.ok);
      if (!r.ok) return;
      $("search").value = "";
      await loadUniverse();
      filterLists();
      state.account = null;
      if (findQuote(ticker)) await select(ticker);
      if (state.tab === "account") renderAccount();
    } catch (e) { setStatus(e.message, true); }
  }
  $("search").addEventListener("input", filterLists);
  const folded = new Set(JSON.parse(localStorage.getItem("stockai.folded") || "[]"));
  document.querySelectorAll(".fold").forEach((b) => {
    const apply = () => { const open = !folded.has(b.dataset.fold); b.setAttribute("aria-expanded", open); $(b.dataset.fold).hidden = !open; };
    apply();
    b.addEventListener("click", () => {
      if (folded.has(b.dataset.fold)) folded.delete(b.dataset.fold); else folded.add(b.dataset.fold);
      localStorage.setItem("stockai.folded", JSON.stringify([...folded]));
      apply();
    });
  });
  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
    const items = [...document.querySelectorAll(".list li")].filter((li) => !li.hidden);
    const i = items.findIndex((li) => li.dataset.id === state.current);
    const next = items[Math.max(0, Math.min(items.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)))];
    if (next) { e.preventDefault(); next.focus(); select(next.dataset.id); }
  });

  // ── toolbar ──────────────────────────────────────────────────────────
  $("ranges").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const was = state.range;
    state.range = b.dataset.range;
    $("ranges").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    if (state.range === "1D") { loadIntraday(); return; }
    if (was === "1D") { state.intra = null; renderChart(); return; }
    applyRange();
  });
  $("toggles").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    const k = b.dataset.toggle; state.toggles[k] = !state.toggles[k];
    b.classList.toggle("on", state.toggles[k]);
    if (state.range === "1D" && state.intra) renderIntraday(); else renderChart();
  });

  // ── tabs ─────────────────────────────────────────────────────────────
  document.querySelector(".tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    switchTab(b.dataset.tab);
  });
  function switchTab(name) {
    state.tab = name;
    document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x.dataset.tab === name));
    document.querySelectorAll(".tab-body").forEach((x) => { x.hidden = x.id !== `tab-${name}`; });
    renderTab();
  }
  function renderTab() {
    ({ account: renderAccount, market: renderMarket, coef: renderCoef, signal: renderSignal, news: renderNews })[state.tab]();
  }
  $("acct-pill").addEventListener("click", () => switchTab("account"));
  $("star").addEventListener("click", () => {
    if (!state.current) return;
    if (state.watch.has(state.current)) state.watch.delete(state.current); else state.watch.add(state.current);
    localStorage.setItem("stockai.watch", JSON.stringify([...state.watch]));
    const on = state.watch.has(state.current);
    $("star").textContent = on ? "★" : "☆"; $("star").setAttribute("aria-pressed", on ? "true" : "false");
    renderSideLists();
  });

  // ── 내 계좌 tab ──────────────────────────────────────────────────────
  const ST_CLASS = { 체결: "ok", 부분체결: "warn", 접수: "warn", 거부: "bad", 미전송: "bad" };
  const ST_ICON = { 체결: "✓", 부분체결: "◐", 접수: "…", 거부: "✕", 미체결: "○", 계획만: "✎", 미전송: "✕" };
  const chip = (st) => `<span class="chip ${ST_CLASS[st] || ""}">${ST_ICON[st] || ""} ${esc(st)}</span>`;
  const sideTxt = (side) => `<span class="${side === "BUY" ? "up" : "down"}">${side === "BUY" ? "▲ 매수" : "▼ 매도"}</span>`;
  const fmtTime = (iso) => {
    if (!iso) return "—";
    const t = new Date(iso);
    return isNaN(t) ? esc(iso) : t.toLocaleString("ko-KR", { month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit" });
  };
  let acctChart = null;

  async function loadAccount() {
    try { state.account = await api("account"); } catch (e) { state.account = null; }
    renderPill();
    renderSideLists();
    return state.account;
  }
  function renderPill() {
    const p = $("acct-pill"), a = state.account && state.account.live;
    if (!a || !a.connected) { p.hidden = true; return; }
    p.hidden = false;
    const r = a.pnl_pct == null ? 0 : a.pnl_pct * 100;
    p.innerHTML = `<span class="tag ${a.mode === "live" ? "live" : ""}">${a.mode === "live" ? "실계좌" : "모의투자"}</span><b>${money(a.total)}</b><span class="${dirClass(r)}">${arrow(r)} ${pct(r)}</span>`;
  }
  function renderSideLists() {
    const u = state.universe; if (!u) return;
    const hl = $("hold-list"), wl = $("watch-list");
    hl.innerHTML = ""; wl.innerHTML = "";
    const own = new Map();
    const A = state.account;
    if (A && A.live) A.live.holdings.forEach((h) => own.set(h.ticker, "실"));
    if (A && A.paper && A.paper.book) A.paper.book.positions.forEach((p) => own.set(p.ticker, own.has(p.ticker) ? "실·모" : "모"));
    for (const [t, who] of own) {
      const q = findQuote(t); if (!q) continue;
      const li = listItem(q, true);
      li.querySelector(".sub").insertAdjacentHTML("afterbegin", `<span class="own" data-tip="실 = 증권사 실계좌, 모 = 모의계좌">${who}</span>`);
      hl.appendChild(li);
    }
    $("hold-title").hidden = !own.size;
    for (const t of state.watch) { const q = findQuote(t); if (q) wl.appendChild(listItem(q, !!u.stocks.find((s) => s.id === t))); }
    $("watch-empty").hidden = state.watch.size > 0;
    if (state.current) document.querySelectorAll(".list li").forEach((li) => li.classList.toggle("on", li.dataset.id === state.current));
    filterLists();
  }

  function ordersTable(rows, withDate) {
    if (!rows.length) return `<div class="note">해당하는 주문이 없습니다.</div>`;
    let h = `<table class="tbl"><thead><tr>${withDate ? "<th>날짜</th>" : ""}<th>종목</th><th>구분</th><th class="r">수량</th><th class="r" data-tip="지정가 (체결되면 체결가)">가격</th><th>상태</th></tr></thead><tbody>`;
    for (const o of rows.slice(0, 200)) {
      const filled = o.filled_qty > 0;
      const why = o.reason ? ` data-tip="${esc(o.reason)}"` : "";
      h += `<tr class="click" data-id="${esc(o.ticker)}"${why}>${withDate ? `<td>${esc(o.date.slice(5))}</td>` : ""}<td>${esc(o.name)}${o.one_share_fill ? ' <span class="muted small" data-tip="소액 계좌 1주 채우기">1주</span>' : ""}</td><td>${sideTxt(o.side)}</td>
        <td class="r">${filled && o.filled_qty !== o.qty ? `${o.filled_qty}/${o.qty}` : o.qty}</td>
        <td class="r">${filled ? `<b>${fmtPrice(o.filled_price)}</b>` : `<span class="muted">≤</span>${fmtPrice(o.limit)}`}</td><td>${chip(o.status)}</td></tr>`;
    }
    return h + `</tbody></table>`;
  }
  const HIST = { all: () => true, filled: (o) => o.filled_qty > 0, open: (o) => ["거부", "미체결", "미전송", "접수", "부분체결"].includes(o.status), plan: (o) => o.status === "계획만" };

  function picksHtml(P) {
    if (!P) return "";
    const share = Math.round((P.share || 0) * 100);
    let h = `<div class="section-title"><span>내 종목 칸 · 실계좌 예산의 ${share}%${P.budget_usd ? ` (${money(P.budget_usd)})` : ""}</span>
      <span data-tip="종목 자신의 ${P.sma_days || 200}일 평균선 위에 있는 종목만, 고른 종목끼리 같은 금액으로 보유합니다. 오늘 주식 비중(하락장 방어)이 이 칸에도 곱해집니다.">${P.target_usd != null ? `오늘 목표 ${money(P.target_usd)}` : ""}</span></div>`;
    if (!P.rows || !P.rows.length) {
      return h + `<div class="note">비어 있습니다. 차트 제목 옆 <b>＋ 내 종목 칸</b>으로 종목을 넣으세요 (S&amp;P 500 밖 종목은 검색창에 티커 입력).
        비어 있는 동안은 예산 전부가 위의 전략을 따릅니다.</div>`;
    }
    for (const r of P.rows) {
      const gap = r.gap == null ? "" : ` · 평균선 대비 <b class="${dirClass(r.gap)}">${r.gap >= 0 ? "+" : ""}${(r.gap * 100).toFixed(1)}%</b>`;
      h += `<div class="pos click" data-id="${esc(r.ticker)}"><div><b>${esc(r.name)}</b><div class="muted small">${esc(r.ticker)} · ${r.close == null ? "시세 없음" : fmtPrice(r.close)}${r.sma == null ? "" : ` / ${P.sma_days || 200}일 평균 ${fmtPrice(r.sma)}`}${gap}</div></div>
        <div class="r"><span class="tag ${r.hold ? "up" : ""}">${r.hold ? "보유 대상" : "대기"}</span><div class="small muted">${esc(r.reason || "")}</div></div></div>`;
    }
    const cheap = P.budget_usd ? P.rows.filter((r) => r.close != null && r.close > P.budget_usd).map((r) => r.ticker) : [];
    if (cheap.length) h += `<div class="note">${cheap.map(esc).join(", ")}: 1주 가격이 칸 몫(${money(P.budget_usd)})보다 비싸 정수 주 주문으로는 살 수 없습니다.</div>`;
    h += `<div class="note">${P.as_of ? `${esc(P.as_of)} 종가 기준 · ` : ""}실제 주문은 다음 평일 미국장 자동 실행 때 정해집니다. 고른 종목에 대한 추천이 아니며 수익을 보장하지 않습니다.</div>`;
    return h;
  }
  function liveHtml(d) {
    const a = d.live, sig = d.signal || {};
    if (!a.connected) {
      return `<div class="note">아직 증권사 계좌 기록이 없습니다. GitHub Secrets에 한국투자증권 키를 넣고 Actions → broker를 실행한 뒤 <b>클라우드 동기화</b>를 누르면 잔고·주문이 여기에 보입니다 (docs/BROKER.md).</div>`;
    }
    const r = a.pnl_pct == null ? 0 : a.pnl_pct * 100;
    let h = `<div class="card acct-head">
      <div class="lbl"><span class="tag ${a.mode === "live" ? "live" : ""}">${a.mode === "live" ? "실계좌" : "모의투자"}</span> 한국투자증권 · 총 자산 <span class="muted">(전략 예산 ${money(a.budget_usd)})</span></div>
      <div class="big">${money(a.total)}</div>
      <div class="${dirClass(a.pnl)}">평가손익 ${a.pnl >= 0 ? "+" : ""}${money(a.pnl)} (${pct(r)})</div>
      <div class="muted small">마지막 조회 ${fmtTime(a.as_of)} · ${a.enabled ? "자동 주문 켜짐 (평일 00:05 한국시간)" : "⏸ 자동 주문 꺼짐"}</div></div>
      <div class="stats" style="margin-top:8px">
        <div class="card stat" data-tip="증권사가 알려 준 달러 주문가능금액 (마지막 실행의 주문 직전 기준)"><div class="lbl">주문가능 금액</div><div class="val">${money(a.buying_power)}</div></div>
        <div class="card stat"><div class="lbl">주식 평가금액</div><div class="val">${money(a.holdings_value)}</div></div>
        <div class="card stat"><div class="lbl">보유 종목</div><div class="val">${a.holdings.length}개</div></div>
        <div class="card stat" data-tip="하락장 방어와 뉴스 전망이 정한 오늘 주식 비중. 0%면 전부 현금으로 둡니다."><div class="lbl">오늘 주식 비중</div><div class="val">${sig.exposure == null ? "—" : Math.round(sig.exposure * 100) + "%"}</div></div>
      </div>`;
    const L = a.latest;
    const today = L ? a.orders.filter((o) => o.date === L.date) : [];
    h += `<div class="section-title"><span>오늘의 주문 · ${esc(L ? L.date : "—")} (미국 날짜)</span><span>${L ? esc(L.status) : ""}</span></div>`;
    if (L && L.errors && L.errors.length) h += `<div class="callout">⚠ 이상 주문 차단: ${L.errors.map(esc).join(" · ")}</div>`;
    if (today.length) h += ordersTable(today, false);
    else if (sig.exposure === 0) h += `<div class="note">🛡 하락장 방어가 주식 비중을 0%로 정해 <b>현금으로 대기</b>합니다. 주문 없음.</div>`;
    else h += `<div class="note">목표 보유와 같아 오늘은 주문할 것이 없습니다.</div>`;
    if (L && L.substituted && Object.keys(L.substituted).length) {
      h += `<div class="note">대체 매수: ${Object.entries(L.substituted).map(([x, y]) => `${esc(x)} → ${esc(y)}`).join(", ")} (1주가 예산보다 비싼 종목은 저렴한 ETF로 삽니다)</div>`;
    }
    h += defenseBox({ ...sig, exposure: sig.exposure ?? 0 });
    h += `<div class="section-title"><span>보유 종목</span><span>${a.holdings.length ? `원가 ${money(a.cost)}` : ""}</span></div>`;
    if (a.holdings.length) {
      for (const x of a.holdings) {
        h += `<div class="pos click" data-id="${esc(x.ticker)}"><div><b>${esc(x.name)}</b><div class="muted small">${esc(x.ticker)} · ${x.qty}주 · 평균 ${fmtPrice(x.avg_price)} → ${fmtPrice(x.price)}</div></div>
          <div class="r"><div>${money(x.value)}</div><div class="small ${dirClass(x.pnl)}">${x.pnl >= 0 ? "+" : ""}${money(x.pnl)} (${pct(x.pnl_pct == null ? null : x.pnl_pct * 100)})</div></div></div>`;
      }
    } else {
      h += `<div class="note">보유 종목이 없습니다 (전부 현금).</div>`;
    }
    h += picksHtml(d.picks);
    const pts = a.days.filter((x) => x.total != null);
    h += `<div class="section-title"><span>계좌 평가 추이</span><span>${pts.length}회 기록</span></div>`;
    h += pts.length >= 2 ? `<div class="mini-chart" id="acct-chart" aria-label="계좌 평가금액 추이"></div>` : `<div class="note">실행 기록이 2회 이상 쌓이면 그래프가 보입니다.</div>`;
    h += historyHtml(a.orders);
    return h;
  }
  function historyHtml(orders) {
    const segs = [["all", "전체"], ["filled", "체결"], ["open", "미체결·거부"], ["plan", "계획만"]];
    let h = `<div class="section-title"><span>주문·체결 내역</span><span>${orders.length}건</span></div>
      <div class="seg small" id="hist-seg" role="group" aria-label="내역 필터">${segs.map(([k, l]) => `<button data-f="${k}" class="${state.histFilter === k ? "on" : ""}">${l}</button>`).join("")}</div>`;
    return h + `<div style="margin-top:6px">${ordersTable(orders.filter(HIST[state.histFilter]), true)}</div>`;
  }
  function paperHtml(d) {
    const P = d.paper, b = P.book, S = P.summary || {};
    if (!b) return `<div class="note">모의계좌 장부가 없습니다.</div>`;
    const cap = P.capital || 0, pnl = b.equity - cap, ret = cap ? (b.equity / cap - 1) * 100 : null;
    const exc = S.excess_return == null ? null : S.excess_return * 100;
    let h = `<div class="card acct-head"><div class="lbl"><span class="tag">모의</span> 모의계좌 · 총 자산 <span class="muted">(시작 ${money(cap)})</span></div>
      <div class="big">${money(b.equity)}</div><div class="${dirClass(pnl)}">누적 손익 ${pnl >= 0 ? "+" : ""}${money(pnl)} (${pct(ret)})</div>
      <div class="muted small">${S.started_at ? `${esc(S.started_at)} ~ ${esc(b.last_processed_date || "")}` : "첫 체결 대기 중"} · 같은 알고리즘, 소수점 주문</div></div>
      <div class="stats" style="margin-top:8px">
        <div class="card stat"><div class="lbl">현금</div><div class="val">${money(b.cash)}</div></div>
        <div class="card stat"><div class="lbl">보유 종목</div><div class="val">${b.positions.length}개</div></div>
        <div class="card stat" data-tip="같은 날 같은 금액으로 SPY만 샀을 때와의 차이"><div class="lbl">SPY 대비</div><div class="val ${dirClass(exc)}">${exc == null ? "—" : `${arrow(exc)} ${pct(exc)}`}</div></div>
        <div class="card stat"><div class="lbl">최대 낙폭</div><div class="val">${S.max_drawdown == null ? "—" : pct(S.max_drawdown * 100)}</div></div></div>`;
    h += `<div class="section-title"><span>보유 종목</span></div>`;
    if (b.positions.length) {
      for (const x of b.positions) {
        const v = x.shares * (x.last_price || x.entry_price), pl = x.shares * ((x.last_price || x.entry_price) - x.entry_price);
        h += `<div class="pos click" data-id="${esc(x.ticker)}"><div><b>${esc(x.name)}</b><div class="muted small">${esc(x.ticker)} · ${(+x.shares).toFixed(4).replace(/\.?0+$/, "")}주 · 평균 ${fmtPrice(x.entry_price)} → ${fmtPrice(x.last_price)}</div></div>
          <div class="r"><div>${money(v)}</div><div class="small ${dirClass(pl)}">${pl >= 0 ? "+" : ""}${money(pl)}</div></div></div>`;
      }
    } else {
      h += `<div class="note">보유 종목이 없습니다 (전부 현금).</div>`;
    }
    h += `<div class="section-title"><span>평가 추이 (시작 = 100)</span></div>`;
    h += P.equity.length >= 2 ? `<div class="mini-chart" id="acct-chart"></div><div class="note" id="acct-note"></div>` : `<div class="note">정산 기록이 2일 이상 쌓이면 그래프가 보입니다.</div>`;
    h += `<div class="section-title"><span>매매 내역</span><span>${P.trades.length}건</span></div>`;
    if (P.trades.length) {
      h += `<table class="tbl"><thead><tr><th>날짜</th><th>종목</th><th>구분</th><th class="r">수량</th><th class="r">체결가</th><th class="r">실현손익</th></tr></thead><tbody>`;
      for (const t of P.trades) {
        h += `<tr class="click" data-id="${esc(t.ticker)}"><td>${esc(String(t.date).slice(5))}</td><td>${esc(t.name)}</td><td>${sideTxt(t.side)}</td><td class="r">${(+t.shares).toFixed(3).replace(/\.?0+$/, "")}</td><td class="r">${fmtPrice(t.price)}</td><td class="r ${dirClass(t.pnl)}">${t.side === "SELL" ? money(t.pnl) : ""}</td></tr>`;
      }
      h += `</tbody></table>`;
    } else {
      h += `<div class="note">아직 매매가 없습니다.</div>`;
    }
    return h;
  }
  function lineChart(host, lines, opts = {}) {
    if (acctChart) { acctChart.remove(); acctChart = null; }
    acctChart = LW.createChart(host, {
      autoSize: true, layout: { background: { type: "solid", color: COLORS.surface }, textColor: COLORS.text, fontSize: 10, attributionLogo: false },
      grid: { vertLines: { visible: false }, horzLines: { color: COLORS.grid } }, rightPriceScale: { borderColor: COLORS.axis },
      timeScale: { borderColor: COLORS.axis }, handleScroll: false, handleScale: false,
      localization: { locale: "ko-KR", dateFormat: "yyyy-MM-dd" },
    });
    lines.forEach((l, i) => {
      const s = acctChart.addSeries(LW.LineSeries, { color: l.color, lineWidth: 2, priceLineVisible: false, title: l.title,
        priceFormat: { type: "price", precision: opts.precision ?? 2, minMove: opts.precision === 1 ? 0.1 : 0.01 } });
      s.setData(l.data);
      if (i === 0 && opts.zero) s.createPriceLine({ price: 0, color: "#9c9c9c", lineWidth: 1, lineStyle: LW.LineStyle.Dashed, axisLabelVisible: false });
    });
    acctChart.timeScale().fitContent();
    return acctChart;
  }
  async function renderAccount() {
    const el = $("tab-account");
    const d = await loadAccount();
    if (!d) { el.innerHTML = `<div class="note">계좌 기록을 불러오지 못했습니다.</div>`; return; }
    el.innerHTML = `<div class="seg acct-seg" role="group" aria-label="계좌 선택">
        <button data-acct="live" class="${state.acct === "live" ? "on" : ""}">실계좌 · 한국투자</button>
        <button data-acct="paper" class="${state.acct === "paper" ? "on" : ""}">모의계좌</button></div>` + (state.acct === "live" ? liveHtml(d) : paperHtml(d));
    el.querySelectorAll("[data-acct]").forEach((b) => b.addEventListener("click", () => { state.acct = b.dataset.acct; renderAccount(); }));
    el.querySelectorAll("#hist-seg button").forEach((b) => b.addEventListener("click", () => { state.histFilter = b.dataset.f; renderAccount(); }));
    el.querySelectorAll(".click[data-id]").forEach((x) => x.addEventListener("click", () => { if (findQuote(x.dataset.id)) select(x.dataset.id); }));
    const host = $("acct-chart");
    if (!host) return;
    if (state.acct === "live") {
      const pts = d.live.days.filter((x) => x.total != null).reverse();
      lineChart(host, [{ title: "계좌", color: COLORS.line, data: pts.map((x) => ({ time: x.date, value: x.total })) }]);
    } else {
      const P = d.paper, base = P.capital || P.equity[0].equity;
      const lines = [{ title: "모의계좌", color: COLORS.line, data: P.equity.map((r) => ({ time: r.date, value: 100 * r.equity / base })) }];
      const wb = P.equity.filter((r) => r.bench != null && r.bench !== "");
      if (wb.length) lines.push({ title: "SPY 보유", color: COLORS.bench, data: wb.map((r) => ({ time: r.date, value: 100 * r.bench / base })) });
      lineChart(host, lines, { precision: 1 });
      $("acct-note").innerHTML = `<i class="key" style="--c:${COLORS.line}"></i> 모의계좌 &nbsp; <i class="key" style="--c:${COLORS.bench}"></i> SPY만 보유 (같은 날·같은 금액)`;
    }
  }

  // ── 시장 tab ─────────────────────────────────────────────────────────
  async function renderMarket() {
    const el = $("tab-market");
    try {
      const d = await api("dashboard");
      const comps = Object.entries(d.composites || {});
      let html = `<div class="section-title"><span>대표 복합 지표 (0~100, 50 = 3년 평균 수준)</span></div>`;
      if (!comps.length) html += `<div class="note">계수 파일이 없습니다. <code>stockai coefficients</code> 실행 또는 클라우드 동기화 후 표시됩니다.</div>`;
      for (const [id, c] of comps) {
        const v = c.value ?? 0;
        const risky = id === "macro_risk" || id === "rate_pressure";
        const cls = risky && v >= 80 ? "crit" : risky && v >= 65 ? "hot" : "";
        const parts = (c.components || []).map((p) => `${esc(p.label)} ${p.z == null ? "—" : (p.z * p.sign > 0 ? "+" : "") + (p.z).toFixed(1) + "σ"}`).join(" · ");
        const ch = c.change_20d;
        html += `<div class="card comp" data-sel="composite:${esc(id)}" tabindex="0" data-tip="클릭하면 왼쪽 큰 차트에 전체 흐름"><div class="row1"><span>${esc(c.label)}</span><span class="score">${v.toFixed(0)}</span></div>
          <div class="meter ${cls}" role="meter" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${v.toFixed(0)}" aria-label="${esc(c.label)}"><span style="width:${Math.max(2, v)}%"></span></div>
          <div class="desc">${esc(c.description)}${ch != null ? ` · 20일 변화 ${ch > 0 ? "+" : ""}${ch.toFixed(1)}` : ""}${cls ? ` · <b>${cls === "crit" ? "⚠ 매우 높음" : "▲ 높음"}</b>` : ""}</div>
          ${d.composite_history[id] ? spark(d.composite_history[id], "#9c9c9c") : ""}
          <div class="parts" data-tip="각 구성요소의 현재 표준화 점수(σ). 부호는 지표 방향 기준">${parts}</div></div>`;
      }
      html += `<div class="section-title"><span>주요 시장 지표</span><span>클릭하면 차트</span></div><div class="grid2">`;
      for (const t of d.tiles) {
        html += `<div class="card tile" data-id="${esc(t.id)}" tabindex="0"><div class="lbl">${esc(t.label)}</div>
          <div class="val num">${fmtPrice(t.last, t.kind)}</div><div class="chg ${dirClass(t.change)}">${changeText(t)}</div>
          ${spark(t.spark, "#9c9c9c")}<div class="lbl">${esc(t.date || "")}</div></div>`;
      }
      html += `</div><div class="note">스파크라인: 최근 60거래일. 금리는 %p 변화로 표시합니다.</div>`;
      el.innerHTML = html;
      el.querySelectorAll(".tile").forEach((t) => t.addEventListener("click", () => select(t.dataset.id)));
      el.querySelectorAll("[data-sel]").forEach((t) => t.addEventListener("click", () => select(t.dataset.sel)));
    } catch (e) { el.innerHTML = `<div class="note">불러오기 실패: ${esc(e.message)}</div>`; }
  }

  // ── 계수 tab ─────────────────────────────────────────────────────────
  function dbar(v, maxAbs, label, tipHtml) {
    const w = Math.min(36, Math.abs(v) / (maxAbs || 1) * 36);
    const pos = v >= 0;
    const fill = pos ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`;
    const vpos = pos ? `left:calc(50% + ${w}% + 4px)` : `right:calc(50% + ${w}% + 4px)`;
    return `<div class="dbar" data-tip="${esc(tipHtml)}"><div class="axis"></div><div class="fill ${pos ? "pos" : "neg"}" style="${fill}"></div><div class="v" style="${vpos}">${label}</div></div>`;
  }
  let coefKeep = null;  // stock whose factors are shown while a factor's series is in the big chart
  async function renderCoef() {
    const el = $("tab-coef");
    if (!state.current) { el.innerHTML = ""; return; }
    if (coefKeep && findQuote(state.current) && !state.universe.stocks.some((x) => x.id === state.current)) {
      return;  // a factor series was opened from this tab: keep showing the stock's factors
    }
    coefKeep = null;
    try {
      const [d, H] = await Promise.all([api(`coefficients?id=${encodeURIComponent(state.current)}`),
        api(`coef_history?id=${encodeURIComponent(state.current)}`).catch(() => ({ snapshots: [], betas: null }))]);
      if (!d.available) { el.innerHTML = `<div class="note">계수 파일이 없습니다. <code>stockai coefficients</code>를 실행하거나 클라우드 동기화를 하세요.</div>`; return; }
      const f = d.factors || {}; const st = d.state; const s = d.stock;
      let html = "";
      if (s) {
        const betas = Object.entries(s.betas);
        const maxAbs = Math.max(...betas.map(([, v]) => Math.abs(v)), 0.01);
        html += `<div class="section-title"><span>팩터 민감도 β — ${esc(s.name)}</span><span>최근 ${s.obs}거래일</span></div>
          <div class="note" style="margin-top:0">팩터가 평소 하루 변동폭(1σ)만큼 움직일 때 이 종목의 하루 수익률 반응(%). 다른 팩터는 고정한 릿지 회귀 값입니다.</div>
          <div class="bars" style="margin-top:8px">`;
        for (const [fid, b] of betas.sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))) {
          const fi = f[fid] || {};
          const tipHtml = `<b>${esc(fi.label || fid)}</b><br>1σ = ${fi.sigma_daily ?? "—"}${fi.unit === "pp" ? "%p" : "%"} / 일 (${esc(fi.series_label || "")})<br>β ${b > 0 ? "+" : ""}${b.toFixed(3)}% · 단순상관 ${(s.corr[fid] ?? 0).toFixed(2)}`;
          html += `<div class="bl${fi.series ? " click" : ""}"${fi.series ? ` data-sel="${esc(fi.series)}"` : ""}>${esc(fi.label || fid)}</div>${dbar(b, maxAbs, `${b > 0 ? "+" : ""}${b.toFixed(2)}`, tipHtml)}`;
        }
        html += `</div><div class="note">설명력 R² <b>${(s.r2 * 100).toFixed(0)}%</b> · 거시로 설명되지 않는 하루 변동 ${s.resid_vol_daily_pct}% · 기준일 ${esc(s.window_end)}. 빨강 = 같이 오름, 파랑 = 반대로 움직임.</div>`;
      } else if (H.betas) {
        html += `<div class="note">${esc(state.current)}의 오늘 민감도는 다음 클라우드 계수 계산(매일) 뒤 표시됩니다. 아래는 이 PC에 있는 시세로 계산한 추이입니다.</div>`;
      } else {
        html += `<div class="note">${esc(state.current)}: 지수·거시 지표에는 종목 민감도가 없습니다. 종목을 선택하세요.</div>`;
      }
      const sty = d.style, sm = d.style_meta;
      if (sty && sm && sm.factors) {
        const rank = sty.rank ? `복합 ${sty.rank}위 / ${sty.n}종목` : "";
        html += `<div class="section-title"><span>문헌 팩터 점수 — S&amp;P 500 안 백분위</span><span>${esc(sm.as_of || "")} 종가 기준${rank ? " · " + rank : ""}</span></div>
          <div class="note" style="margin-top:0">50 = 중간, 100 = 그 논문 기준으로 가장 매력적인 쪽 (예: 저변동성 90 = 변동성이 낮은 상위 10%). 마우스를 올리면 정의·값·근거 문헌을 봅니다.</div>
          <div class="bars" style="margin-top:8px">`;
        for (const [fid, meta] of Object.entries(sm.factors)) {
          const p = sty.pct[fid];
          if (p == null) continue;
          const tipHtml = `<b>${esc(meta.label)}</b> · ${esc((sm.groups || {})[meta.group] || meta.group)}<br>${esc(meta.definition)}<br>현재 값: ${esc((sty.value || {})[fid] || "—")}<br><i>${esc(meta.reference)}</i>`;
          html += `<div class="bl">${esc(meta.label)}</div>${dbar(p - 50, 50, String(Math.round(p)), tipHtml)}`;
        }
        const grp = Object.entries(sty.groups || {}).filter(([g, v]) => v != null && (sm.composite_groups || []).includes(g))
          .map(([g, v]) => `${esc((sm.groups || {})[g] || g)} ${Math.round(v)}`).join(" · ");
        html += `</div><div class="note">스타일 묶음 백분위: ${grp || "—"} · 4개 스타일 균등 복합 <b>${sty.composite == null ? "—" : Math.round(sty.composite)}</b>. 매매는 이 점수를 바로 쓰지 않고, 주간 연구 토너먼트가 표본 밖 성과로 채택한 전략만 따릅니다.</div>`;
      }
      if (H.betas && H.betas.dates.length >= 2) {
        html += `<div class="section-title"><span>민감도 β 변화 — 영향 큰 3개 팩터</span><span data-tip="최근 ${H.betas.window}거래일 릿지 회귀를 ${H.betas.step}거래일마다 다시 계산">월 1회 재계산 · ${H.betas.dates.length}개 시점</span></div>
          <div class="mini-chart" id="beta-chart" aria-label="팩터 민감도 추이"></div><div class="note" id="beta-note"></div>`;
      }
      html += `<div class="section-title"><span>뉴스 반영 팩터 전망 (2일마다 조정)</span><span>${d.last_adjusted_at ? esc(d.last_adjusted_at.slice(0, 16).replace("T", " ")) + " UTC" : "조정 이력 없음"}</span></div>`;
      if (st) {
        const contrib = (d.signal && d.signal.contributions) || {};
        const snaps = H.snapshots || [];
        const prev = snaps.length >= 2 ? snaps[snaps.length - 2] : null;
        html += `<table class="tbl coef-tbl"><thead><tr><th>팩터</th><th class="r" data-tip="-1(하락 예상) ~ +1(상승 예상), 예측기간 표준편차 단위">전망</th><th class="r" data-tip="직전 조정 대비 전망 변화">변화</th><th data-tip="조정할 때마다의 전망 (${snaps.length}회 기록)">추이</th><th class="r" data-tip="이 종목 오늘 점수에 대한 기여(5일 수익률 %)">기여</th></tr></thead><tbody>`;
        for (const [fid, v] of Object.entries(st.factors)) {
          const c = contrib[fid];
          const p0 = prev && prev.factors[fid] ? prev.factors[fid].outlook : null;
          const dv = p0 == null ? null : v.outlook - p0;
          const series = snaps.map((x) => (x.factors[fid] ? x.factors[fid].outlook : null));
          const ser = (f[fid] || {}).series;
          html += `<tr${ser ? ` class="click" data-sel="${esc(ser)}"` : ""} data-tip="β 배수 ${v.multiplier.toFixed(2)}${v.rationale ? " · " + esc(v.rationale.slice(0, 300)) : ""}${ser ? " · 클릭하면 큰 차트" : ""}"><td>${esc((f[fid] || {}).label || fid)}</td>
            <td class="r ${dirClass(v.outlook)}">${v.outlook > 0 ? "+" : ""}${v.outlook.toFixed(2)}</td>
            <td class="r delta ${dirClass(dv)}">${dv == null || Math.abs(dv) < 0.005 ? "—" : `${arrow(dv)}${Math.abs(dv).toFixed(2)}`}</td>
            <td>${spark(series, COLORS.line) || '<span class="muted small">—</span>'}</td>
            <td class="r ${dirClass(c)}">${c == null ? "—" : pct(c * 100)}</td></tr>`;
        }
        const ro = (H.snapshots || []).map((x) => x.risk_off);
        html += `</tbody></table><div class="note">위험회피 수준 <b>${(st.risk_off * 100).toFixed(0)}%</b> → 투자 비중 ${(d.exposure * 100).toFixed(0)}%. 행에 마우스를 올리면 근거를 봅니다.${ro.length >= 2 ? ` 위험회피 추이 <span style="display:inline-block;width:80px;vertical-align:middle">${spark(ro, COLORS.ma5)}</span>` : ""} 조정 이력은 outputs/coefficients/CHANGELOG.md에도 남습니다.</div>`;
      } else {
        html += `<div class="note">아직 조정된 상태가 없습니다 (모든 전망 0, 배수 1).</div>`;
      }
      const imp = d.model && d.model.family_importance;
      if (imp && imp.families) {
        const fam = Object.entries(imp.families);
        const max = Math.max(...fam.map(([, v]) => v.ic_drop), 1e-6);
        html += `<div class="section-title"><span>모델이 의존하는 데이터 그룹</span><span data-tip="가장 최근 검증 구간(약 6개월)의 일별 순위상관 평균. 전체 표본 외 결과는 신호 탭 경고 참고">최근 검증구간 IC ${imp.base_ic.toFixed(3)}</span></div><div class="bars">`;
        for (const [name, v] of fam) {
          const w = Math.max(0, v.ic_drop) / max * 85;
          html += `<div class="bl">${esc(name)}</div><div class="hbar" data-tip="이 그룹을 섞으면 예측력(IC)이 ${v.ic_drop.toFixed(4)} 감소 · 피처 ${v.features}개"><div class="fill" style="width:${w}%"></div><div class="v" style="left:calc(${w}% + 4px)">${v.ic_drop.toFixed(4)}</div></div>`;
        }
        html += `</div><div class="note">값이 음수/0이면 해당 그룹은 최근 검증 구간에서 예측에 도움이 되지 않았다는 뜻입니다.</div>`;
      }
      el.innerHTML = html;
      el.querySelectorAll("[data-sel]").forEach((x) => x.addEventListener("click", () => {
        if (findQuote(x.dataset.sel)) { coefKeep = state.current; select(x.dataset.sel); }
      }));
      drawBetas(H.betas, f);
    } catch (e) { el.innerHTML = `<div class="note">불러오기 실패: ${esc(e.message)}</div>`; }
  }
  let betaChart = null;
  function drawBetas(B, f) {
    const host = $("beta-chart");
    if (betaChart) { betaChart.remove(); betaChart = null; }
    if (!host || !B) return;
    const last = (k) => Math.abs(B.betas[k][B.betas[k].length - 1] || 0);
    const top = Object.keys(B.betas).sort((a, b) => last(b) - last(a)).slice(0, 3);
    const colors = [COLORS.line, COLORS.ma5, COLORS.ma20];
    betaChart = LW.createChart(host, {
      autoSize: true, layout: { background: { type: "solid", color: COLORS.surface }, textColor: COLORS.text, fontSize: 10, attributionLogo: false },
      grid: { vertLines: { visible: false }, horzLines: { color: COLORS.grid } }, rightPriceScale: { borderColor: COLORS.axis },
      timeScale: { borderColor: COLORS.axis }, handleScroll: false, handleScale: false,
      localization: { locale: "ko-KR", dateFormat: "yyyy-MM-dd" },
    });
    top.forEach((fid, i) => {
      const ser = betaChart.addSeries(LW.LineSeries, { color: colors[i], lineWidth: 2, priceLineVisible: false,
        title: (f[fid] || {}).label || fid, priceFormat: { type: "price", precision: 2, minMove: 0.01 } });
      ser.setData(B.dates.map((t, j) => ({ time: t, value: B.betas[fid][j] })).filter((p) => p.value != null));
      if (i === 0) ser.createPriceLine({ price: 0, color: "#9c9c9c", lineWidth: 1, lineStyle: LW.LineStyle.Dashed, axisLabelVisible: false });
    });
    betaChart.timeScale().fitContent();
    $("beta-note").innerHTML = top.map((fid, i) => `<i class="key" style="--c:${colors[i]}"></i> ${esc((f[fid] || {}).label || fid)}`).join(" &nbsp; ")
      + ` · 0 위 = 팩터가 오를 때 같이 오름 (팩터 1σ당 하루 %)`;
  }

  // ── 빠른 모의매매 (금액·기간·전략 → 과거 시세로 계좌 가치 변화) ─────────────────
  const SIM_PRESETS = [["1m", "최근 1개월"], ["3m", "최근 3개월"], ["6m", "최근 6개월"], ["1y", "최근 1년"], ["3y", "최근 3년"],
    ["5y", "최근 5년"], ["10y", "최근 10년"], ["all", "전체 (2005~)"], ["gfc", "2008 금융위기 (2007-10 ~ 2009-12)"],
    ["covid", "2020 코로나 급락 (2020-01 ~ 2020-12)"], ["y2022", "2022 하락장 (2022-01 ~ 2022-12)"], ["custom", "직접 지정"]];
  const SIM_FIXED = { gfc: ["2007-10-01", "2009-12-31"], covid: ["2020-01-01", "2020-12-31"], y2022: ["2022-01-01", "2022-12-31"] };
  state.sim = { preset: "1y", strategy: "champion", defense: true, capital: null, start: "", end: "", result: null, opts: null, busy: false };
  let simChart = null;

  function simRange(o) {
    const S = state.sim;
    if (S.preset === "custom") return [S.start || o.first, S.end || o.last];
    if (SIM_FIXED[S.preset]) return SIM_FIXED[S.preset];
    if (S.preset === "all") return [o.first, o.last];
    const n = parseInt(S.preset, 10), d = new Date(`${o.last}T00:00:00Z`);
    if (S.preset.endsWith("m")) d.setUTCMonth(d.getUTCMonth() - n); else d.setUTCFullYear(d.getUTCFullYear() - n);
    return [d.toISOString().slice(0, 10), o.last];
  }
  async function simHtml() {
    const S = state.sim;
    if (!S.opts) { try { S.opts = await api("sim_options"); } catch (e) { return ""; } }
    const o = S.opts;
    if (S.capital == null) S.capital = o.capital;
    if (!o.strategies.find((x) => x.id === S.strategy && x.ok)) S.strategy = (o.strategies.find((x) => x.ok) || {}).id;
    const [a, b] = simRange(o);
    let h = `<div class="section-title"><span>⚡ 빠른 모의매매</span><span>과거 시세로 몇 초 만에 계산</span></div>
      <div class="card" style="padding:10px 12px"><div class="sim-form">
        <label>금액 (달러)<input id="sim-capital" type="number" min="10" step="100" value="${S.capital}"></label>
        <label>기간<select id="sim-preset">${SIM_PRESETS.map(([k, l]) => `<option value="${k}"${k === S.preset ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        <label${S.preset === "custom" ? "" : " hidden"}>시작<input id="sim-start" type="date" min="${o.first}" max="${o.last}" value="${a}"></label>
        <label${S.preset === "custom" ? "" : " hidden"}>끝<input id="sim-end" type="date" min="${o.first}" max="${o.last}" value="${b}"></label>
        <label class="wide">전략<select id="sim-strategy">${o.strategies.map((x) => `<option value="${x.id}"${x.id === S.strategy ? " selected" : ""}${x.ok ? "" : " disabled"}>${esc(x.label)}</option>`).join("")}</select></label>
        <label class="chk wide" data-tip="실계좌와 같은 규칙: S&amp;P 500이 200일선 아래로 내려가거나 변동성이 커지면 주식 비중을 줄입니다. 끄면 무조건 보유"><input id="sim-defense" type="checkbox"${S.defense ? " checked" : ""}> 하락장 방어 적용 (실계좌와 같은 규칙)</label>
        <button class="sim-run" id="sim-run"${S.busy ? " disabled" : ""}>${S.busy ? "계산 중…" : `▶ 실행 <span style="font-weight:400;font-size:11px">${esc(a)} ~ ${esc(b)}</span>`}</button>
      </div></div>`;
    const R = S.result;
    if (R && R.error) h += `<div class="callout">⚠ ${esc(R.error)}</div>`;
    else if (R) h += simResultHtml(R);
    return h;
  }
  function simResultHtml(R) {
    const M = R.summary, p = (v) => (v == null ? null : v * 100);
    const exc = M.bench_return == null ? null : p(M.return - M.bench_return);
    let h = `<div class="stats" style="margin-top:8px">
      <div class="card stat" data-tip="${esc(R.start)} 시작 ${money(R.capital)} → ${esc(R.end)}"><div class="lbl">최종 금액</div><div class="val">${money(M.end_value)}</div><div class="small ${dirClass(M.return)}">${arrow(M.return)} ${pct(p(M.return))}</div></div>
      <div class="card stat" data-tip="같은 날 같은 금액으로 SPY만 샀을 때 (방어 없음)"><div class="lbl">SPY만 샀다면</div><div class="val">${money(M.bench_end)}</div><div class="small ${dirClass(M.bench_return)}">${pct(p(M.bench_return))} · 차이 <b class="${dirClass(exc)}">${pct(exc)}</b></div></div>
      <div class="card stat" data-tip="고점 대비 가장 크게 빠졌던 폭. 하락장 방어의 핵심 지표"><div class="lbl">최대 낙폭</div><div class="val">${pct(p(M.max_drawdown), 1)}</div><div class="small muted">SPY ${pct(p(M.bench_max_drawdown), 1)}</div></div>
      <div class="card stat" data-tip="수수료·슬리피지 합계 / 입금 때 환전 비용 / 세후 배당"><div class="lbl">매매 ${M.trades}회</div><div class="val">${money(M.fees + M.fx_cost)}</div><div class="small muted">비용 · 배당 +${money(M.dividends)}</div></div></div>`;
    h += `<div class="mini-chart" id="sim-chart" aria-label="모의매매 계좌 가치 추이"></div>
      <div class="note"><i class="key" style="--c:${COLORS.line}"></i> 이 전략 &nbsp; <i class="key" style="--c:${COLORS.bench}"></i> SPY만 보유 &nbsp; <i class="key" style="--c:${COLORS.ma20}"></i> 주식 비중(아래)
      · 평균 주식 비중 ${Math.round(M.avg_exposure * 100)}%${M.cagr != null ? ` · 연환산 ${pct(p(M.cagr), 1)} (SPY ${pct(p(M.bench_cagr), 1)})` : ""}${M.end_krw ? ` · 원화 환산 ₩${Math.round(M.end_krw).toLocaleString()}` : ""}.
      ${R.fractional ? "소수점 주문 기준 (실계좌는 정수 주)." : ""} 실제 수수료·환전 스프레드·세후 배당을 반영했지만 과거 결과가 미래 수익을 보장하지 않습니다.</div>`;
    if (R.trades.length) {
      h += `<details class="sim-trades"><summary class="muted small">매매 내역 ${R.trades.length}건 보기 (최근 순)</summary><table class="tbl"><thead><tr><th>날짜</th><th>종목</th><th>구분</th><th class="r">가격</th><th class="r">실현손익</th></tr></thead><tbody>`;
      for (const t of R.trades.slice(0, 120)) {
        h += `<tr><td>${esc(t.date)}</td><td>${esc(t.name || t.ticker)}</td><td>${sideTxt(t.side)}</td><td class="r">${fmtPrice(t.price)}</td><td class="r ${dirClass(t.pnl)}">${t.side === "SELL" ? money(t.pnl) : ""}</td></tr>`;
      }
      h += `</tbody></table></details>`;
    }
    return h;
  }
  function bindSim() {
    const S = state.sim, el = $("tab-signal");
    if (!$("sim-run")) return;
    const readForm = () => {
      S.capital = parseFloat($("sim-capital").value) || S.capital;
      S.preset = $("sim-preset").value; S.strategy = $("sim-strategy").value; S.defense = $("sim-defense").checked;
      S.start = $("sim-start").value; S.end = $("sim-end").value;
    };
    const refreshForm = async () => {  // re-render only the form part so the run button shows the dates
      readForm();
      const keep = el.scrollTop;
      await renderSignal();
      el.scrollTop = keep;
    };
    ["sim-preset", "sim-strategy"].forEach((id) => $(id).addEventListener("change", refreshForm));
    ["sim-start", "sim-end", "sim-capital", "sim-defense"].forEach((id) => $(id).addEventListener("change", readForm));
    $("sim-run").addEventListener("click", async () => {
      readForm();
      const [a, b] = simRange(S.opts);
      S.busy = true; $("sim-run").disabled = true; $("sim-run").textContent = "계산 중…";
      try {
        const qs = new URLSearchParams({ start: a, end: b, capital: S.capital, strategy: S.strategy, defense: S.defense ? "1" : "0" });
        S.result = await api(`simulate?${qs}`);
      } catch (e) { S.result = { error: e.message }; }
      S.busy = false;
      const keep = el.scrollTop;
      await renderSignal();
      el.scrollTop = keep;
    });
    drawSim();
  }
  function drawSim() {
    const host = $("sim-chart"), R = state.sim.result;
    if (simChart) { simChart.remove(); simChart = null; }
    if (!host || !R || R.error) return;
    simChart = LW.createChart(host, {
      autoSize: true, layout: { background: { type: "solid", color: COLORS.surface }, textColor: COLORS.text, fontSize: 10, attributionLogo: false,
        panes: { separatorColor: "#303030" } },
      grid: { vertLines: { visible: false }, horzLines: { color: COLORS.grid } }, rightPriceScale: { borderColor: COLORS.axis },
      timeScale: { borderColor: COLORS.axis }, localization: { locale: "ko-KR", dateFormat: "yyyy-MM-dd" },
    });
    const pf = { type: "price", precision: 0, minMove: 1 };
    const b = simChart.addSeries(LW.LineSeries, { color: COLORS.bench, lineWidth: 2, priceLineVisible: false, title: "SPY", priceFormat: pf });
    b.setData(R.equity.filter((r) => r.bench != null).map((r) => ({ time: r.date, value: r.bench })));
    const s = simChart.addSeries(LW.LineSeries, { color: COLORS.line, lineWidth: 2, priceLineVisible: false, title: "전략", priceFormat: pf });
    s.setData(R.equity.map((r) => ({ time: r.date, value: r.equity })));
    s.createPriceLine({ price: R.capital, color: "#9c9c9c", lineWidth: 1, lineStyle: LW.LineStyle.Dashed, axisLabelVisible: false, title: "시작" });
    const x = simChart.addSeries(LW.AreaSeries, { lineColor: COLORS.ma20, topColor: "rgba(0,168,136,.35)", bottomColor: "rgba(0,168,136,.05)",
      lineWidth: 1, priceLineVisible: false, lastValueVisible: false, priceFormat: { type: "percent", precision: 0, minMove: 1 } }, 1);
    x.setData(R.equity.map((r) => ({ time: r.date, value: Math.round(r.exposure * 100) })));
    const panes = simChart.panes(); if (panes[1]) panes[1].setHeight(50);
    simChart.timeScale().fitContent();
  }

  // ── 신호·모의매매 tab ────────────────────────────────────────────────
  let miniChart = null;
  function defenseBox(sig) {
  const g = sig.defense;
  if (!g || !g.enabled || g.sma == null) return "";
  const down = g.trend === "하락", m = g.multiplier ?? 1;
  const ne = sig.news_exposure == null ? null : Math.round(sig.news_exposure * 100);
  const vol = g.vol == null ? "" : ` · 최근 변동성 ${(g.vol * 100).toFixed(0)}% (목표 ${(g.vol_target * 100).toFixed(0)}%)`;
  const share = g.trend_share ?? 0;  // stock share kept in a downtrend (config risk_off_exposure)
  const head = down ? (m < 0.005 ? "🛡 하락장 방어 작동 — 주식 비중 0%, 현금 보유" : `🛡 하락장 방어 작동 — 주식 비중 ×${m.toFixed(2)}로 축소, 나머지 현금`)
    : m < 0.999 ? `🛡 하락장 방어: 변동성이 커서 주식 비중 ×${m.toFixed(2)}` : "🛡 하락장 방어: 상승 추세 유지 (정상 운용)";
  const rule = share > 0 ? `아래면 주식 비중을 ${Math.round(share * 100)}%로 줄이고` : "아래면 주식을 모두 팔고 현금으로,";
  return `<div class="callout" style="margin:6px 0" data-tip="SPY 종가가 ${g.sma_days}일 이동평균 ${rule} 위로 돌아오면 다시 늘립니다. 변동성이 목표를 넘으면 그 비율만큼 더 줄입니다. 전날 종가 기준으로 정하고 다음 날 시가에 매매합니다."><b>${head}</b><br><span class="muted">${esc(g.as_of)} SPY ${g.close} · ${g.sma_days}일선 ${g.sma} (${g.gap >= 0 ? "+" : ""}${(g.gap * 100).toFixed(1)}%)${vol} · 뉴스 기반 비중 ${ne == null ? "—" : ne + "%"} × 방어 ${m.toFixed(2)} = 최종 ${(sig.exposure * 100).toFixed(0)}%</span></div>`;
}

  async function renderSignal() {
    const el = $("tab-signal");
    try {
      const d = await api("signals");
      const sig = d.signal; const book = d.book;
      let html = await simHtml();
      if (book) {
        const S = d.summary || {};
        const eq = book.equity, cap = d.capital || 0;
        const ret = cap ? (eq / cap - 1) * 100 : null;
        const exc = S.excess_return == null ? null : S.excess_return * 100;
        const krw = S.equity_krw ? `₩${Math.round(S.equity_krw).toLocaleString()}` : "—";
        html += `<div class="section-title"><span>모의매매 계좌 · 시작 ${money(cap)}</span><span>${S.started_at ? `${esc(S.started_at)} ~ ${esc(book.last_processed_date || "")}` : "첫 체결 대기"}</span></div>
          <div class="stats"><div class="card stat"><div class="lbl">평가금액</div><div class="val">${money(eq)}</div></div>
          <div class="card stat"><div class="lbl">누적 수익률</div><div class="val ${dirClass(ret)}">${arrow(ret)} ${pct(ret)}</div></div>
          <div class="card stat" data-tip="같은 날 같은 금액으로 SPY(S&P500 ETF)만 샀을 때와의 차이. 수수료·배당세 동일 적용"><div class="lbl">SPY 대비</div><div class="val ${dirClass(exc)}">${exc == null ? "—" : `${arrow(exc)} ${pct(exc)}`}</div></div>
          <div class="card stat" data-tip="그날 원·달러 환율로 환산. 환율 변동 포함 수익률 ${S.return_krw == null ? "—" : pct(S.return_krw * 100)}"><div class="lbl">원화 평가</div><div class="val">${krw}</div></div></div>
          <div class="note" style="margin-top:4px">현금 ${money(book.cash)} · 보유 ${book.positions.length}개 · 세후 배당 ${money(S.dividends || 0)} · 수수료·슬리피지 ${money(S.fees || 0)} · 환전 비용 ${money(S.fx_cost_open || 0)} (${((S.fx_fee || 0) * 100).toFixed(2)}%) · 최대낙폭 ${S.max_drawdown == null ? "—" : pct(S.max_drawdown * 100)} · 올해 양도세 추정 ₩${(S.est_gains_tax_krw || 0).toLocaleString()}</div>
          ${S.started_at ? "" : `<div class="note">새 계좌입니다. 다음 미국장 신호부터 실제 시가로 체결되고, 매일 21:30(한국시간) 클라우드 작업이 정산합니다.</div>`}
          <div class="mini-chart" id="mini-chart" aria-label="모의매매 평가금액과 SPY 보유 비교"></div>
          <div class="note" id="mini-note"></div>`;
        const P = d.preview;
        if (P && P.capital) {
          const pe = P.excess_return == null ? null : P.excess_return * 100;
          html += `<div class="callout" style="margin-top:8px">🔁 <b>최근 ${P.days}거래일 재현</b> (같은 알고리즘·${money(P.capital)}, ${esc(P.started_at || "")} ~ ${esc(P.last_date || "")}): <b class="${dirClass(P.return)}">${pct(P.return * 100)}</b> · SPY ${P.bench_return == null ? "—" : pct(P.bench_return * 100)} · 초과 <span class="${dirClass(pe)}">${pe == null ? "—" : pct(pe)}</span><br><span class="muted">과거 구간 미리보기입니다. 실제 계좌 장부와는 따로 보관됩니다 (outputs/paper/preview).</span></div>`;
        }
        if (book.positions.length) {
          html += `<table class="tbl" style="margin-top:8px"><thead><tr><th>보유</th><th class="r">수량</th><th class="r">평균단가</th><th class="r">현재가</th><th class="r">손익</th></tr></thead><tbody>`;
          for (const p of book.positions) {
            const pr = p.last_price ? (p.last_price / p.entry_price - 1) * 100 : null;
            html += `<tr class="click" data-id="${esc(p.ticker)}"><td>${esc(p.name)}</td><td class="r">${p.shares}</td><td class="r">${fmtPrice(p.entry_price)}</td><td class="r">${fmtPrice(p.last_price)}</td><td class="r ${dirClass(pr)}">${pct(pr)}</td></tr>`;
          }
          html += `</tbody></table>`;
        }
      } else {
        html += `<div class="note">모의매매 기록이 없습니다. <code>stockai replay</code> 또는 클라우드 일일 작업이 장부를 만듭니다.</div>`;
      }
      if (sig && sig.validation && sig.validation.kind) {
        const v = sig.validation;
        html += `<div class="callout" style="margin-top:10px">🧪 <b>자동 연구 챔피언</b>: ${esc(v.description || v.champion)}<br><span class="muted">${esc(v.detail || v.reason || "")} · 매주 토요일 새 전략을 시험해 표본 외 검증을 통과할 때만 교체합니다 (outputs/research/report.md).</span></div>`;
      } else if (sig && sig.validation && !sig.validation.passed) {
        const v = sig.validation.values || {};
        html += `<div class="callout" style="margin-top:10px">⚠ <b>모델 검증 미통과</b> — 표본 외 IC ${v.ic_mean == null ? "—" : v.ic_mean.toFixed(3)} (기준 0.02), 샤프 ${v.sharpe == null ? "—" : v.sharpe.toFixed(2)} (기준 0.5, 균등보유 ${v.equal_weight_sharpe == null ? "—" : v.equal_weight_sharpe.toFixed(2)}). 아래 신호는 관찰·실험용입니다.</div>`;
      }
      if (sig) {
        html += `<div class="section-title"><span>${esc(sig.decision_date)} 신호 (미국장 개장 전)</span><span>투자비중 ${(sig.exposure * 100).toFixed(0)}%</span></div>
          ${defenseBox(sig)}
          <div class="note" style="margin-top:0">매수 ${sig.orders.buy.length ? sig.orders.buy.map(esc).join(", ") : "없음"} · 매도 ${sig.orders.sell.length ? sig.orders.sell.map(esc).join(", ") : "없음"}${sig.orders.resize && sig.orders.resize.length ? ` · 비중조절 ${sig.orders.resize.map(esc).join(", ")}` : ""}</div>`;
        if (sig.order_list && sig.order_list.length) {
          html += `<table class="tbl" style="margin-top:6px"><thead><tr><th>주문 미리보기</th><th>구분</th><th class="r" data-tip="${sig.fractional ? "소수점 주문 기준" : "정수 주 기준"}">수량</th><th class="r" data-tip="전일 종가 기준 추정. 실제 체결은 시가">추정 금액</th></tr></thead><tbody>`;
          sig.order_list.forEach((o) => {
            html += `<tr class="click" data-id="${esc(o.ticker)}"><td>${esc(o.name)}</td><td class="${o.side === "BUY" ? "up" : "down"}">${o.side === "BUY" ? "▲ 매수" : "▼ 매도"} <span class="muted">${esc(o.kind)}</span></td><td class="r">${o.shares}</td><td class="r">${money(o.est_value)}</td></tr>`;
          });
          html += `</tbody></table>`;
        }
        html += `
          <table class="tbl" style="margin-top:6px"><thead><tr><th>#</th><th>종목</th><th class="r" data-tip="모델 + 팩터·뉴스 보정, 5거래일 예상 로그수익률">점수</th><th class="r">모델</th><th class="r">보정</th><th>제안</th></tr></thead><tbody>`;
        sig.ranking.forEach((r, i) => {
          html += `<tr class="click" data-id="${esc(r.ticker)}"><td>${i + 1}</td><td>${esc(r.name)}</td><td class="r ${dirClass(r.score)}">${pct(r.score * 100)}</td><td class="r">${pct(r.ml * 100)}</td><td class="r">${pct(r.overlay * 100)}</td><td>${esc(r.action)}</td></tr>`;
        });
        html += `</tbody></table><div class="note">${esc(sig.note || "")} 모델 학습 종료일 ${esc(sig.model_train_end)}.</div>`;
      }
      if (d.trades.length) {
        html += `<div class="section-title"><span>최근 모의 체결</span></div><table class="tbl"><thead><tr><th>일자</th><th>종목</th><th>구분</th><th class="r">가격</th><th class="r">손익</th></tr></thead><tbody>`;
        for (const t of d.trades) {
          html += `<tr class="click" data-id="${esc(t.ticker)}"><td>${esc(t.date)}</td><td>${esc(t.name)}</td><td class="${t.side === "BUY" ? "up" : "down"}">${t.side === "BUY" ? "▲ 매수" : "▼ 매도"}${t.mode === "replay" ? " <span class='muted'>(재현)</span>" : ""}</td><td class="r">${fmtPrice(t.price)}</td><td class="r ${dirClass(t.pnl)}">${t.side === "SELL" ? money(t.pnl) : ""}</td></tr>`;
        }
        html += `</tbody></table>`;
      }
      el.innerHTML = html;
      el.querySelectorAll("tr.click").forEach((tr) => tr.addEventListener("click", () => select(tr.dataset.id)));
      bindSim();
      drawMini(d);
    } catch (e) { el.innerHTML = `<div class="note">불러오기 실패: ${esc(e.message)}</div>`; }
  }
  async function drawMini(d) {
    const host = $("mini-chart"); if (!host || !d.equity.length) return;
    if (miniChart) { miniChart.remove(); miniChart = null; }
    miniChart = LW.createChart(host, {
      autoSize: true, layout: { background: { type: "solid", color: COLORS.surface }, textColor: COLORS.text, fontSize: 10, attributionLogo: false },
      grid: { vertLines: { visible: false }, horzLines: { color: COLORS.grid } }, rightPriceScale: { borderColor: COLORS.axis },
      timeScale: { borderColor: COLORS.axis }, handleScroll: false, handleScale: false,
    });
    const base = d.equity[0].equity;
    const eq = d.equity.map((r) => ({ time: r.date, value: 100 * r.equity / base }));
    const s1 = miniChart.addSeries(LW.LineSeries, { color: COLORS.line, lineWidth: 2, priceFormat: { type: "price", precision: 1, minMove: 0.1 }, title: "모의계좌" });
    s1.setData(eq);
    const withBench = d.equity.filter((r) => r.bench != null && r.bench !== "");
    if (withBench.length) {  // SPY account bought the same day with the same money and costs
      const b0 = d.capital || withBench[0].bench;
      const s2 = miniChart.addSeries(LW.LineSeries, { color: COLORS.bench, lineWidth: 2, priceLineVisible: false, priceFormat: { type: "price", precision: 1, minMove: 0.1 }, title: "SPY 보유" });
      s2.setData(withBench.map((r) => ({ time: r.date, value: 100 * r.bench / b0 })));
      s1.setData(d.equity.map((r) => ({ time: r.date, value: 100 * r.equity / (d.capital || base) })));
      miniChart.timeScale().fitContent();
      $("mini-note").innerHTML = `<i class="key" style="--c:${COLORS.line}"></i> 모의계좌 &nbsp; <i class="key" style="--c:${COLORS.bench}"></i> SPY만 보유(같은 날·같은 금액) · 시작 금액 = 100`;
      return;
    }
    try {
      const k = await api(`ohlcv?id=${encodeURIComponent(benchId())}`);
      const m = new Map(k.rows.map((r) => [r.time, r.close]));
      const first = m.get(eq[0].time);
      if (first) {
        const ks = eq.filter((r) => m.has(r.time)).map((r) => ({ time: r.time, value: 100 * m.get(r.time) / first }));
        const s2 = miniChart.addSeries(LW.LineSeries, { color: COLORS.bench, lineWidth: 2, priceLineVisible: false, priceFormat: { type: "price", precision: 1, minMove: 0.1 }, title: benchLabel() });
        s2.setData(ks);
      }
    } catch (e) { /* benchmark optional */ }
    miniChart.timeScale().fitContent();
    $("mini-note").innerHTML = `<i class="key" style="--c:${COLORS.line}"></i> 모의계좌 &nbsp; <i class="key" style="--c:${COLORS.bench}"></i> ${esc(benchLabel())} · 시작일 = 100`;
  }

  // ── 뉴스 tab ─────────────────────────────────────────────────────────
  function md(text) {
    const lines = esc(text || "").split(/\r?\n/);
    const out = []; let list = null;
    const inline = (s) => s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/(^|[^*])\*([^*]+)\*/g, "$1<i>$2</i>")
      .replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
    for (const raw of lines) {
      const l = raw.trimEnd();
      let m;
      if (!l.trim()) { close(); continue; }
      if ((m = l.match(/^(#{1,3})\s+(.*)$/))) { close(); out.push(`<h${m[1].length}>${inline(m[2])}</h${m[1].length}>`); continue; }
      if (/^(-{3,}|\*{3,})$/.test(l.trim())) { close(); out.push("<hr>"); continue; }
      if ((m = l.match(/^\s*[-*]\s+(.*)$/))) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(m[1])}</li>`); continue; }
      if ((m = l.match(/^\s*\d+[.)]\s+(.*)$/))) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(m[1])}</li>`); continue; }
      close(); out.push(`<p>${inline(l)}</p>`);
    }
    close();
    return out.join("\n");
  }
  async function renderNews() {
    const el = $("tab-news");
    try {
      const d = await api("news");
      if (!d.markdown) {
        el.innerHTML = `<div class="note">아직 뉴스 요약이 없습니다. Claude 예약 작업이 매일 07:30·20:30(KST)에 <code>news/</code> 폴더로 요약을 올립니다. 클라우드 동기화로 내려받으세요.</div>`;
        return;
      }
      const regimeKo = { risk_on: "위험선호", neutral: "중립", risk_off: "위험회피" };
      let html = `<div class="section-title"><span>최근 요약 목록</span></div>`;
      for (const it of d.items) {
        html += `<div class="news-item" data-file="${esc(it.file)}"><span class="badge">${esc(regimeKo[it.regime] || it.regime || "")}</span><span class="when">${esc(it.date)} ${it.session === "am" ? "오전" : "오후"}</span><span class="hl">${esc(it.headline)}</span></div>`;
      }
      html += `<div class="section-title"><span id="news-name">${esc(d.latest_name)}</span></div><div class="md card" id="news-md">${md(d.markdown)}</div>`;
      el.innerHTML = html;
      el.querySelectorAll(".news-item").forEach((n) => n.addEventListener("click", async () => {
        const f = await api(`news_file?file=${encodeURIComponent(n.dataset.file)}`);
        $("news-name").textContent = f.name;
        $("news-md").innerHTML = f.markdown ? md(f.markdown) : "<p>파일이 없습니다.</p>";
      }));
    } catch (e) { el.innerHTML = `<div class="note">불러오기 실패: ${esc(e.message)}</div>`; }
  }

  // ── refresh / sync ───────────────────────────────────────────────────
  async function loadUniverse() {
    state.universe = await api("universe");
    renderLists();
  }
  async function refreshAll() {
    await loadUniverse();
    await loadAccount();
    if (state.current) await select(state.current);
    renderTab();
  }
  $("btn-refresh").addEventListener("click", async () => {
    const btn = $("btn-refresh"); btn.disabled = true;
    try {
      const r = await api("refresh", { method: "POST" });
      if (!r.started) setStatus(r.message);
      const poll = async () => {
        const s = await api("status");
        setStatus(s.error ? `실패: ${s.error}` : `${s.message} ${s.running ? `(${Math.round(s.progress * 100)}%)` : ""}`, !!s.error);
        if (s.running) setTimeout(poll, 1000);
        else { btn.disabled = false; await refreshAll(); }
      };
      poll();
    } catch (e) { setStatus(e.message, true); btn.disabled = false; }
  });
  $("btn-sync").addEventListener("click", async () => {
    setStatus("동기화 중…");
    try {
      const r = await api("sync", { method: "POST" });
      setStatus(r.message.split("\n").slice(-1)[0], !r.ok);
      if (r.ok) await refreshAll();
    } catch (e) { setStatus(e.message, true); }
  });

  // ── boot ─────────────────────────────────────────────────────────────
  (async () => {
    try {
      await loadUniverse();
      const first = state.universe.stocks.find((s) => s.last != null) || state.universe.markets.find((m) => m.last != null);
      await loadAccount();
      const held = state.account && state.account.live && state.account.live.holdings[0];
      const start = (held && findQuote(held.ticker)) || first;
      if (start) await select(start.id); else $("chart-empty").hidden = false;
      renderTab();
    } catch (e) {
      setStatus(`초기화 실패: ${e.message}`, true);
    }
  })();
})();

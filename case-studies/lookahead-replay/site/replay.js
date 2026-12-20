"use strict";

const $ = selector => document.querySelector(selector);
const money = value => "$" + value.toFixed(2);
const percent = value => value.toFixed(2).replace("-", "−") + "%";
const clamp = (v, min, max) => Math.max(min, Math.min(max, v));

// The strategy returns a fraction of account value, not a cash profit.
// Display the magnitude of each short position for a $100 account.
const exposure = fraction => Math.abs(fraction) * 100;
const changeInCents = (base, replay) => Math.round(replay * 100) - Math.round(base * 100);

function chart(selector, left, right, top, bottom) {
  const svg = $(selector);
  const w = svg.clientWidth, h = svg.clientHeight;
  svg.replaceChildren();
  // Plot in CSS pixels. A viewBox would feed the old aspect ratio back into grid sizing.
  function add(tag, attrs, content) {
    const node = document.createElementNS(svg.namespaceURI, tag);
    for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
    if (content !== undefined) node.textContent = content;
    svg.append(node);
    return node;
  }
  function label(x, y, text, align = "start", type = "") {
    return add("text", { x, y, "text-anchor": align, class: type }, text);
  }
  function line(x1, y1, x2, y2, type = "guide") {
    return add("line", { x1, y1, x2, y2, class: type });
  }
  function trace(values, start, end, x, y, type) {
    const points = [];
    for (let i = start; i <= end; i++) points.push(x(i).toFixed(2) + "," + y(values[i]).toFixed(2));
    add("polyline", { points: points.join(" "), class: type });
  }
  return { svg, w, h, left, right: w - right, top, bottom: h - bottom, add, label, line, trace };
}

function setupDay(e) {
  const select = $("#cutoff");
  const end = e.cutoffs.length - 1;
  const example = e.hours.indexOf("20:00");
  const usesTodaysClose = trade => version === "flawed" && e.row_used[trade] === e.row_used[end];
  const time = i => {
    const h = Number(e.hours[i].slice(0, 2));
    return h === 0 ? "midnight" : (h % 12 || 12) + (h < 12 ? " AM" : " PM");
  };
  let version = "flawed";
  for (const {index} of e.cutoffs) select.add(new Option(time(index), index));
  select.value = e.hours.indexOf("21:00");
  $("#day").textContent = e.labels[0].slice(0, -6) + " · Local time";

  function drawPrices() {
    const c = e.cutoffs[+select.value];
    const compact = $("#prices").clientWidth < 490;
    const g = chart("#prices", compact ? 44 : 55, compact ? 72 : 89, 34, 34);
    const { left, right, top, bottom } = g;
    // Show the hours around the trade, extending the visible history for earlier cutoffs.
    const start = clamp(c.index - 3, 0, example - 2);
    const values = [...c.price.slice(start, end + 1), ...e.price.slice(start, end + 1)];
    const low = Math.min(...values), high = Math.max(...values);
    const step = Math.ceil((high - low) / 4 * 10) / 10;
    const min = Math.floor(low / step) * step;
    const max = Math.ceil(high / step) * step;
    const x = i => left + (right - left) * (i - start) / (end - start);
    const y = v => bottom - (bottom - top) * (v - min) / (max - min);
    const trade = Math.min(c.index, example);
    const close = money(e.price[end]), alternate = money(c.price[end]);
    const early = usesTodaysClose(trade);
    const timing = early ? `Close used ${end - trade}h early` : "Waits for midnight";
    g.svg.setAttribute("aria-label", `Both runs share every price through ${time(c.index)}. The original midnight price was ${close}. The replay closed at ${alternate}. ${timing}.`);

    for (let value = min; value <= max + 0.00001; value += step) {
      g.line(left, y(value), right, y(value));
      g.label(left - 9, y(value) + 4, money(value), "end");
    }
    const tickWidth = compact ? 43 : 50;
    const tick = Math.ceil(tickWidth * (end - start) / (right - left));
    for (let i = start; i <= end; i++) {
      if (i !== end && (i - start) % tick) continue;
      if (i !== end && right - x(i) < tickWidth + 10) continue;
      g.label(x(i), g.h - 9, time(i), "middle");
    }
    g.line(x(trade), top - 8, x(trade), bottom + 5, "marker");
    const stamp = Math.max(x(trade), 54);
    g.label(stamp, 14, time(trade) + " · " + money(e.price[trade]), "middle", "trade");
    // Point back to the trade when it can read a later price.
    const narrow = g.w - stamp < 207;
    const caption = narrow ? (early ? `${end - trade} hours early` : "Close pending") : timing;
    const label = g.label(Math.min(g.w - 2, right + 65), 14, caption, "end", early ? "trade accent" : "trade");
    const from = stamp + 57, to = Number(label.getAttribute("x")) - label.getComputedTextLength() - 10;
    if (to - from > 14) {
      const tip = early ? from : to, back = early ? 5 : -5;
      g.line(from, 10, to, 10, "leader");
      g.line(tip, 10, tip + back, 6, "leader");
      g.line(tip, 10, tip + back, 14, "leader");
    }
    g.trace(e.price, start, end, x, y, "original");
    if (c.index !== end) g.trace(c.price, c.index, end, x, y, "replay");
    for (let i = start; i <= end; i++) {
      g.add("circle", { cx: x(i), cy: y(e.price[i]), r: i === trade ? 5 : 2.8, class: "point" });
      if (i > c.index) g.add("rect", { x: x(i) - 3, y: y(c.price[i]) - 3, width: 6, height: 6, class: "point alt" });
    }
    function endpoint(price, amount, name, topLine, accent) {
      let yLabel = y(price);
      if (topLine !== null) {
        const center = (y(e.price[end]) + y(c.price[end])) / 2;
        yLabel = topLine ? Math.min(yLabel, center - 23) : Math.max(yLabel, center + 23);
      }
      if (Math.abs(yLabel - y(price)) > 1) g.line(right, y(price), right + 8, yLabel, "leader");
      g.label(right + 12, yLabel - 3, amount, "start", accent ? "amount accent" : "amount");
      g.label(right + 12, yLabel + 15, name);
    }
    const higher = e.price[end] > c.price[end];
    endpoint(e.price[end], close, c.index === end ? "Both runs" : "Original", c.index === end ? null : higher, false);
    if (c.index < end) endpoint(c.price[end], alternate, "Replay", !higher, true);
  }

  function addRow(tbody, columns, highlight = false) {
    const row = tbody.insertRow();
    row.classList.toggle("different", highlight);
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = columns[0];
    row.append(th);
    for (const value of columns.slice(1)) row.insertCell().textContent = value;
  }

  function showDetails(c, trade, trend, replayTrend) {
    const run = c[version];
    const inputs = $("#inputs"), positions = $("#positions");
    inputs.replaceChildren();
    positions.replaceChildren();
    $("#explain-bet").textContent = "How the strategy sized the " + time(trade) + " trade";
    $("#audit-time").textContent = "Information used at " + time(trade);
    $("#bet-rule").textContent = "Both price changes were negative, so the strategy expected a fall. It scales the trade to the strength of that trend and reduces the size when hourly prices have fluctuated more over the past week.";
    addRow(inputs, ["Price per share", money(e.price[trade]), money(c.price[trade])]);
    addRow(inputs, ["24-hour move", percent(e.momentum[trade]), percent(e.momentum[trade])]);
    const usesToday = usesTodaysClose(trade);
    const closingPrices = usesToday ? [e.price[end], c.price[end]] : [e.previous_close, e.previous_close];
    addRow(inputs, [usesToday ? "Today’s close (early)" : "Yesterday’s close", ...closingPrices.map(money)], run.trend_moved[trade]);
    addRow(inputs, ["Daily trend", percent(trend), percent(replayTrend)], run.trend_moved[trade]);
    addRow(inputs, ["Hourly volatility", percent(e.volatility[trade]), percent(e.volatility[trade])]);
    addRow(inputs, ["Position per $100", money(exposure(e[version][trade])), money(exposure(run.decision[trade]))], run.moved[trade]);
    for (let i = c.index; i >= 0; i--) {
      const base = exposure(e[version][i]), replay = exposure(run.decision[i]);
      const delta = changeInCents(base, replay);
      addRow(positions, [time(i), money(base), money(replay),
        (delta < 0 ? "−" : delta > 0 ? "+" : "") + money(Math.abs(delta) / 100)], run.moved[i]);
    }
    $("#inspect").textContent = "Compare hourly positions through " + time(c.index);
  }

  function render() {
    const c = e.cutoffs[+select.value], run = c[version];
    // Follow the same 8 PM trade across both versions, or the last available hour
    // when the viewer changes prices before 8 PM.
    const trade = Math.min(c.index, example);
    const at = time(trade), price = money(e.price[trade]);
    const base = exposure(e[version][trade]), replay = exposure(run.decision[trade]);
    const difference = money(Math.abs(changeInCents(base, replay)) / 100);
    const trend = (version === "fixed" ? e.trend_fixed : e.trend)[trade];
    const replayTrend = run.trend[trade];
    select.style.setProperty("--time-width", c.index === end ? "6em" : time(c.index).length > 4 ? "4.5em" : "4em");
    $("#question").textContent = `At ${at}, the strategy bet on a fall`;
    $("#original").textContent = money(base);
    $("#replayed").textContent = money(replay);
    for (const button of document.querySelectorAll("[data-version]")) {
      button.setAttribute("aria-pressed", button.dataset.version === version);
    }

    let outcome, reason;
    if (run.moved[trade]) {
      outcome = `The replay’s position was ${difference} ${replay < base ? "smaller" : "larger"}.`;
      const higher = c.price[end] > e.price[end];
      reason = `Both runs saw ${price} at ${at}. The code also used the midnight price, ${end - trade} hours early. The replay’s ${higher ? "higher" : "lower"} close made the decline look ${higher ? "smaller" : "larger"}.`;
    } else if (run.trend_moved[trade]) {
      outcome = "Both trades hit the size limit.";
      reason = `The midnight price changed the daily trend from ${percent(trend)} to ${percent(replayTrend)}. Both declines were large enough to trigger the maximum position for that hour.`;
    } else if (version === "fixed") {
      outcome = "The position stayed the same.";
      reason = `At ${at}, both runs used yesterday’s closing price of ${money(e.previous_close)}. The strategy now waits until midnight to use today’s close.`;
    } else if (c.index === end) {
      outcome = "Both runs kept the same close.";
      reason = "By midnight the closing price is already known. Try changing prices after 9 PM to see the bug.";
    } else {
      outcome = "The position stayed the same.";
      reason = "The bug gives the strategy today’s closing price starting at 7 PM. Choose 9 PM to see how that changes the 8 PM trade.";
    }
    $("#outcome").textContent = outcome;
    $("#reason").textContent = reason;
    showDetails(c, trade, trend, replayTrend);
    drawPrices();
  }

  select.addEventListener("change", render);
  for (const button of document.querySelectorAll("[data-version]")) {
    button.addEventListener("click", () => { version = button.dataset.version; render(); });
  }
  render();
  new ResizeObserver(drawPrices).observe($("#prices"));
}

function setupWealth({ equity, headline }) {
  const slider = $("#sample");
  const end = equity.dates.length;
  const left = 42, gutter = 95;
  const series = [
    { label: "With bug", data: [...equity.flawed, headline.return_flawed], style: "original" },
    { label: "After fix", data: [...equity.fixed, headline.return_fixed], style: "replay" }
  ];
  const calendar = new Intl.DateTimeFormat("en-GB", { timeZone: "UTC", dateStyle: "medium" });
  const note = $("#wealth-note"), initial = note.textContent;
  slider.max = end;
  slider.value = end;
  slider.style.left = left - 1 + "px";
  slider.style.right = gutter - 1 + "px";
  let x, y, cursor;
  function inspect(index) {
    slider.value = index;
    cursor.setAttribute("x1", x(index));
    cursor.setAttribute("x2", x(index));
    cursor.setAttribute("opacity", index === end ? 0 : 1);
    // Daily samples stop before the last hour. Whole-dollar endpoints are the study totals.
    const text = series.map(line => {
      const amount = 100 + line.data[index];
      const label = index === end ? "$" + amount : money(amount);
      line.amount.textContent = label;
      line.point.setAttribute("cx", x(index));
      line.point.setAttribute("cy", y(amount));
      return line.label + " " + label;
    });
    const date = index === end ? "End of simulation" : calendar.format(new Date(equity.dates[index]));
    note.textContent = index === end ? initial : date + " · " + text.join(" · ");
    slider.setAttribute("aria-valuetext", [date, ...text].join(", "));
  }
  function draw() {
    const g = chart("#equity", left, gutter, 19, 32);
    x = i => g.left + (g.right - g.left) * i / end;
    y = dollars => g.bottom - (dollars - 75) / 125 * (g.bottom - g.top);
    for (const dollars of [100, 150, 200]) {
      g.line(left, y(dollars), g.right, y(dollars));
      g.label(left - 7, y(dollars) + 4, "$" + dollars, "end");
    }
    for (const [i, label] of [[0, "Start"], [Math.round(end / 2), "1 year"], [end, "2 years"]]) {
      g.label(x(i), g.h - 9, label, "middle");
    }
    cursor = g.line(left, g.top, left, g.bottom, "marker");
    for (const line of series) {
      g.trace(line.data, 0, end, x, v => y(v + 100), line.style);
      const top = line.style === "original";
      const pos = top ? g.top + 9 : g.bottom - 16;
      line.amount = g.label(g.right + 12, pos, "", "start", top ? "amount" : "amount accent");
      g.label(g.right + 12, pos + 16, line.label);
      line.point = g.add("circle", { r: 4, class: top ? "point" : "point alt" });
    }
    inspect(slider.valueAsNumber);
  }
  slider.addEventListener("input", () => inspect(slider.valueAsNumber));
  slider.addEventListener("pointermove", event => {
    if (event.pointerType !== "mouse") return;
    const bounds = slider.getBoundingClientRect();
    const fraction = (event.clientX - bounds.left - 1) / (bounds.width - 2);
    inspect(clamp(Math.round(fraction * end), 0, end));
  });
  slider.addEventListener("pointerleave", event => {
    if (event.pointerType === "mouse" && !slider.matches(":focus-visible")) inspect(end);
  });
  slider.addEventListener("blur", () => inspect(end));
  slider.addEventListener("keydown", event => { if (event.key === "Escape") inspect(end); });
  draw();
  new ResizeObserver(draw).observe($("#equity"));
}

if (window.STUDY?.explorer.price) {
  document.documentElement.classList.add("ready");
  setupDay(window.STUDY.explorer);
  setupWealth(window.STUDY);
}

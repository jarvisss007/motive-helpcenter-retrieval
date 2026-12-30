"use strict";

const LABELS = { bm25: "Keyword (BM25)", dense: "Meaning (embeddings)", hybrid: "Keyword + meaning", hybrid_rerank: "Keyword + meaning + reranker" };
const $ = (id) => document.getElementById(id);
const number = (value) => Number(value).toLocaleString("en-US");

/** Build an element with text or child nodes. */
function el(tag, attrs, children) {
  const node = document.createElement(tag);
  Object.entries(attrs || {}).forEach(([key, value]) => (key === "text" ? (node.textContent = value) : node.setAttribute(key, value)));
  (children || []).forEach((child) => node.append(child));
  return node;
}

/** Call the API and return its JSON, or throw the reason it gave. */
async function api(path, body) {
  const options = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `request failed with status ${response.status}`);
  return data;
}

/** Replace a table's content with a header row and data rows; numeric columns are right-aligned. */
function fillTable(table, headers, rows, numeric) {
  const cell = (tag, value, index) => el(tag, numeric.includes(index) ? { class: "num", text: value } : { text: value });
  table.replaceChildren(
    el("thead", {}, [el("tr", {}, headers.map((h, i) => cell("th", h, i)))]),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((value, i) => cell("td", value, i)))))
  );
}

/** Show or clear the error line. */
function showError(message) {
  $("error").hidden = !message;
  $("error").textContent = message || "";
}

/** Draw one search result: the context meter and the passages. */
function showResult(result) {
  const stat = (value, label) => el("div", {}, [el("b", { text: value }), el("span", { text: label })]);
  $("meter").replaceChildren(
    stat(number(result.words), "words sent"),
    stat(number(result.tokens), "tokens, about"),
    stat(`${number(Math.round(result.ms))} ms`, "search time"),
    stat(LABELS[result.method], "method")
  );
  $("passages").replaceChildren(
    ...result.passages.map((p) =>
      el("div", { class: "passage" }, [
        el("div", { class: "head" }, [
          el("span", { class: "rank", text: `${p.rank}.` }),
          el("a", { href: p.url, target: "_blank", rel: "noopener", text: p.title }),
          el("span", { class: "tag", text: p.category }),
          el("span", { class: "tag", text: `${p.words} words` }),
        ]),
        el("div", { class: "text", title: "Click to show the whole passage", text: p.text }),
      ])
    )
  );
  $("result").hidden = false;
}

/** Read the form into a request body. */
function readForm(method) {
  return { question: $("question").value, method: method || $("method").value, k: Number($("k").value), source: "web" };
}

/** Run an action with the buttons disabled, and report its error on the page. */
async function busy(action) {
  showError("");
  $("go").disabled = $("compare").disabled = true;
  try {
    await action();
  } catch (error) {
    showError(error.message);
  } finally {
    $("go").disabled = $("compare").disabled = false;
    refreshLog();
  }
}

/** Search once with the chosen method. */
function search(event) {
  event.preventDefault();
  $("comparison").hidden = true;
  busy(async () => showResult(await api("/api/search", readForm())));
}

/** Run the same question through every loaded method and tabulate what each would send. */
function compare() {
  $("result").hidden = true;
  busy(async () => {
    const rows = [];
    for (const option of $("method").options) {
      const r = await api("/api/search", readForm(option.value));
      rows.push([LABELS[r.method], r.passages[0].title, number(r.words), number(r.tokens), number(Math.round(r.ms))]);
    }
    const table = el("table");
    fillTable(table, ["Method", "Top article", "Words sent", "Tokens, about", "Search ms"], rows, [2, 3, 4]);
    $("comparison").replaceChildren(table);
    $("comparison").hidden = false;
  });
}

/** Reload the cost summary and the latest questions. */
async function refreshLog() {
  try {
    const price = $("price").value;
    const summary = await api(`/api/summary${price === "" ? "" : `?price=${encodeURIComponent(price)}`}`);
    const cost = (row) => (row.cost_usd === null ? "set a price" : `$${row.cost_usd.toFixed(4)}`);
    fillTable(
      $("summary"),
      ["Method", "Questions", "Avg words", "Avg tokens", "Total tokens", "Avg search ms", "Cost"],
      summary.rows.map((r) => [LABELS[r.method] || r.method, r.questions, number(r.avg_words), number(r.avg_tokens), number(r.tokens), number(r.avg_ms), cost(r)]),
      [1, 2, 3, 4, 5, 6]
    );
    const sources = Object.entries(summary.sources).map(([name, count]) => `${count} from ${name}`);
    $("sources").textContent = sources.length ? `So far: ${sources.join(", ")}.` : "No questions yet.";
    const log = await api("/api/log?limit=10");
    fillTable(
      $("recent"),
      ["When (UTC)", "Source", "Question", "Method", "Passages", "Tokens"],
      log.rows.map((r) => [r.asked_at.replace("T", " ").slice(0, 19), r.source, r.question, LABELS[r.method] || r.method, r.k, number(r.tokens)]),
      [4, 5]
    );
  } catch (error) {
    showError(error.message);
  }
}

/** Fill the method list from the server and wire the page. */
async function start() {
  try {
    const health = await api("/api/health");
    $("corpus").textContent = `Loaded: ${number(health.articles)} articles in ${number(health.chunks)} passages.`;
    $("method").replaceChildren(...health.methods.map((m) => el("option", { value: m, text: LABELS[m] || m })));
    $("method").value = health.methods[health.methods.length - 1];
  } catch (error) {
    showError(error.message);
  }
  $("passages").addEventListener("click", (event) => event.target.classList.contains("text") && event.target.classList.toggle("open"));
  $("ask").addEventListener("submit", search);
  $("compare").addEventListener("click", compare);
  $("price").addEventListener("change", refreshLog);
  refreshLog();
}

start();

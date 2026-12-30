"use strict";

const LABELS = { bm25: "Keyword (BM25)", dense: "Meaning (embeddings)", hybrid: "Keyword + meaning", hybrid_rerank: "Keyword + meaning + reranker" };
const DEPTHS = [3, 5, 10];
const $ = (id) => document.getElementById(id);
const number = (value) => Math.round(value).toLocaleString("en-US");
const state = { data: null, depth: 5, index: 0 };

/** Build an element with text or child nodes. */
function el(tag, attrs, children) {
  const node = document.createElement(tag);
  Object.entries(attrs || {}).forEach(([key, value]) => (key === "text" ? (node.textContent = value) : node.setAttribute(key, value)));
  (children || []).forEach((child) => node.append(child));
  return node;
}

/** Share of questions whose answer article is within the chosen depth, and the mean tokens sent, for one method. */
function overall(method) {
  const runs = state.data.questions.map((q) => q.methods[method]);
  const found = runs.filter((r) => r.answer_rank !== null && r.answer_rank <= state.depth).length;
  const tokens = runs.reduce((sum, r) => sum + r.tokens[state.depth - 1], 0) / runs.length;
  return { found, share: found / runs.length, tokens };
}

/** The fewest passages at which a method finds at least 9 answers in 10, with the mean tokens that depth sends. */
function depthForNineInTen(method) {
  const runs = state.data.questions.map((q) => q.methods[method]);
  for (let depth = 1; depth <= state.data.depth; depth += 1) {
    const found = runs.filter((r) => r.answer_rank !== null && r.answer_rank <= depth).length;
    if (found / runs.length >= 0.9) return { depth, tokens: runs.reduce((sum, r) => sum + r.tokens[depth - 1], 0) / runs.length };
  }
  return null;
}

/** Draw the table over every question at the chosen depth. */
function drawOverall() {
  const head = ["Method", `Answer in the top ${state.depth}`, "Questions found", "Tokens sent per question, about", "Passages needed to find 9 in 10", "Tokens at that depth, about"];
  const rows = state.data.methods.map((m) => {
    const o = overall(m);
    const nine = depthForNineInTen(m);
    const need = nine ? [String(nine.depth), number(nine.tokens)] : [`more than ${state.data.depth}`, "not reached"];
    return [LABELS[m], `${Math.round(o.share * 100)}%`, `${o.found} of ${state.data.questions.length}`, number(o.tokens), ...need];
  });
  const cell = (tag, value, i) => el(tag, i ? { class: "num", text: value } : { text: value });
  $("overall").replaceChildren(
    el("thead", {}, [el("tr", {}, head.map((h, i) => cell("th", h, i)))]),
    el("tbody", {}, rows.map((row) => el("tr", {}, row.map((v, i) => cell("td", v, i)))))
  );
  [...$("depths").children].forEach((button) => button.classList.toggle("on", Number(button.value) === state.depth));
}

/** Draw one card per method for the chosen question. */
function drawQuestion() {
  const q = state.data.questions[state.index];
  $("pick").value = String(state.index);
  $("answer").replaceChildren("The answer is in: ", el("a", { href: q.answer_url, target: "_blank", rel: "noopener", text: q.answer_title }), ` (${q.type}). The passage that holds it is shown in bold below.`);
  $("cards").replaceChildren(
    ...state.data.methods.map((m) => {
      const run = q.methods[m];
      const hit = run.answer_rank !== null && run.answer_rank <= state.depth;
      const where = run.answer_rank === null ? "not in the top 20" : `ranked ${run.answer_rank}`;
      return el("div", { class: "card" }, [
        el("h3", { text: LABELS[m] }),
        el("span", { class: `tag ${hit ? "good" : "miss"}`, text: hit ? `Answer found, ${where}` : `Answer missed, ${where}` }),
        " ",
        el("span", { class: "tag", text: `${number(run.tokens[state.depth - 1])} tokens` }),
        el("ol", {}, run.passages.slice(0, state.depth).map((p) =>
          el("li", p.holds_answer ? { class: "answer" } : {}, [
            el("a", { href: p.url, target: "_blank", rel: "noopener", text: p.title }),
            ` (${p.words} words${p.same_article && !p.holds_answer ? ", right article, other passage" : ""})`,
          ])
        )),
      ]);
    })
  );
}

/** Move to another question, wrapping at the ends. */
function step(by) {
  const count = state.data.questions.length;
  state.index = (state.index + by + count) % count;
  drawQuestion();
}

/** Load the stored results and wire the controls. */
async function start() {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`data.json could not be loaded: status ${response.status}`);
  state.data = await response.json();
  $("depths").replaceChildren(...DEPTHS.map((d) => el("button", { type: "button", value: String(d), text: String(d) })));
  $("depths").addEventListener("click", (event) => {
    if (!event.target.value) return;
    state.depth = Number(event.target.value);
    drawOverall();
    drawQuestion();
  });
  $("pick").replaceChildren(...state.data.questions.map((q, i) => el("option", { value: String(i), text: `${i + 1}. ${q.question}` })));
  $("pick").addEventListener("change", (event) => { state.index = Number(event.target.value); drawQuestion(); });
  $("prev").addEventListener("click", () => step(-1));
  $("next").addEventListener("click", () => step(1));
  $("conversion").textContent = `Tokens are words times ${state.data.tokens_per_word}, the conversion stated in the study; words are the measured unit.`;
  drawOverall();
  drawQuestion();
}

start().catch((error) => { $("answer").textContent = error.message; $("answer").className = "error"; });

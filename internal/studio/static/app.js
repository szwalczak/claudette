// The glue of the studio's page (D2 and D12 of tasks/05b-studio.md): it fills
// and reads the forms, calls the API with fetch, follows the session's
// events, and writes into the page what logic.mjs makes of them. It computes
// nothing itself, and is checked by hand (done-when 1). Everything that comes
// from the server is written as text (textContent), never parsed as HTML: a
// sample may well contain "<".

import {
  allows, chartURL, failure, fields, formValues, grouped, reads, recipe, runText, sampleBody,
} from "./logic.mjs";

const $ = (id) => document.getElementById(id);
const recipeForm = $("recipe"), sampleForm = $("sample");

// call sends a request to the API's path, with body as JSON unless it is
// undefined, and returns the answer's JSON. It throws an Error with the
// answer's message (failure) for an answer that is not 2xx, and fetch's
// TypeError when the studio does not answer.
async function call(method, path, body) {
  const res = await fetch(path, {
    method,
    headers: method === "POST" ? {"Content-Type": "application/json"} : {},
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(failure(res.status, text));
  }
  return JSON.parse(text);
}

// act runs f, the action of a button, and writes the message of what it
// throws into the error line shown, which it empties first. The page shows
// the action's outcome when its event comes (show).
async function act(shown, f) {
  shown.textContent = "";
  try {
    await f();
  } catch (e) {
    shown.textContent = e.message;
  }
}

// values returns the recipe form's values, as formValues gives them.
function values() {
  const v = {};
  for (const key of Object.keys(fields)) {
    const input = recipeForm.elements[key];
    v[key] = input.type === "checkbox" ? input.checked : input.value;
  }
  return v;
}

// fill sets the recipe form's inputs to v, as formValues gives them.
function fill(v) {
  for (const [key, value] of Object.entries(v)) {
    const input = recipeForm.elements[key];
    if (input.type === "checkbox") {
      input.checked = value;
    } else {
      input.value = value;
    }
  }
  showFields();
}

// showFields shows the fields of the recipe form that its choices read, and
// hides the others (reads, D12).
function showFields() {
  const v = values();
  for (const key of Object.keys(fields)) {
    recipeForm.elements[key].closest("label").hidden = !reads(key, v);
  }
}

// show writes the status st into the page: the run panel, the buttons that
// its state allows, and the charts; the parts that show a model are hidden
// while the session has none.
function show(st) {
  for (const [key, text] of Object.entries(runText(st))) {
    document.querySelector(`[data-run="${key}"]`).textContent = text;
  }
  for (const button of document.querySelectorAll("button[data-action]")) {
    button.disabled = !allows(st.state, button.dataset.action);
  }
  for (const part of document.querySelectorAll(".model")) {
    part.hidden = st.state === "empty";
  }
  charts(st);
}

// The charts are fetched again at most once a second (D2): latest is the
// last status shown, timer the swap that waits for its second, swapped the
// time of the last swap, and version makes each swap's URLs new.
let latest = null, timer = 0, swapped = 0, version = 0;

// charts swaps the charts for those of st: at once if the last swap was a
// second ago or more, and otherwise once that second has passed, with the
// latest status by then.
function charts(st) {
  latest = st;
  if (timer === 0) {
    timer = setTimeout(swap, Math.max(0, swapped + 1000 - Date.now()));
  }
}

// swap fetches the charts of the latest status, at new URLs, unless the
// session has no model, and so no chart.
function swap() {
  timer = 0;
  swapped = Date.now();
  if (latest.state === "empty") {
    return;
  }
  version++;
  for (const img of document.querySelectorAll("img[data-chart]")) {
    img.src = chartURL(img.dataset.chart, version);
  }
}

// The session's events (D8): each is the whole status. EventSource
// reconnects by itself; until it has, the page says that the studio does not
// answer.
const events = new EventSource("/api/events");
events.addEventListener("status", (e) => {
  $("offline").hidden = true;
  show(JSON.parse(e.data));
});
events.addEventListener("error", () => {
  $("offline").hidden = false;
});

const presets = await call("GET", "/api/presets");
for (const name of presets.corpora) {
  recipeForm.elements.corpus.add(new Option(name));
}
// The form starts from the session's recipe, so that a page opened during a
// run shows it, and from phase 4's before the first Build.
fill(formValues((await call("GET", "/api/status")).recipe ?? presets.phase4));

$("phase4").addEventListener("click", () => fill(formValues(presets.phase4)));
$("phase5").addEventListener("click", () => fill(formValues(presets.phase5)));
recipeForm.addEventListener("change", showFields);
recipeForm.addEventListener("submit", (e) => {
  e.preventDefault();
  act($("recipe-error"), () => call("POST", "/api/build", recipe(values())));
});
for (const action of ["train", "stop"]) {
  $(action).addEventListener("click", () => act($("recipe-error"), () => call("POST", `/api/${action}`)));
}
sampleForm.addEventListener("submit", (e) => {
  e.preventDefault();
  act($("sample-error"), async () => {
    const body = sampleBody(Object.fromEntries(new FormData(sampleForm)));
    const {text, step} = await call("POST", "/api/sample", body);
    $("drawn-prompt").textContent = body.prompt;
    $("drawn-text").textContent = text;
    $("drawn-at").textContent = grouped(step);
    $("drawn").hidden = false;
  });
});

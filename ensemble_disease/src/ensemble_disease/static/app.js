"use strict";

/* ==========================================================================
   Health Center — aide à la décision (interface expérimentale)
   Contrat d'API inchangé :
     POST /api/login · POST /api/logout · GET /api/me · GET /api/categories
     GET  /api/categories/{id}/schema · GET /api/categories/{id}/benchmark
     POST /api/predict  { category, values, model? }
   ========================================================================== */

/* ---------- Références DOM ---------- */
const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const loginView = $("#login-view");
const appView = $("#app-view");
const loginForm = $("#login-form");
const loginSubmit = $("#login-submit");
const loginSubmitLabel = $("#login-submit-label");
const loginError = $("#login-error");
const rememberMe = $("#remember-me");
const forgotPasswordLink = $("#forgot-password-link");
const forgotPasswordHelp = $("#forgot-password-help");
const predictionForm = $("#prediction-form");
const predictButton = $("#predict-button");
const predictButtonLabel = $("#predict-button-label");
const backButton = $("#back-button");
const nextButton = $("#next-button");
const clearButton = $("#clear-button");
const modelSelect = $("#model");
const fieldsContainer = $("#fields");
const categoryOptions = $("#category-options");
const errorSummary = $("#error-summary");
const formError = $("#form-error");
const resultPanel = $("#result-panel");
const resultContent = $("#result-content");
const computingPanel = $("#computing-panel");

const tokenKey = "ensemble-disease-token";
const rememberedUsernameKey = "ensemble-disease-remembered-username";
const FIELDS_PER_STEP = 6;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function restoreRememberedUsername() {
  const rememberedUsername = localStorage.getItem(rememberedUsernameKey);
  $("#username").value = rememberedUsername || "";
  rememberMe.checked = Boolean(rememberedUsername);
}

restoreRememberedUsername();

/* ---------- État ---------- */
const state = {
  role: null,
  categories: [],
  category: null,
  schema: null,
  leaderboard: [],
  fieldMeta: [],          // une entrée par variable du formulaire
  groups: [],             // groupes de champs (étapes pour le clinicien)
  step: 0,
  loading: false,         // préparation (schéma / benchmark)
  submitting: false,      // calcul en cours : empêche toute double soumission
  ready: false,
  loadToken: 0,           // ignore les réponses obsolètes si la catégorie change
  lastResult: null,
};
const timers = new Map();

const ROLE_TEXT = {
  clinician: {
    label: "CLINICIAN",
    title: "Guided assessment",
    description: "Enter the information step by step. Review the result with the responsible healthcare professional.",
  },
  doctor: {
    label: "DOCTOR",
    title: "Assessment overview",
    description: "Review the patient's information and clinical findings. The result supports, but does not replace, clinical judgment.",
  },
  ml_expert: {
    label: "ML EXPERT",
    title: "Model evaluation",
    description: "Compare all 15 models for each category, choose one to evaluate, and review the result and technical details.",
  },
};

const CATEGORY_ICONS = {
  heart: "fa-heartbeat",
  liver: "fa-flask",
  diabetes: "fa-tint",
  kidney: "fa-filter",
};

/* ==========================================================================
   Patient-facing clinical field descriptions. These are not reference ranges
   or medical advice.
   ========================================================================== */
const YES_NO = { 0: "No", 1: "Yes" };

const GLOSSARY = {
  heart: {
    age: { label: "Age", unit: "years", hint: "Patient age in years." },
    sex: { label: "Sex", codes: { 0: "Female", 1: "Male" }, hint: "Sex recorded for the patient." },
    cp: {
      label: "Chest pain type",
      codes: { 1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic" },
      hint: "Select the reported chest-pain type.",
    },
    trestbps: { label: "Resting blood pressure", unit: "mmHg", hint: "Systolic blood pressure measured at rest on admission." },
    chol: { label: "Serum cholesterol", unit: "mg/dL", hint: "Serum cholesterol level." },
    fbs: { label: "Fasting blood sugar above 120 mg/dL", codes: YES_NO, hint: "Whether fasting blood sugar exceeds 120 mg/dL." },
    restecg: {
      label: "Resting electrocardiogram",
      codes: { 0: "Normal", 1: "ST-T wave abnormality", 2: "Probable left ventricular hypertrophy" },
      hint: "Findings from the resting electrocardiogram (ECG).",
    },
    thalach: { label: "Maximum heart rate", unit: "bpm", hint: "Maximum heart rate reached during the exercise test." },
    exang: { label: "Exercise-induced angina", codes: YES_NO, hint: "Whether exercise induced angina-like chest pain." },
    oldpeak: { label: "Exercise-induced ST depression", hint: "ST-segment depression during exercise relative to rest." },
    slope: {
      label: "Peak exercise ST-segment slope",
      codes: { 1: "Upsloping", 2: "Flat", 3: "Downsloping" },
      hint: "ST-segment direction at peak exercise.",
    },
    ca: {
      label: "Major vessels seen by fluoroscopy",
      codes: { 0: "0 vessels", 1: "1 vessel", 2: "2 vessels", 3: "3 vessels" },
      hint: "Number of major vessels (0–3) seen by fluoroscopy.",
    },
    thal: {
      label: "Thallium stress test",
      codes: { 3: "Normal", 6: "Fixed defect", 7: "Reversible defect" },
      hint: "Result of the thallium stress test.",
    },
  },
  liver: {
    age: { label: "Age", unit: "years", hint: "Patient age in years." },
    gender: { label: "Sex", hint: "Sex recorded for the patient." },
    tb: { label: "Total bilirubin", hint: "Total bilirubin concentration." },
    db: { label: "Direct bilirubin", hint: "Direct bilirubin concentration." },
    alkphos: { label: "Alkaline phosphatase", hint: "Alkaline phosphatase concentration." },
    sgpt: { label: "ALT (alanine aminotransferase)", hint: "Alanine aminotransferase concentration." },
    sgot: { label: "AST (aspartate aminotransferase)", hint: "Aspartate aminotransferase concentration." },
    tp: { label: "Total proteins", hint: "Serum total protein concentration." },
    alb: { label: "Albumin", hint: "Serum albumin concentration." },
    ag: { label: "Albumin-to-globulin ratio", hint: "Ratio of albumin to globulin." },
    agratio: { label: "Albumin-to-globulin ratio", hint: "Ratio of albumin to globulin." },
  },
  diabetes: {
    age: { label: "Age", unit: "years", hint: "Patient age in years." },
    gender: { label: "Sex", hint: "Sex recorded for the patient." },
    polyuria: { label: "Polyuria (frequent urination)", hint: "Frequent urination, present or absent." },
    polydipsia: { label: "Polydipsia (excessive thirst)", hint: "Symptom recorded as present (Yes) or absent (No)." },
    suddenweightloss: { label: "Sudden weight loss", hint: "Symptom recorded as present (Yes) or absent (No)." },
    weakness: { label: "Weakness", hint: "Symptom recorded as present (Yes) or absent (No)." },
    polyphagia: { label: "Polyphagia (excessive hunger)", hint: "Symptom recorded as present (Yes) or absent (No)." },
    genitalthrush: { label: "Genital thrush", hint: "Symptom recorded as present (Yes) or absent (No)." },
    visualblurring: { label: "Blurred vision", hint: "Symptom recorded as present (Yes) or absent (No)." },
    itching: { label: "Itching", hint: "Symptom recorded as present (Yes) or absent (No)." },
    irritability: { label: "Irritability", hint: "Symptom recorded as present (Yes) or absent (No)." },
    delayedhealing: { label: "Delayed healing", hint: "Symptom recorded as present (Yes) or absent (No)." },
    partialparesis: { label: "Partial paresis", hint: "Partial muscle weakness, recorded as present (Yes) or absent (No)." },
    musclestiffness: { label: "Muscle stiffness", hint: "Symptom recorded as present (Yes) or absent (No)." },
    alopecia: { label: "Alopecia (hair loss)", hint: "Symptom recorded as present (Yes) or absent (No)." },
    obesity: { label: "Obesity", hint: "Obesity recorded as present or absent." },
  },
  kidney: {
    age: { label: "Age", unit: "years", hint: "Patient age in years." },
    bp: { label: "Blood pressure", unit: "mmHg", hint: "Blood pressure reading." },
    sg: { label: "Urine specific gravity", hint: "Urine specific gravity." },
    al: { label: "Urine albumin", hint: "Urine albumin level on a scale from 0 to 5." },
    su: { label: "Urine sugar", hint: "Urine sugar level on a scale from 0 to 5." },
    rbc: { label: "Urine red blood cells", hint: "Qualitative result: normal or abnormal." },
    pc: { label: "Urine pus cells", hint: "Qualitative result: normal or abnormal." },
    pcc: { label: "Pus cell clumps", hint: "Presence or absence of pus cell clumps." },
    ba: { label: "Urine bacteria", hint: "Presence or absence of bacteria in the urine." },
    bgr: { label: "Random blood glucose", unit: "mg/dL", hint: "Blood glucose measured at a non-fasting time." },
    bu: { label: "Blood urea", unit: "mg/dL", hint: "Blood urea level." },
    sc: { label: "Serum creatinine", unit: "mg/dL", hint: "Serum creatinine level." },
    sod: { label: "Sodium", unit: "mEq/L", hint: "Blood sodium level." },
    pot: { label: "Potassium", unit: "mEq/L", hint: "Blood potassium level." },
    hemo: { label: "Hemoglobin", unit: "g/dL", hint: "Blood hemoglobin level." },
    pcv: { label: "Packed cell volume (hematocrit)", hint: "Proportion of blood volume occupied by red blood cells." },
    wbcc: { label: "White blood cell count", unit: "cells/mm³", hint: "White blood cell count." },
    rbcc: { label: "Red blood cell count", unit: "million/mm³", hint: "Red blood cell count." },
    htn: { label: "Hypertension", hint: "History of hypertension: yes or no." },
    dm: { label: "Diabetes mellitus", hint: "History of diabetes: yes or no." },
    cad: { label: "Coronary artery disease", hint: "History of coronary artery disease: yes or no." },
    appet: { label: "Appetite", hint: "Patient-reported appetite: good or poor." },
    pe: { label: "Pedal edema", hint: "Present or absent." },
    ane: { label: "Anemia", hint: "Present or absent." },
  },
};

const CHOICE_LABELS = {
  yes: "Yes", no: "No", male: "Male", female: "Female", m: "Male", f: "Female",
  normal: "Normal", abnormal: "Abnormal",
  present: "Present", notpresent: "Absent", "not present": "Absent",
  good: "Good", poor: "Poor",
  positive: "Positive", negative: "Negative",
};

const normalizeName = (name) => String(name).toLowerCase().replace(/[^a-z0-9]/g, "");
const glossaryFor = (category, name) => (GLOSSARY[category] || {})[normalizeName(name)] || null;

function choiceText(category, name, value) {
  const entry = glossaryFor(category, name);
  if (entry?.codes && Object.prototype.hasOwnProperty.call(entry.codes, value)) {
    return state.role === "ml_expert" ? `${entry.codes[value]} (${value})` : entry.codes[value];
  }
  return CHOICE_LABELS[String(value).trim().toLowerCase()] || String(value);
}

/* ---------- Utilitaires ---------- */
const nf = (digits) => new Intl.NumberFormat("en-US", { maximumFractionDigits: digits });
const fmt = (value, digits = 3) => (Number.isFinite(value) ? nf(digits).format(value) : "—");
const fmtFixed = (value, digits = 3) =>
  Number.isFinite(value)
    ? new Intl.NumberFormat("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
    : "—";

function h(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "on") for (const [type, handler] of Object.entries(value)) node.addEventListener(type, handler);
    else if (key === "style") node.setAttribute("style", value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
}
const icon = (name) => h("i", { class: `fa ${name}`, "aria-hidden": "true" });

function announce(message) {
  const region = $("#sr-status");
  region.textContent = "";
  window.setTimeout(() => { region.textContent = message; }, 50);
}

function formatDuration(seconds) {
  if (seconds < 60) return `${seconds} s`;
  return `${Math.floor(seconds / 60)} min ${String(seconds % 60).padStart(2, "0")} s`;
}
function startTimer(key, element) {
  stopTimer(key);
  const started = Date.now();
  element.textContent = "0 s";
  timers.set(key, window.setInterval(() => {
    element.textContent = formatDuration(Math.floor((Date.now() - started) / 1000));
  }, 1000));
}
function stopTimer(key) {
  if (timers.has(key)) {
    window.clearInterval(timers.get(key));
    timers.delete(key);
  }
}

function animateNumber(element, target, digits, suffix = "") {
  if (reducedMotion) { element.textContent = fmtFixed(target, digits) + suffix; return; }
  const duration = 900;
  const start = performance.now();
  const tick = (now) => {
    const progress = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - progress, 3);
    element.textContent = fmtFixed(target * eased, digits) + suffix;
    if (progress < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
const afterPaint = (callback) => requestAnimationFrame(() => requestAnimationFrame(callback));

function setText(selector, text) { $(selector).textContent = text; }
function showError(element, message) { element.textContent = message || ""; }
function scrollToElement(element, block = "start") {
  element.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block });
}

/* ==========================================================================
   Appels API
   ========================================================================== */
function extractDetail(payload, status) {
  const detail = payload?.detail;
  if (typeof detail === "string" && detail) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map((item) => item?.msg || "Invalid value.").join(" ");
  }
  if (status >= 500) return "The server encountered an error. Please try again shortly.";
  if (status === 403) return "You are not authorized to perform this action.";
  if (status === 404) return "The requested resource could not be found.";
  return "The request could not be completed.";
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = sessionStorage.getItem(tokenKey);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body) headers.set("Content-Type", "application/json");

  let response;
  try {
    response = await fetch(path, { ...options, headers });
  } catch {
    throw new Error("Unable to connect to the server. Check your network and try again.");
  }
  if (response.status === 401 && path !== "/api/login") {
    const message = "Your session has expired. Please sign in again.";
    signOut(false, message);
    const error = new Error(message);
    error.sessionExpired = true;
    throw error;
  }
  let payload = null;
  if (response.status !== 204) {
    try { payload = await response.json(); } catch { payload = null; }
  }
  if (!response.ok) throw new Error(extractDetail(payload, response.status));
  return payload;
}

/* ==========================================================================
   Session
   ========================================================================== */
async function signOut(sendRequest = true, message = "") {
  const token = sessionStorage.getItem(tokenKey);
  let warning = message;
  if (sendRequest && token) {
    try {
      const response = await fetch("/api/logout", {
        method: "POST",
        headers: { Authorization: `Bearer ${token}` },
      });
      if (!response.ok && response.status !== 401) {
        warning = "The server could not confirm that you signed out.";
      }
    } catch {
      warning = "You have been signed out locally. The server session will expire automatically.";
    }
  }
  sessionStorage.removeItem(tokenKey);
  state.loadToken += 1;           // invalide tout chargement en cours
  for (const key of Array.from(timers.keys())) stopTimer(key);
  Object.assign(state, {
    role: null, schema: null, leaderboard: [], fieldMeta: [], groups: [],
    step: 0, loading: false, submitting: false, ready: false, lastResult: null,
  });
  fieldsContainer.replaceChildren();
  hideResult();
  document.body.classList.remove("hc-authenticated");
  document.body.classList.add("hc-login-screen");
  computingPanel.hidden = true;
  loginView.hidden = false;
  appView.hidden = true;
  $("#session-nav").hidden = true;
  $("#app-nav-prediction").hidden = true;
  $("#hero-cta").setAttribute("href", "#login-view");
  setText("#hero-cta-label", "Open professional workspace");
  loginForm.reset();
  restoreRememberedUsername();
  showError(loginError, warning);
  forgotPasswordHelp.hidden = true;
  forgotPasswordLink.setAttribute("aria-expanded", "false");
  setLoginBusy(false);
  if (sendRequest) $("#username").focus();
}

function setLoginBusy(busy) {
  loginSubmit.disabled = busy;
  loginSubmit.classList.toggle("is-loading", busy);
  loginSubmit.setAttribute("aria-busy", String(busy));
  loginSubmitLabel.textContent = busy ? "Signing in…" : "Sign In";
  for (const input of $$("input:not([type='checkbox'])", loginForm)) input.readOnly = busy;
  rememberMe.disabled = busy;
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (loginSubmit.disabled) return;                       // pas de double envoi
  showError(loginError, "");
  const data = new FormData(loginForm);
  const username = String(data.get("username") || "").trim();
  const password = String(data.get("password") || "");
  if (!username) { showError(loginError, "Enter your work email or username."); $("#username").focus(); return; }
  if (!password) { showError(loginError, "Enter your password."); $("#password").focus(); return; }

  setLoginBusy(true);
  try {
    const result = await api("/api/login", {
      method: "POST",
      body: JSON.stringify({ username: data.get("username"), password }),
    });
    if (rememberMe.checked) localStorage.setItem(rememberedUsernameKey, username);
    else localStorage.removeItem(rememberedUsernameKey);
    sessionStorage.setItem(tokenKey, result.access_token);
    loginForm.reset();
    await showApplication(result.role);
  } catch (failure) {
    showError(loginError, failure.message);
    $("#password").focus();
  } finally {
    setLoginBusy(false);
  }
});

$("#toggle-password").addEventListener("click", (event) => {
  const input = $("#password");
  const visible = input.type === "password";
  input.type = visible ? "text" : "password";
  event.currentTarget.setAttribute("aria-pressed", String(visible));
  event.currentTarget.setAttribute("aria-label", visible ? "Hide password" : "Show password");
  event.currentTarget.querySelector("[data-eye-open]").hidden = visible;
  event.currentTarget.querySelector("[data-eye-closed]").hidden = !visible;
});

forgotPasswordLink.addEventListener("click", (event) => {
  event.preventDefault();
  forgotPasswordHelp.hidden = !forgotPasswordHelp.hidden;
  forgotPasswordLink.setAttribute("aria-expanded", String(!forgotPasswordHelp.hidden));
});

$("#logout-button").addEventListener("click", () => signOut());

/* ==========================================================================
   Application
   ========================================================================== */
async function showApplication(userRole) {
  state.role = userRole;
  const text = ROLE_TEXT[userRole] || ROLE_TEXT.clinician;
  document.body.classList.remove("hc-login-screen");
  document.body.classList.add("hc-authenticated");
  loginView.hidden = true;
  appView.hidden = false;
  $("#session-nav").hidden = false;
  $("#app-nav-prediction").hidden = false;
  $("#hero-cta").setAttribute("href", "#assessment");
  setText("#hero-cta-label", "New assessment");
  setText("#role-label", text.label);
  setText("#nav-role", text.label);
  setText("#page-title", text.title);
  setText("#page-description", text.description);
  $("#assessment-subtitle").firstChild.textContent = userRole === "clinician"
    ? "Enter information step by step. Fields marked "
    : userRole === "ml_expert"
      ? "Fields are based on the selected dataset. Fields marked "
      : "Enter patient information. Fields marked ";
  $("#step-badge").textContent = userRole === "clinician" ? "GUIDED ASSESSMENT" : "ASSESSMENT";
  $("#expert-model-container").hidden = userRole !== "ml_expert";
  $("#benchmark-panel").hidden = userRole !== "ml_expert";
  $("#load-error").hidden = true;
  updateControls();
  $("#page-title").focus({ preventScroll: true });
  window.scrollTo({ top: $("#app-view").offsetTop - 10, behavior: reducedMotion ? "auto" : "smooth" });

  try {
    const { categories } = await api("/api/categories");
    state.categories = categories;
    renderCategories();
    await prepareCategory(state.category);
  } catch (failure) {
    if (failure.sessionExpired) return;
    showLoadError(failure.message || "Unable to prepare the application.");
  }
}

function renderCategories() {
  const previous = state.categories.some((c) => c.id === state.category) ? state.category : state.categories[0]?.id;
  state.category = previous;
  categoryOptions.replaceChildren(...state.categories.map((category) => {
    const input = h("input", { type: "radio", name: "category", value: category.id });
    input.checked = category.id === previous;
    input.addEventListener("change", () => {
      if (!input.checked || state.submitting || category.id === state.category) return;
      state.category = category.id;
      prepareCategory(category.id);
    });
    return h("label", { class: "hc-category-card" },
      input,
      h("span", { class: "hc-category-body" },
        icon(CATEGORY_ICONS[category.id] || "fa-stethoscope"),
        h("span", {}, h("strong", { text: category.label }))));
  }));
}

function showLoadError(message) {
  setText("#load-error-text", message);
  $("#load-error").hidden = false;
  announce(message);
}
$("#retry-button").addEventListener("click", () => {
  $("#load-error").hidden = true;
  if (!state.categories.length) {
    showApplication(state.role);
  } else {
    prepareCategory(state.category);
  }
});

/* ---------- Category setup (schema + benchmark) ---------- */
async function prepareCategory(category) {
  const token = ++state.loadToken;
  const isExpert = state.role === "ml_expert";

  Object.assign(state, { loading: true, ready: false, schema: null, leaderboard: [], step: 0 });
  stopTimer("benchmark");
  $("#load-error").hidden = true;
  hideResult();
  showError(formError, "");
  hideErrorSummary();
  fieldsContainer.replaceChildren();
  $("#form-stepper").hidden = true;
  $("#form-progress").hidden = true;
  $("#fields-skeleton").hidden = false;
  $("#benchmark-rows").replaceChildren();
  $("#benchmark-loading").hidden = true;
  setText("#benchmark-status", "");
  modelSelect.replaceChildren();
  const meta = state.categories.find((c) => c.id === category);
  setText("#category-description", state.role === "ml_expert" ? (meta?.description || "") : "");
  setText("#selection-status", "Loading assessment fields…");
  updateControls();

  try {
    /* 1) Schéma : le formulaire s'affiche tout de suite et reste utilisable */
    const schema = await api(`/api/categories/${encodeURIComponent(category)}/schema`);
    if (token !== state.loadToken) return;
    state.schema = schema;
    $("#fields-skeleton").hidden = true;
    renderFields();
    if (isExpert && schema.model_options) {
      modelSelect.replaceChildren(...schema.model_options.map((m) => h("option", { value: m.id, text: m.label })));
    }

    /* Only the ML expert receives model evaluation data. */
    if (isExpert) {
      setText("#selection-status", "Comparing all 15 models across five folds. You can fill in the form while this runs.");
      $("#benchmark-loading").hidden = false;
      startTimer("benchmark", $("#benchmark-timer"));
      announce("Comparing all 15 models. The first run may take several minutes.");
    } else {
      setText("#selection-status", "");
    }

    if (isExpert) {
      const benchmark = await api(`/api/categories/${encodeURIComponent(category)}/benchmark`);
      if (token !== state.loadToken) return;
      state.leaderboard = benchmark.models;
      renderBenchmark();
    }

    setText("#selection-status", isExpert ? "Ranking ready. Choose a model from the table, or keep the top-ranked model." : "");
    state.ready = true;
    announce("Assessment form ready.");
  } catch (failure) {
    if (token !== state.loadToken || failure.sessionExpired) return;
    $("#fields-skeleton").hidden = true;
    const message = failure.message || "Unable to prepare this category.";
    setText("#selection-status", "");
    setText("#benchmark-status", isExpert ? message : "");
    showLoadError(message);
  } finally {
    if (token === state.loadToken) {
      state.loading = false;
      stopTimer("benchmark");
      $("#benchmark-loading").hidden = true;
      updateControls();
    }
  }
}

/* ---------- Fixed recommendation (doctor) ---------- */
function levelFor(value) {
  if (value >= 0.9) return { text: "Very good", caution: false };
  if (value >= 0.8) return { text: "Good", caution: false };
  if (value >= 0.7) return { text: "Moderate", caution: false };
  return { text: "Limited: use caution", caution: true };
}

function metricCard(name, value, std, description) {
  const level = levelFor(value);
  const bar = h("span");
  const card = h("div", { class: "hc-metric" },
    h("div", { class: "hc-metric-top" },
      h("span", { class: "hc-metric-name", text: name }),
      h("span", { class: "hc-metric-value" }, fmtFixed(value, 3),
        Number.isFinite(std) ? h("span", { class: "hc-metric-std", text: ` ± ${fmtFixed(std, 3)}` }) : null)),
    h("div", { class: "hc-metric-bar", role: "img", "aria-label": `${name} : ${fmtFixed(value, 3)} sur 1` }, bar),
    h("p", { text: description }),
    h("span", { class: `hc-tag${level.caution ? " is-caution" : ""}`, text: `Indicative rating: ${level.text}` }));
  afterPaint(() => { bar.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`; });
  return card;
}

function performanceCards(model) {
  return [
    metricCard("Mean F1 (5-fold cross-validation)", model.f1, model.f1_std,
      "Balance between correctly identified positive cases and false alarms. 1 = perfect score. “±” shows variation across folds."),
    metricCard("Mean ROC-AUC", model.roc_auc, model.roc_auc_std,
      "How well the model distinguishes the two classes. 0.5 = chance level; 1 = perfect separation."),
  ];
}

/* ---------- Model ranking (ML expert) ---------- */
function barCell(value) {
  const fill = h("span");
  afterPaint(() => { fill.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`; });
  return h("div", { class: "hc-cell-bar" }, h("b", { text: fmtFixed(value, 3) }), h("i", { "aria-hidden": "true" }, fill));
}

function renderBenchmark() {
  const rows = $("#benchmark-rows");
  rows.replaceChildren(...state.leaderboard.map((model, index) => {
    const pick = h("button", {
      class: "hc-pick",
      type: "button",
      "data-model": model.model,
      "aria-pressed": "false",
      "aria-label": `Evaluate ${model.model_label}, rank ${index + 1}`,
      on: { click: () => selectModel(model.model, true) },
      text: "Select",
    });
    return h("tr", { "data-model": model.model, class: index === 0 ? "is-recommended" : "", style: `animation-delay:${Math.min(index, 14) * 35}ms` },
      h("td", {}, h("span", { class: "hc-rank", text: index + 1 })),
      h("td", {}, model.model_label, index === 0 ? h("span", { class: "hc-tag hc-top-tag", text: "Top F1" }) : null),
      h("td", {}, barCell(model.f1)),
      h("td", {}, barCell(model.roc_auc)),
      h("td", {}, pick));
  }));

  modelSelect.replaceChildren(...state.leaderboard.map((model, index) =>
    h("option", {
      value: model.model,
      text: `${index + 1}. ${model.model_label} — F1 ${fmtFixed(model.f1, 3)} · AUC ${fmtFixed(model.roc_auc, 3)}`,
    })));
  selectModel(state.leaderboard[0].model, false);
  setText("#benchmark-status", "Ranking ready. Scores are cross-validation averages, not medical probabilities.");
}

function selectModel(modelId, userInitiated) {
  modelSelect.value = modelId;
  for (const row of $$("#benchmark-rows tr")) {
    const selected = row.dataset.model === modelId;
    row.classList.toggle("is-selected", selected);
    const button = $(".hc-pick", row);
    button.setAttribute("aria-pressed", String(selected));
    button.textContent = selected ? "Selected ✓" : "Select";
  }
  if (userInitiated) {
    const label = state.leaderboard.find((m) => m.model === modelId)?.model_label || modelId;
    announce(`Selected model: ${label}.`);
  }
}
modelSelect.addEventListener("change", () => selectModel(modelSelect.value, true));

/* ==========================================================================
   Formulaire
   ========================================================================== */
function chunk(list, size) {
  const out = [];
  for (let i = 0; i < list.length; i += size) out.push(list.slice(i, i + size));
  return out;
}

function nearestKey(keys, target) {
  return keys.reduce((best, key) => (Math.abs(key - target) < Math.abs(best - target) ? key : best), keys[0]);
}

function buildField(field, index) {
  const category = state.category;
  const info = glossaryFor(category, field.name);
  const isExpert = state.role === "ml_expert";
  const id = `f${index}`;
  const labelText = info?.label || field.label;
  const unit = info?.unit || "";
  const meta = {
    field, id, kind: field.type === "choice" ? "choice" : "number",
    label: labelText, unit, edited: false, touched: false,
    min: field.minimum ?? null, max: field.maximum ?? null,
  };

  /* Use coded choices only when the codes match the dataset's observed range. */
  let codeKeys = null;
  if (field.type === "number" && info?.codes) {
    const keys = Object.keys(info.codes).map(Number).filter((k) => k >= field.minimum && k <= field.maximum);
    if (keys.length >= 2 && keys.includes(field.minimum) && keys.includes(field.maximum)) codeKeys = keys;
  }

  let input;
  if (field.type === "choice" || codeKeys) {
    input = h("select", { class: "form-control", id: `${id}-input`, name: field.name });
    input.append(h("option", { value: "", text: "— Select —" }));
    if (codeKeys) {
      meta.kind = "codes";
      for (const key of codeKeys) {
        const label = isExpert ? `${info.codes[key]} (${key})` : info.codes[key];
        input.append(h("option", { value: String(key), text: label }));
      }
      const fallback = Number.isFinite(field.default) ? nearestKey(codeKeys, field.default) : null;
      input.value = fallback === null ? "" : String(fallback);
    } else {
      for (const choice of field.choices) input.append(h("option", { value: choice, text: choiceText(category, field.name, choice) }));
      input.value = field.default ?? "";
    }
  } else {
    input = h("input", { class: "form-control", id: `${id}-input`, name: field.name, type: "number", step: "any", inputmode: "decimal" });
    input.value = field.default ?? "";
    if (state.role === "ml_expert" && field.minimum !== null) input.dataset.referenceMinimum = field.minimum;
    if (state.role === "ml_expert" && field.maximum !== null) input.dataset.referenceMaximum = field.maximum;
  }
  input.required = true;
  input.setAttribute("aria-required", "true");
  meta.defaultValue = input.value;
  meta.input = input;

  const hintText = info?.hint
    || (field.type === "choice" ? "Select the value that applies." : "Enter the value using the unit shown.");
  const hintEl = h("p", { class: "hc-hint", id: `${id}-hint`, text: hintText });
  const rangeEl = isExpert && meta.kind === "number" && meta.min !== null && meta.max !== null
    ? h("p", { class: "hc-range", id: `${id}-range`, text: `Observed dataset range: ${fmt(meta.min, 2)}–${fmt(meta.max, 2)}${unit ? ` ${unit}` : ""}` })
    : null;
  const prefill = input.value !== ""
    ? h("span", { class: "hc-prefill-tag", text: "Prefilled placeholder — verify against the patient record" })
    : null;
  meta.errorEl = h("p", { class: "hc-field-error", id: `${id}-err` });
  meta.warnEl = h("p", { class: "hc-field-warning", id: `${id}-warn` });
  input.setAttribute("aria-describedby", [`${id}-hint`, rangeEl ? `${id}-range` : null, `${id}-err`, `${id}-warn`].filter(Boolean).join(" "));

  const label = h("label", { for: input.id },
    labelText, " ", h("span", { class: "hc-required", "aria-hidden": "true", text: "*" }),
    isExpert ? h("span", { class: "hc-var", "aria-hidden": "true", text: field.name }) : null);
  const row = h("div", { class: "hc-input-row" }, input, unit ? h("span", { class: "hc-unit", text: unit, "aria-hidden": "true" }) : null);
  meta.wrapper = h("div", { class: `hc-field${prefill ? "" : " is-edited"}` }, label, row, hintEl, rangeEl, prefill, meta.errorEl, meta.warnEl);

  const onEdit = () => {
    meta.edited = true;
    meta.wrapper.classList.add("is-edited");
    meta.wrapper.classList.remove("is-valid");
    if (meta.touched || meta.errorEl.textContent) validateField(meta);
    else if (meta.kind === "number") checkRange(meta);
    updateProgress();
  };
  input.addEventListener("input", onEdit);
  input.addEventListener("change", onEdit);
  input.addEventListener("blur", () => { meta.touched = true; validateField(meta); });
  return meta;
}

function renderFields() {
  const schema = state.schema;
  const isClinician = state.role === "clinician";
  state.fieldMeta = schema.fields.map(buildField);
  const parts = chunk(state.fieldMeta, FIELDS_PER_STEP);
  state.groups = parts.map((metas, index) => {
    const title = parts.length === 1 ? "Patient information" : `Part ${index + 1} of ${parts.length}`;
    const legend = h("legend", { tabindex: "-1" }, title,
      h("small", { text: `${metas.length} champ${metas.length > 1 ? "s" : ""}` }));
    const element = h("fieldset", { class: "hc-group" }, legend,
      h("div", { class: "fields-grid" }, metas.map((m) => m.wrapper)));
    metas.forEach((m) => { m.group = index; });
    return { title, metas, element, legend, kind: "fields" };
  });
  if (isClinician) {
    const reviewList = h("dl", { class: "hc-recap", id: "review-list" });
    const legend = h("legend", { tabindex: "-1" }, "Review", h("small", { text: "before assessment" }));
    const element = h("fieldset", { class: "hc-group" }, legend,
      h("p", { class: "field-help", text: "Review the entered values. Use “Back” to correct an answer." }),
      reviewList);
    state.groups.push({ title: "Review", metas: [], element, legend, kind: "review", reviewList });
  }
  fieldsContainer.replaceChildren(...state.groups.map((g) => g.element));
  renderStepper();
  setStep(0, false);
  updateProgress();
}

function renderStepper() {
  const stepper = $("#form-stepper");
  const progress = $("#form-progress");
  const isClinician = state.role === "clinician";
  stepper.hidden = !isClinician || state.groups.length < 2;
  progress.hidden = false;
  if (!stepper.hidden) {
    stepper.replaceChildren(h("ol", { class: "hc-stepper" },
      state.groups.map((group, index) => h("li", { class: "hc-stepper-item", "data-step": index },
        h("span", { text: group.kind === "review" ? "Review" : `Step ${index + 1}` })))));
  }
}

function setStep(index, focus = true) {
  const isClinician = state.role === "clinician";
  state.step = Math.max(0, Math.min(index, state.groups.length - 1));
  state.groups.forEach((group, i) => {
    group.element.hidden = isClinician && i !== state.step;
  });
  $$(".hc-stepper-item").forEach((item, i) => {
    item.classList.toggle("is-current", i === state.step);
    item.classList.toggle("is-done", i < state.step);
    if (i === state.step) item.setAttribute("aria-current", "step"); else item.removeAttribute("aria-current");
  });
  if (isClinician) {
    const group = state.groups[state.step];
    if (group?.kind === "review") renderReview(group);
    if (focus) {
      group.legend.focus({ preventScroll: true });
      scrollToElement($("#assessment"));
      announce(`${group.title}. Step ${state.step + 1} of ${state.groups.length}.`);
    }
  }
  updateControls();
}

function currentValue(meta) {
  const raw = meta.input.value;
  if (meta.kind === "choice") return raw;
  return raw === "" ? NaN : Number(raw);
}

function displayValue(meta) {
  const value = meta.input.value;
  if (value === "") return "—";
  if (meta.kind === "choice") return choiceText(state.category, meta.field.name, value);
  if (meta.kind === "codes") return meta.input.selectedOptions[0]?.textContent || value;
  return `${fmt(Number(value), 4)}${meta.unit ? ` ${meta.unit}` : ""}`;
}

function renderReview(group) {
  group.reviewList.replaceChildren(...state.fieldMeta.map((meta) => {
    const untouched = !meta.edited && meta.defaultValue !== "";
    const text = displayValue(meta) + (untouched ? " (prefilled)" : "");
    return h("div", { class: untouched ? "is-flag" : "" }, h("dt", { text: meta.label }), h("dd", { text }));
  }));
}

/* ---------- Validation ---------- */
function checkRange(meta) {
  meta.warnEl.textContent = "";
  if (state.role !== "ml_expert") return false;
  if (meta.kind !== "number" || meta.input.value === "") return false;
  const value = Number(meta.input.value);
  if (!Number.isFinite(value) || meta.min === null || meta.max === null) return false;
  if (value < meta.min || value > meta.max) {
    meta.warnEl.textContent = `Value is outside the observed dataset range (${fmt(meta.min, 2)}–${fmt(meta.max, 2)}). Check the entry; the model may be less reliable outside this range.`;
    return true;
  }
  return false;
}

function validateField(meta) {
  const { input } = meta;
  let error = "";
  if (meta.kind === "number") {
    if (input.validity.badInput) error = "Enter a valid number (for example, 12.5).";
    else if (input.value.trim() === "") error = "This field is required.";
    else if (!Number.isFinite(Number(input.value))) error = "Enter a valid number (for example, 12.5).";
  } else if (input.value === "") {
    error = "Select a value.";
  }
  meta.errorEl.textContent = error;
  meta.wrapper.classList.toggle("is-invalid", Boolean(error));
  meta.wrapper.classList.toggle("is-valid", !error && meta.touched);
  if (error) input.setAttribute("aria-invalid", "true"); else input.removeAttribute("aria-invalid");
  if (error) meta.warnEl.textContent = ""; else checkRange(meta);
  return error;
}

function validateMetas(metas) {
  const problems = [];
  for (const meta of metas) {
    meta.touched = true;
    const message = validateField(meta);
    if (message) problems.push({ meta, message });
  }
  return problems;
}

function hideErrorSummary() { errorSummary.hidden = true; errorSummary.replaceChildren(); }

function showErrorSummary(problems) {
  const list = h("ul", {}, problems.map(({ meta, message }) =>
    h("li", {}, h("button", { type: "button", on: { click: () => focusField(meta) }, text: `${meta.label} — ${message}` }))));
  errorSummary.replaceChildren(
    h("strong", { text: `${problems.length} field${problems.length > 1 ? "s" : ""} to correct before continuing:` }), list);
  errorSummary.hidden = false;
  errorSummary.focus({ preventScroll: true });
  scrollToElement(errorSummary, "center");
}

function focusField(meta) {
  if (state.role === "clinician" && meta.group !== state.step) setStep(meta.group, false);
  meta.input.focus();
  scrollToElement(meta.wrapper, "center");
}

/* ---------- Progression & boutons ---------- */
function updateProgress() {
  const total = state.fieldMeta.length;
  if (!total) return;
  const edited = state.fieldMeta.filter((m) => m.edited || m.defaultValue === "").length;
  $("#form-progress-bar").style.width = `${(edited / total) * 100}%`;
  setText(
    "#form-progress-text",
    `${edited} of ${total} field${edited === 1 ? "" : "s"} entered or changed. Please verify prefilled information against the patient record.`,
  );
}

function updateControls() {
  const isClinician = state.role === "clinician";
  const lastStep = state.groups.length - 1;
  const onReview = isClinician && state.step === lastStep;
  const busy = state.loading || state.submitting;

  for (const input of $$("input[name='category']")) input.disabled = state.submitting;
  for (const meta of state.fieldMeta) meta.input.disabled = state.submitting;
  modelSelect.disabled = state.submitting || state.leaderboard.length === 0;
  for (const button of $$(".hc-pick")) button.disabled = state.submitting;
  clearButton.disabled = state.submitting || state.fieldMeta.length === 0;
  backButton.hidden = !isClinician || state.step === 0;
  backButton.disabled = state.submitting;
  nextButton.hidden = !isClinician || onReview || state.groups.length < 2;
  nextButton.disabled = state.submitting || state.fieldMeta.length === 0;
  predictButton.hidden = isClinician && !onReview && state.groups.length > 1;

  predictButton.disabled = busy || !state.ready;
  predictButton.classList.toggle("is-loading", busy);
  predictButton.setAttribute("aria-busy", String(busy));
  predictButtonLabel.textContent = state.submitting
    ? "Calculating…"
    : state.loading
      ? (state.role === "ml_expert" ? "Comparing models…" : "Preparing assessment…")
      : "Run experimental assessment";
  predictionForm.setAttribute("aria-busy", String(busy));
}

/* ---------- Navigation clinicien ---------- */
nextButton.addEventListener("click", () => {
  const group = state.groups[state.step];
  hideErrorSummary();
  const problems = validateMetas(group.metas);
  if (problems.length) { showErrorSummary(problems); return; }
  setStep(state.step + 1);
});
backButton.addEventListener("click", () => { hideErrorSummary(); setStep(state.step - 1); });

clearButton.addEventListener("click", () => {
  for (const meta of state.fieldMeta) {
    meta.input.value = "";
    meta.edited = true;
    meta.touched = false;
    meta.wrapper.classList.add("is-edited");
    meta.wrapper.classList.remove("is-invalid", "is-valid");
    meta.errorEl.textContent = "";
    meta.warnEl.textContent = "";
    meta.input.removeAttribute("aria-invalid");
  }
  hideErrorSummary();
  showError(formError, "");
  updateProgress();
  setStep(0, false);
  state.fieldMeta[0]?.input.focus();
  announce("All fields have been cleared. Enter values before running the assessment.");
});

/* ==========================================================================
   Submission
   ========================================================================== */
predictionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.submitting || state.loading || !state.ready || !state.schema) return;   // anti double soumission

  if (state.role === "clinician" && state.step < state.groups.length - 1) {          // « Entrée » = étape suivante
    nextButton.click();
    return;
  }
  hideErrorSummary();
  showError(formError, "");
  const problems = validateMetas(state.fieldMeta);
  if (problems.length) { showErrorSummary(problems); return; }

  const values = {};
  for (const meta of state.fieldMeta) {
    values[meta.field.name] = meta.field.type === "number" ? Number(meta.input.value) : meta.input.value;
  }
  const request = { category: state.category, values };
  if (state.role === "ml_expert") request.model = modelSelect.value;

  const snapshot = state.fieldMeta.map((meta) => ({
    label: meta.label,
    name: meta.field.name,
    value: displayValue(meta),
    prefilled: !meta.edited && meta.defaultValue !== "",
    outOfRange: checkRange(meta),
  }));

  state.submitting = true;
  hideResult();
  $("#result-placeholder").hidden = true;
  computingPanel.hidden = false;
  setText("#computing-text", state.role === "ml_expert"
    ? "Checking the input and running the selected model. The first assessment for a category may take longer."
    : "Reviewing the entered information and preparing the assessment.");
  startTimer("compute", $("#computing-timer"));
  updateControls();
  announce("Assessment in progress.");
  scrollToElement(computingPanel, "center");

  try {
    const result = await api("/api/predict", { method: "POST", body: JSON.stringify(request) });
    state.lastResult = { result, request, snapshot };
    renderResult(result, snapshot);
  } catch (failure) {
    if (!failure.sessionExpired) {
      showError(formError, failure.message);
      announce(`Error: ${failure.message}`);
      scrollToElement(formError, "center");
    }
  } finally {
    state.submitting = false;
    stopTimer("compute");
    computingPanel.hidden = true;
    if (resultPanel.hidden) $("#result-placeholder").hidden = false;
    updateControls();
  }
});

/* ==========================================================================
   Result
   ========================================================================== */
function hideResult() {
  resultPanel.hidden = true;
  $("#result-placeholder").hidden = false;
  resultPanel.classList.remove("tone-positive", "tone-negative");
  resultContent.replaceChildren();
}

function predictionSentence(result, role) {
  const condition = (result.category_label || "this condition").toLowerCase();
  if (role === "ml_expert") {
    return result.prediction === 1
      ? `Prediction: The model found a pattern associated with ${condition}.`
      : `Prediction: The model did not find a pattern associated with ${condition}.`;
  }
  if (role === "doctor") {
    return result.prediction === 1
      ? `Clinical decision support: The entered findings are associated with a pattern seen in ${condition}.`
      : `Clinical decision support: The entered findings do not show that pattern; this does not exclude ${condition}.`;
  }
  return result.prediction === 1
    ? `Result: The information entered matches a pattern sometimes seen with ${condition}.`
    : `Result: The information entered did not match that pattern. This does not mean the person is healthy.`;
}

function insightFact(label, value, note) {
  return h("div", { class: "hc-role-fact" },
    h("span", { text: label }),
    h("strong", { text: value }),
    h("small", { text: note }));
}

function roleInsightCard(role, result, snapshot, flaggedRange, flaggedPrefill) {
  if (role === "clinician") {
    return h("section", { class: "hc-role-insight is-clinician", "aria-label": "Care team summary" },
      h("div", { class: "hc-role-insight-heading" },
        h("p", { class: "hc-role-insight-kicker", text: "CLINICIAN VIEW" }),
        h("h4", {}, icon("fa-comments-o"), "Next steps")),
      h("p", { class: "hc-role-insight-copy", text: "Share this result with the responsible healthcare professional. They can review it with the person's symptoms, health history, and other test results." }),
      h("div", { class: "hc-role-insight-facts" },
        insightFact("Prefilled information", `${flaggedPrefill.length} of ${snapshot.length}`, "Confirm it against the patient record.")));
  }

  if (role === "doctor") {
    return h("section", { class: "hc-role-insight is-doctor", "aria-label": "Doctor summary" },
      h("div", { class: "hc-role-insight-heading" },
        h("p", { class: "hc-role-insight-kicker", text: "DOCTOR VIEW" }),
        h("h4", {}, icon("fa-user-md"), "Clinical interpretation")),
      h("p", { class: "hc-role-insight-copy", text: "Correlate this finding with the patient's presenting symptoms, relevant history, physical examination, and diagnostic work-up. It is not diagnostic in isolation." }),
      h("div", { class: "hc-role-insight-facts" },
        insightFact("Clinical correlation", "History · examination · investigations", "Interpret in the context of the full presentation."),
        insightFact("Entries to confirm", `${flaggedPrefill.length} of ${snapshot.length}`, "Verify prefilled information against the patient record.")));
  }

  const performance = result.model_performance;
  const modelLabel = result.technical?.model_label || performance?.model_label || "Unavailable";
  const validationFolds = performance?.cv_folds || 5;
  const selectedIndex = state.leaderboard.findIndex((model) => model.model === result.technical?.model);
  const selectedRank = selectedIndex >= 0 ? `${selectedIndex + 1} of ${state.leaderboard.length}` : "Not ranked";
  const leader = state.leaderboard[0];
  const f1Gap = leader && Number.isFinite(performance?.f1)
    ? fmtFixed(Math.max(0, leader.f1 - performance.f1), 3)
    : "Unavailable";
  const validation = performance
    ? `${fmtFixed(performance.f1, 3)} F1 · ${fmtFixed(performance.roc_auc, 3)} ROC-AUC`
    : "Unavailable";

  return h("section", { class: "hc-role-insight is-expert", "aria-label": "ML expert summary" },
    h("div", { class: "hc-role-insight-heading" },
      h("p", { class: "hc-role-insight-kicker", text: "ML EXPERT VIEW" }),
      h("h4", {}, icon("fa-bar-chart"), "Selected model evidence")),
    h("p", { class: "hc-role-insight-copy", text: "Compare this model with alternatives before drawing conclusions. Cross-validation scores describe dataset performance, not patient-level certainty." }),
    h("div", { class: "hc-role-insight-facts" },
      insightFact("Selected model", modelLabel, `Current ranking: ${selectedRank} by mean F1.`),
      insightFact(`${validationFolds}-fold validation`, validation, "ROC-AUC breaks F1 ties."),
      insightFact("F1 gap to leader", f1Gap, "A gap of 0.000 means this model leads the ranking.")));
}

function renderResult(result, snapshot) {
  const role = state.role;
  const detailed = role === "ml_expert";
  const positive = result.prediction === 1;
  const categoryLabel = result.category_label || "this category";
  const performance = result.model_performance;
  const flaggedRange = detailed ? snapshot.filter((s) => s.outOfRange) : [];
  const flaggedPrefill = snapshot.filter((s) => s.prefilled);

  resultPanel.classList.toggle("tone-positive", positive);
  resultPanel.classList.toggle("tone-negative", !positive);

  const headline = predictionSentence(result, role);

  /* --- En-tête --- */
  const chips = [
    h("span", { class: "hc-chip is-exp" }, icon("fa-flask"), " Experimental result"),
    h("span", { class: "hc-chip" }, icon("fa-ban"), " Not a diagnosis"),
    h("span", { class: "hc-chip" }, icon("fa-folder-open"), ` ${categoryLabel}`),
  ];
  if (detailed && result.technical?.model_label) chips.push(h("span", { class: "hc-chip" }, icon("fa-cogs"), ` ${result.technical.model_label}`));

  const head = h("div", { class: "hc-result-head" },
    h("div", { class: "hc-result-icon" }, icon("fa-stethoscope")),
    h("div", {},
      h("p", { class: "eyebrow", text: role === "ml_expert" ? "MODEL PREDICTION" : role === "doctor" ? "CLINICAL DECISION SUPPORT" : "ASSESSMENT RESULT" }),
      h("h3", { id: "result-title", tabindex: "-1", text: headline }),
      h("p", { class: "hc-result-sub", text: "Based on the entered information." }),
      h("div", { class: "hc-chip-row" }, chips)));

  const interpretation = role === "ml_expert"
    ? positive
      ? `The entered values are more similar to those of positive-class patients in the “${categoryLabel}” dataset than to those in the negative class.`
      : `The entered values are more similar to those of negative-class patients in the “${categoryLabel}” dataset than to those in the positive class.`
    : role === "doctor"
      ? positive
        ? `The entered clinical profile shows findings associated with ${categoryLabel}. Correlate with the patient's presentation and diagnostic work-up.`
        : `The entered findings do not show the pattern associated with ${categoryLabel}. Correlate with the clinical presentation.`
      : positive
        ? `The information entered is similar to patterns sometimes seen with ${categoryLabel}.`
        : `The information entered did not match a pattern associated with ${categoryLabel}.`;
  const interpretationContext = role === "ml_expert"
    ? "The model compares a profile with past examples. It does not know about symptoms, medical history, or tests that are not included in this form."
    : role === "doctor"
      ? "This finding is adjunctive and should not be used as a standalone diagnosis."
      : "This result only uses the information entered here. It cannot replace a conversation with a healthcare professional.";

  /* --- Role-appropriate interpretation --- */
  const explain = h("div", { class: "hc-card" },
    h("h4", {}, icon("fa-lightbulb-o"), "How to read this result"),
    h("p", {}, `${interpretation} `,
      h("strong", { text: positive
        ? (role === "doctor" ? "This is not a diagnosis." : "This does not confirm the condition.")
        : (role === "doctor" ? "This does not rule out the condition." : "This does not rule out a health condition.") })),
    h("p", { text: interpretationContext }),
    detailed && Number.isFinite(result.positive_score)
      ? h("p", { text: "The score shows which class the model favors. It is not calibrated and is not a probability of disease." })
      : null);

  /* --- Expert score or patient-information review --- */
  let side;
  if (detailed && Number.isFinite(result.positive_score)) {
    const score = result.positive_score * 100;
    const number = h("b", { text: "0.0" });
    const fill = h("span", { class: "hc-gauge-fill" });
    side = h("div", { class: "hc-card" },
      h("h4", {}, icon("fa-tachometer"), "Model score"),
      h("div", { class: "hc-gauge" },
        h("div", { class: "hc-gauge-value" }, number, h("span", { text: "% — positive-class score (not calibrated)" })),
        h("div", { class: "hc-gauge-track", role: "img", "aria-label": `Uncalibrated positive-class score: ${fmtFixed(score, 1)} percent` },
          fill, h("span", { class: "hc-gauge-mid" })),
        h("div", { class: "hc-gauge-scale", "aria-hidden": "true" }, h("span", { text: "0% · negative class" }), h("span", { text: "100% · positive class" }))),
      h("p", { text: `The decision threshold is around 50%; this score is ${fmtFixed(score, 1)}%.` }));
    animateNumber(number, score, 1);
    afterPaint(() => { fill.style.width = `${Math.max(2, Math.min(100, score))}%`; });
  } else {
    side = h("div", { class: `hc-card${flaggedRange.length || flaggedPrefill.length ? " is-caution" : ""}` },
      h("h4", {}, icon(role === "doctor" ? "fa-user-md" : "fa-search"), role === "doctor" ? "Patient information review" : "Information to confirm"),
      attentionContent(flaggedRange, flaggedPrefill, role));
  }

  /* --- Role-specific next steps --- */
  const recoItems = [];
  const roleAction = role === "clinician"
    ? "Share this result with the responsible doctor for review alongside the patient's complete record."
    : role === "doctor"
      ? "Correlate the finding with the patient's history, presenting symptoms, examination, and investigations."
      : "Compare the selected model with other candidates and assess result stability before drawing conclusions.";
  recoItems.push([role === "ml_expert" ? "fa-cogs" : "fa-user-md", false, roleAction]);
  recoItems.push(["fa-pencil-square-o", false, role === "ml_expert"
    ? "Check the entered values before interpreting the result. An incorrect or unreviewed value can affect the output."
    : "Verify the entered information and units against the patient record."]);
  recoItems.push(["fa-hand-paper-o", false, role === "ml_expert"
    ? "Do not change care based solely on this result. This experimental tool has not been clinically validated."
    : role === "doctor"
      ? "Do not make treatment decisions from this result alone; integrate it with a complete clinical assessment."
      : "Do not make care decisions from this result alone; discuss it with a healthcare professional."]);
  recoItems.push(["fa-info-circle", false, role === "ml_expert"
    ? (positive ? "A positive model result does not confirm a disease." : "A negative model result does not rule out a disease.")
    : role === "doctor"
      ? (positive ? "A positive finding does not establish a diagnosis." : "A negative finding does not exclude disease.")
      : (positive ? "This result does not confirm a condition." : "This result does not rule out a condition. If there are symptoms or concerns, talk with a healthcare professional.")]);
  if (flaggedPrefill.length) {
    recoItems.push(["fa-exclamation-triangle", true, `${flaggedPrefill.length} field${flaggedPrefill.length === 1 ? "" : "s"} contain prefilled placeholders. Confirm them against the patient record.`]);
  }
  if (flaggedRange.length) {
    recoItems.push(["fa-exclamation-triangle", true, `${flaggedRange.length} value${flaggedRange.length === 1 ? "" : "s"} fall${flaggedRange.length === 1 ? "s" : ""} outside the observed dataset range; the model may be less reliable for these values.`]);
  }
  if (detailed && performance && levelFor(performance.roc_auc).caution) {
    recoItems.push(["fa-exclamation-triangle", true, "The model showed limited ability to distinguish the two classes for this category during evaluation (ROC-AUC). Interpret this result with extra caution."]);
  }
  const recommendationTitle = role === "clinician"
    ? "Next steps for the care team"
    : role === "doctor"
      ? "Clinical review"
      : "Model analysis checklist";
  const reco = h("div", { class: "hc-card is-reco hc-card-wide" },
    h("h4", {}, icon("fa-list-ul"), recommendationTitle),
    h("ul", { class: "hc-reco-list" }, recoItems.map(([ico, warn, text], i) =>
      h("li", { class: warn ? "is-warn" : "", style: `animation-delay:${120 + i * 70}ms` }, icon(ico), h("span", { text })))));

  const grid = h("div", { class: "hc-result-grid" }, explain, side);

  /* --- Model performance (ML expert only) --- */
  const blocks = [head, roleInsightCard(role, result, snapshot, flaggedRange, flaggedPrefill), grid];
  if (detailed && performance) {
    blocks.push(h("div", { class: "hc-card hc-card-wide", style: "margin-top:18px" },
      h("h4", {}, icon("fa-bar-chart"), "Performance of the selected model"),
      h("p", { text: `Metrics measured across ${performance.cv_folds || 5}-fold cross-validation for “${performance.model_label}”. They describe overall model performance on the dataset, not the certainty of this individual result.` }),
      h("div", { class: "hc-metrics" }, performanceCards(performance))));
  }
  const recoWrap = h("div", { style: "margin-top:18px" }, reco);
  blocks.push(recoWrap);

  /* --- Détails dépliables --- */
  blocks.push(h("details", { class: "hc-details" },
    h("summary", {}, icon("fa-list-alt"), "Review entered values"),
    h("div", {}, h("dl", { class: "hc-recap" }, snapshot.map((s) =>
      h("div", { class: detailed && s.outOfRange ? "is-flag" : "" },
        h("dt", { text: s.label }),
        h("dd", { text: s.value + (s.prefilled ? " (prefilled)" : "") })))))));

  if (detailed && result.technical) {
    const details = [
      ["Dataset", result.technical.dataset],
      ["Training observations", fmt(result.technical.training_rows, 0)],
      ["Features", fmt(result.technical.feature_count, 0)],
      ["Model", result.technical.model_label],
      ["Predicted dataset class", result.prediction_label],
    ];
    if (performance) {
      details.push(
        ["Mean F1 (5-fold cross-validation)", fmtFixed(performance.f1, 4)],
        ["Mean ROC-AUC", fmtFixed(performance.roc_auc, 4)],
        ["Selection method", result.selection_method === "expert" ? "Selected by ML expert" : "Highest cross-validated F1"],
      );
    }
    blocks.push(h("details", { class: "hc-details" },
      h("summary", {}, icon("fa-cogs"), "Technical details"),
      h("div", {}, h("dl", { class: "technical-grid", id: "technical-details" }, details.map(([term, value]) =>
        h("div", {}, h("dt", { text: term }), h("dd", { text: String(value) })))))));
  }

  /* --- Avertissement & actions --- */
  blocks.push(h("div", { class: "hc-disclaimer", role: "note" },
    icon("fa-exclamation-triangle"),
    h("div", {},
      h("strong", { text: "Experimental result — not a diagnosis." }),
      h("p", { id: "result-disclaimer", text: result.disclaimer || "This experimental result is not a diagnosis and does not replace an assessment by a healthcare professional." }))));

  const copyButton = h("button", { class: "quiet-button", type: "button", on: { click: () => copySummary(copyButton) } }, icon("fa-clipboard"), " Copy summary");
  blocks.push(h("div", { class: "hc-result-actions" },
    h("button", { class: "section-btn btn btn-default primary-button", type: "button", on: { click: newEvaluation } },
      icon("fa-plus"), " New assessment"),
    h("button", { class: "quiet-button", type: "button", on: { click: editValues } }, icon("fa-pencil"), " Edit values"),
    copyButton,
    h("button", { class: "quiet-button", type: "button", on: { click: () => window.print() } }, icon("fa-print"), " Imprimer")));

  resultContent.replaceChildren(...blocks);
  resultPanel.hidden = false;
  $("#result-placeholder").hidden = true;
  $("#result-title").focus({ preventScroll: true });
  scrollToElement(resultPanel, "start");
  announce(`Result available. ${headline} Experimental result, not a diagnosis.`);
}

function attentionContent(flaggedRange, flaggedPrefill, role) {
  if (role !== "ml_expert") {
    return h("p", { text: flaggedPrefill.length
      ? `${flaggedPrefill.length} field${flaggedPrefill.length === 1 ? "" : "s"} still contain prefilled placeholders. Confirm them against the patient record.`
      : "Confirm the entered information and measurements against the patient record." });
  }
  if (!flaggedRange.length && !flaggedPrefill.length) {
    return h("p", { text: "All values have been entered or confirmed and fall within the observed dataset range." });
  }
  const items = [];
  if (flaggedPrefill.length) {
    items.push(h("p", { text: `${flaggedPrefill.length} field${flaggedPrefill.length === 1 ? "" : "s"} still use a typical prefilled value: ${flaggedPrefill.slice(0, 5).map((f) => f.label).join(", ")}${flaggedPrefill.length > 5 ? "…" : ""}.` }));
  }
  if (flaggedRange.length) {
    items.push(h("p", { text: `Outside the observed dataset range: ${flaggedRange.map((f) => f.label).join(", ")}.` }));
  }
  return h("div", {}, items);
}

function summaryText() {
  const { result, snapshot } = state.lastResult;
  const lines = [
    predictionSentence(result, state.role),
    state.role === "ml_expert"
      ? "Experimental model output — not a diagnosis."
      : "Experimental decision-support result — not a diagnosis.",
  ];
  if (state.role === "ml_expert") {
    if (Number.isFinite(result.positive_score)) lines.push(`Uncalibrated positive-class score: ${fmtFixed(result.positive_score * 100, 1)}%`);
    if (result.technical?.model_label) lines.push(`Model: ${result.technical.model_label}`);
    if (result.model_performance) lines.push(`Mean F1: ${fmtFixed(result.model_performance.f1, 3)} · ROC-AUC: ${fmtFixed(result.model_performance.roc_auc, 3)}`);
  }
  lines.push("", "Entered values:", ...snapshot.map((s) => `- ${s.label}: ${s.value}${s.prefilled ? " (prefilled)" : ""}`));
  lines.push("", result.disclaimer || "This experimental result is not a diagnosis and does not replace an assessment by a healthcare professional.");
  return lines.join("\n");
}

async function copySummary(button) {
  const text = summaryText();
  let copied = false;
  try {
    await navigator.clipboard.writeText(text);
    copied = true;
  } catch {
    const area = h("textarea", { "aria-hidden": "true", style: "position:fixed;opacity:0" });
    area.value = text;
    document.body.append(area);
    area.select();
    try { copied = document.execCommand("copy"); } catch { copied = false; }
    area.remove();
  }
  const original = button.innerHTML;
  button.textContent = copied ? "Summary copied ✓" : "Unable to copy";
  announce(copied ? "Summary copied to the clipboard." : "The summary could not be copied.");
  window.setTimeout(() => { button.innerHTML = original; }, 2200);
}

function newEvaluation() {
  hideResult();
  hideErrorSummary();
  showError(formError, "");
  if (state.schema) renderFields();            // retour aux valeurs typiques du jeu de données
  updateControls();
  scrollToElement($("#assessment"));
  const first = state.role === "clinician" ? state.groups[0]?.legend : state.fieldMeta[0]?.input;
  first?.focus({ preventScroll: true });
  announce("New assessment ready.");
}

function editValues() {
  if (state.role === "clinician") setStep(0, false);
  scrollToElement($("#assessment"));
  (state.role === "clinician" ? state.groups[0]?.legend : state.fieldMeta[0]?.input)?.focus({ preventScroll: true });
}

/* ==========================================================================
   Démarrage : reprise de session
   ========================================================================== */
if (sessionStorage.getItem(tokenKey)) {
  api("/api/me")
    .then((user) => showApplication(user.role))
    .catch((failure) => { if (!failure.sessionExpired) signOut(false); });
}
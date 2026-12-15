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
const FIELDS_PER_STEP = 6;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* ---------- État ---------- */
const state = {
  role: null,
  categories: [],
  category: null,
  schema: null,
  leaderboard: [],
  recommended: null,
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
    label: "CLINICIEN",
    title: "Parcours de dépistage guidé",
    description: "Répondez aux questions étape par étape. Le modèle adapté est choisi automatiquement ; vous obtenez un résultat expliqué simplement.",
  },
  doctor: {
    label: "DOCTEUR",
    title: "Suivi de l'analyse",
    description: "Le modèle recommandé à partir des résultats du notebook est sélectionné automatiquement. Ses indicateurs de fiabilité sont affichés et expliqués.",
  },
  ml_expert: {
    label: "EXPERT ML",
    title: "Évaluation des modèles",
    description: "Comparez les 15 modèles par catégorie, choisissez celui à tester, puis examinez le résultat et ses détails techniques.",
  },
};

const CATEGORY_ICONS = {
  heart: "fa-heartbeat",
  liver: "fa-flask",
  diabetes: "fa-tint",
  kidney: "fa-filter",
};

/* ==========================================================================
   Glossaire des variables
   Définitions factuelles des colonnes des jeux de données (Cleveland, ILPD,
   dépistage précoce du diabète, maladie rénale chronique). Aucune valeur
   « normale » ni conseil médical n'est indiqué : seules les définitions et
   les codages du jeu de données sont fournis.
   ========================================================================== */
const YES_NO = { 0: "Non", 1: "Oui" };

const GLOSSARY = {
  heart: {
    age: { label: "Âge", unit: "ans", hint: "Âge du patient, en années." },
    sex: { label: "Sexe", codes: { 0: "Femme", 1: "Homme" }, hint: "Codage du jeu de données : 1 = homme, 0 = femme." },
    cp: {
      label: "Type de douleur thoracique",
      codes: { 1: "Angine typique", 2: "Angine atypique", 3: "Douleur non angineuse", 4: "Asymptomatique" },
      hint: "Catégorie de douleur thoracique, selon le codage du jeu Cleveland (1 à 4).",
    },
    trestbps: { label: "Pression artérielle au repos", unit: "mm Hg", hint: "Pression artérielle systolique mesurée au repos, à l'admission." },
    chol: { label: "Cholestérol sérique", unit: "mg/dl", hint: "Taux de cholestérol sérique." },
    fbs: { label: "Glycémie à jeun supérieure à 120 mg/dl", codes: YES_NO, hint: "Indique si la glycémie à jeun dépasse 120 mg/dl." },
    restecg: {
      label: "Électrocardiogramme au repos",
      codes: { 0: "Normal", 1: "Anomalie de l'onde ST-T", 2: "Hypertrophie ventriculaire gauche probable" },
      hint: "Résultat de l'ECG au repos, selon le codage du jeu de données.",
    },
    thalach: { label: "Fréquence cardiaque maximale atteinte", unit: "bpm", hint: "Fréquence cardiaque maximale atteinte pendant l'épreuve d'effort." },
    exang: { label: "Angine provoquée par l'effort", codes: YES_NO, hint: "Indique si l'effort a provoqué une douleur de type angine." },
    oldpeak: { label: "Sous-décalage du segment ST à l'effort", hint: "Dépression du segment ST induite par l'effort par rapport au repos (unité du jeu de données)." },
    slope: {
      label: "Pente du segment ST à l'effort maximal",
      codes: { 1: "Ascendante", 2: "Plate", 3: "Descendante" },
      hint: "Orientation du segment ST au pic de l'effort.",
    },
    ca: {
      label: "Vaisseaux principaux colorés (fluoroscopie)",
      codes: { 0: "0 vaisseau", 1: "1 vaisseau", 2: "2 vaisseaux", 3: "3 vaisseaux" },
      hint: "Nombre de vaisseaux principaux (de 0 à 3) colorés lors de la fluoroscopie.",
    },
    thal: {
      label: "Scintigraphie au thallium",
      codes: { 3: "Normale", 6: "Défaut fixe", 7: "Défaut réversible" },
      hint: "Résultat de l'examen de scintigraphie, selon le codage du jeu de données (3, 6 ou 7).",
    },
  },
  liver: {
    age: { label: "Âge", unit: "ans", hint: "Âge du patient, en années." },
    gender: { label: "Sexe", hint: "Sexe tel qu'enregistré dans le jeu ILPD." },
    tb: { label: "Bilirubine totale", hint: "Mesure biologique « Total Bilirubin » du jeu ILPD (unité du jeu de données)." },
    db: { label: "Bilirubine directe", hint: "Mesure biologique « Direct Bilirubin » du jeu ILPD (unité du jeu de données)." },
    alkphos: { label: "Phosphatase alcaline", hint: "Mesure biologique « Alkaline Phosphotase » du jeu ILPD (unité du jeu de données)." },
    sgpt: { label: "ALAT (alanine aminotransférase)", hint: "Mesure biologique « Sgpt » du jeu ILPD (unité du jeu de données)." },
    sgot: { label: "ASAT (aspartate aminotransférase)", hint: "Mesure biologique « Sgot » du jeu ILPD (unité du jeu de données)." },
    tp: { label: "Protéines totales", hint: "Mesure biologique « Total Proteins » du jeu ILPD (unité du jeu de données)." },
    alb: { label: "Albumine", hint: "Mesure biologique « Albumin » du jeu ILPD (unité du jeu de données)." },
    ag: { label: "Rapport albumine / globuline", hint: "Rapport « A/G Ratio » du jeu ILPD." },
    agratio: { label: "Rapport albumine / globuline", hint: "Rapport « A/G Ratio » du jeu ILPD." },
  },
  diabetes: {
    age: { label: "Âge", unit: "ans", hint: "Âge du patient, en années." },
    gender: { label: "Sexe", hint: "Sexe tel qu'enregistré dans le jeu de dépistage." },
    polyuria: { label: "Polyurie (urines abondantes)", hint: "Signe présent (Oui) ou absent (Non), tel que recueilli dans le jeu de dépistage." },
    polydipsia: { label: "Polydipsie (soif excessive)", hint: "Signe présent (Oui) ou absent (Non)." },
    suddenweightloss: { label: "Perte de poids soudaine", hint: "Signe présent (Oui) ou absent (Non)." },
    weakness: { label: "Faiblesse", hint: "Signe présent (Oui) ou absent (Non)." },
    polyphagia: { label: "Polyphagie (faim excessive)", hint: "Signe présent (Oui) ou absent (Non)." },
    genitalthrush: { label: "Mycose génitale", hint: "Signe présent (Oui) ou absent (Non)." },
    visualblurring: { label: "Vision floue", hint: "Signe présent (Oui) ou absent (Non)." },
    itching: { label: "Démangeaisons", hint: "Signe présent (Oui) ou absent (Non)." },
    irritability: { label: "Irritabilité", hint: "Signe présent (Oui) ou absent (Non)." },
    delayedhealing: { label: "Cicatrisation retardée", hint: "Signe présent (Oui) ou absent (Non)." },
    partialparesis: { label: "Parésie partielle", hint: "Faiblesse musculaire partielle : présente (Oui) ou absente (Non)." },
    musclestiffness: { label: "Raideur musculaire", hint: "Signe présent (Oui) ou absent (Non)." },
    alopecia: { label: "Alopécie (perte de cheveux)", hint: "Signe présent (Oui) ou absent (Non)." },
    obesity: { label: "Obésité", hint: "Présente (Oui) ou absente (Non), telle que renseignée dans le jeu de dépistage." },
  },
  kidney: {
    age: { label: "Âge", unit: "ans", hint: "Âge du patient, en années." },
    bp: { label: "Pression artérielle", unit: "mm Hg", hint: "Pression artérielle, telle que renseignée dans le jeu de données." },
    sg: { label: "Densité urinaire", hint: "Densité des urines (« specific gravity »)." },
    al: { label: "Albumine dans les urines", hint: "Niveau d'albumine urinaire, sur l'échelle de 0 à 5 du jeu de données." },
    su: { label: "Sucre dans les urines", hint: "Niveau de sucre urinaire, sur l'échelle de 0 à 5 du jeu de données." },
    rbc: { label: "Globules rouges dans les urines", hint: "Résultat qualitatif : normal ou anormal." },
    pc: { label: "Cellules de pus dans les urines", hint: "Résultat qualitatif : normal ou anormal." },
    pcc: { label: "Amas de cellules de pus", hint: "Présents ou non, selon le jeu de données." },
    ba: { label: "Bactéries dans les urines", hint: "Présentes ou non, selon le jeu de données." },
    bgr: { label: "Glycémie aléatoire", unit: "mg/dl", hint: "Glycémie mesurée à un moment quelconque (non à jeun)." },
    bu: { label: "Urée sanguine", unit: "mg/dl", hint: "Taux d'urée dans le sang." },
    sc: { label: "Créatinine sérique", unit: "mg/dl", hint: "Taux de créatinine dans le sang." },
    sod: { label: "Sodium", unit: "mEq/l", hint: "Taux de sodium dans le sang." },
    pot: { label: "Potassium", unit: "mEq/l", hint: "Taux de potassium dans le sang." },
    hemo: { label: "Hémoglobine", unit: "g/dl", hint: "Taux d'hémoglobine dans le sang." },
    pcv: { label: "Hématocrite (volume globulaire)", hint: "Volume occupé par les globules rouges dans le sang, tel que renseigné dans le jeu." },
    wbcc: { label: "Globules blancs", unit: "cell./mm³", hint: "Nombre de globules blancs (« cells/cumm »)." },
    rbcc: { label: "Globules rouges", unit: "mill./mm³", hint: "Nombre de globules rouges (« millions/cmm »)." },
    htn: { label: "Hypertension", hint: "Antécédent d'hypertension : oui ou non." },
    dm: { label: "Diabète sucré", hint: "Antécédent de diabète : oui ou non." },
    cad: { label: "Maladie coronarienne", hint: "Antécédent de maladie coronarienne : oui ou non." },
    appet: { label: "Appétit", hint: "Appétit noté « bon » ou « mauvais » dans le jeu de données." },
    pe: { label: "Œdème des pieds", hint: "Présent ou non." },
    ane: { label: "Anémie", hint: "Présente ou non." },
  },
};

const CHOICE_FR = {
  yes: "Oui", no: "Non", male: "Homme", female: "Femme", m: "Homme", f: "Femme",
  normal: "Normal", abnormal: "Anormal",
  present: "Présent", notpresent: "Absent", "not present": "Absent",
  good: "Bon", poor: "Mauvais",
  positive: "Positif", negative: "Négatif",
};

const normalizeName = (name) => String(name).toLowerCase().replace(/[^a-z0-9]/g, "");
const glossaryFor = (category, name) => (GLOSSARY[category] || {})[normalizeName(name)] || null;

function choiceText(category, name, value) {
  const entry = glossaryFor(category, name);
  if (entry?.codes && Object.prototype.hasOwnProperty.call(entry.codes, value)) {
    return `${entry.codes[value]} (${value})`;
  }
  return CHOICE_FR[String(value).trim().toLowerCase()] || String(value);
}

/* ---------- Utilitaires ---------- */
const nf = (digits) => new Intl.NumberFormat("fr-FR", { maximumFractionDigits: digits });
const fmt = (value, digits = 3) => (Number.isFinite(value) ? nf(digits).format(value) : "—");
const fmtFixed = (value, digits = 3) =>
  Number.isFinite(value)
    ? new Intl.NumberFormat("fr-FR", { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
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
    return detail.map((item) => item?.msg || "Valeur invalide.").join(" ");
  }
  if (status >= 500) return "Le serveur a rencontré une erreur. Réessayez dans un instant.";
  if (status === 403) return "Cette action n'est pas autorisée pour votre profil.";
  if (status === 404) return "La ressource demandée est introuvable.";
  return "La demande n'a pas abouti.";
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
    throw new Error("Connexion au serveur impossible. Vérifiez votre réseau, puis réessayez.");
  }
  if (response.status === 401 && path !== "/api/login") {
    const message = "Votre session a expiré. Veuillez vous reconnecter.";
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
        warning = "La déconnexion côté serveur n'a pas pu être confirmée.";
      }
    } catch {
      warning = "Déconnexion locale effectuée ; la session serveur expirera automatiquement.";
    }
  }
  sessionStorage.removeItem(tokenKey);
  state.loadToken += 1;           // invalide tout chargement en cours
  for (const key of Array.from(timers.keys())) stopTimer(key);
  Object.assign(state, {
    role: null, schema: null, leaderboard: [], recommended: null, fieldMeta: [], groups: [],
    step: 0, loading: false, submitting: false, ready: false, lastResult: null,
  });
  fieldsContainer.replaceChildren();
  hideResult();
  computingPanel.hidden = true;
  loginView.hidden = false;
  appView.hidden = true;
  $("#session-nav").hidden = true;
  $("#hero-cta").setAttribute("href", "#login-view");
  showError(loginError, warning);
  setLoginBusy(false);
  if (sendRequest) $("#username").focus();
}

function setLoginBusy(busy) {
  loginSubmit.disabled = busy;
  loginSubmit.classList.toggle("is-loading", busy);
  loginSubmit.setAttribute("aria-busy", String(busy));
  loginSubmitLabel.textContent = busy ? "Connexion en cours…" : "Se connecter";
  for (const input of $$("input", loginForm)) input.readOnly = busy;
}

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (loginSubmit.disabled) return;                       // pas de double envoi
  showError(loginError, "");
  const data = new FormData(loginForm);
  const username = String(data.get("username") || "").trim();
  const password = String(data.get("password") || "");
  if (!username) { showError(loginError, "Saisissez votre identifiant professionnel."); $("#username").focus(); return; }
  if (!password) { showError(loginError, "Saisissez votre mot de passe."); $("#password").focus(); return; }

  setLoginBusy(true);
  try {
    const result = await api("/api/login", {
      method: "POST",
      body: JSON.stringify({ username: data.get("username"), password }),
    });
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
  event.currentTarget.setAttribute("aria-label", visible ? "Masquer le mot de passe" : "Afficher le mot de passe");
  event.currentTarget.firstElementChild.className = `fa ${visible ? "fa-eye-slash" : "fa-eye"}`;
});

$("#logout-button").addEventListener("click", () => signOut());

/* ==========================================================================
   Application
   ========================================================================== */
async function showApplication(userRole) {
  state.role = userRole;
  const text = ROLE_TEXT[userRole] || ROLE_TEXT.clinician;
  loginView.hidden = true;
  appView.hidden = false;
  $("#session-nav").hidden = false;
  $("#hero-cta").setAttribute("href", "#assessment");
  setText("#role-label", text.label);
  setText("#nav-role", text.label);
  setText("#page-title", text.title);
  setText("#page-description", text.description);
  $("#assessment-subtitle").firstChild.textContent = userRole === "clinician"
    ? "Répondez aux questions, étape par étape. Les champs marqués "
    : "Les champs sont générés d'après les variables du jeu de données choisi. Les champs marqués ";
  $("#step-badge").textContent = userRole === "clinician" ? "PARCOURS GUIDÉ" : "ÉVALUATION";
  $("#expert-model-container").hidden = userRole !== "ml_expert";
  $("#doctor-recommendation").hidden = userRole !== "doctor";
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
    showLoadError(failure.message || "Impossible de préparer l'application.");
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

/* ---------- Préparation d'une catégorie (schéma + benchmark) ---------- */
async function prepareCategory(category) {
  const token = ++state.loadToken;
  const isExpert = state.role === "ml_expert";
  const isDoctor = state.role === "doctor";

  Object.assign(state, { loading: true, ready: false, schema: null, leaderboard: [], recommended: null, step: 0 });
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
  setText("#category-description", state.role === "clinician" ? "" : (meta?.description || ""));
  setText("#selection-status", "Chargement des champs du formulaire…");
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

    /* 2) Benchmark : seulement pour docteur et expert */
    if (isExpert) {
      setText("#selection-status", "Comparaison des 15 modèles sur cinq plis en cours. Vous pouvez déjà remplir le formulaire.");
      $("#benchmark-loading").hidden = false;
      startTimer("benchmark", $("#benchmark-timer"));
      announce("Comparaison des 15 modèles en cours. Le premier calcul peut durer plusieurs minutes.");
    } else if (isDoctor) {
      setText("#selection-status", "Chargement de la recommandation fixe issue du notebook…");
      setText("#recommendation-text", "Chargement de la recommandation fixe…");
      $("#recommendation-metrics").replaceChildren();
    } else {
      setText("#selection-status", "");
    }

    if (isExpert || isDoctor) {
      const benchmark = await api(`/api/categories/${encodeURIComponent(category)}/benchmark`);
      if (token !== state.loadToken) return;
      state.recommended = benchmark.recommended_model;
      state.leaderboard = isExpert ? benchmark.models : [benchmark.recommended_model];
      if (isExpert) renderBenchmark();
      if (isDoctor) renderRecommendation(benchmark.recommended_model);
    }

    setText(
      "#selection-status",
      isExpert ? "Classement prêt. Choisissez un modèle dans le tableau, ou gardez celui en tête de liste."
        : isDoctor ? "Modèle fixe issu de l'évaluation notebook ; aucun benchmark n'est relancé."
          : "Le modèle adapté est sélectionné automatiquement.",
    );
    state.ready = true;
    announce("Formulaire prêt.");
  } catch (failure) {
    if (token !== state.loadToken || failure.sessionExpired) return;
    $("#fields-skeleton").hidden = true;
    const message = failure.message || "Impossible de préparer cette catégorie.";
    setText("#selection-status", "");
    setText("#benchmark-status", isExpert ? message : "");
    if (isDoctor) setText("#recommendation-text", "Recommandation indisponible.");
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

/* ---------- Recommandation fixe (docteur) ---------- */
function levelFor(value) {
  if (value >= 0.9) return { text: "Très bon", caution: false };
  if (value >= 0.8) return { text: "Bon", caution: false };
  if (value >= 0.7) return { text: "Moyen", caution: false };
  return { text: "Limité : prudence", caution: true };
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
    h("span", { class: `hc-tag${level.caution ? " is-caution" : ""}`, text: `Lecture indicative : ${level.text}` }));
  afterPaint(() => { bar.style.width = `${Math.max(0, Math.min(1, value)) * 100}%`; });
  return card;
}

function performanceCards(model) {
  return [
    metricCard("F1 moyen (validation à 5 plis)", model.f1, model.f1_std,
      "Équilibre entre les cas positifs retrouvés et les fausses alertes. 1 = résultat parfait. Le « ± » indique la variation d'un pli à l'autre."),
    metricCard("AUC-ROC moyen", model.roc_auc, model.roc_auc_std,
      "Capacité du modèle à distinguer les deux classes. 0,5 = équivalent au hasard, 1 = séparation parfaite."),
  ];
}

function renderRecommendation(model) {
  setText(
    "#recommendation-text",
    `Pour cette catégorie, le modèle « ${model.model_label} » a obtenu les meilleurs résultats lors de l'évaluation du notebook. Il est utilisé automatiquement ; vous n'avez rien à choisir.`,
  );
  $("#recommendation-metrics").replaceChildren(...performanceCards(model));
}

/* ---------- Classement (expert ML) ---------- */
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
      "aria-label": `Tester le modèle ${model.model_label}, rang ${index + 1}`,
      on: { click: () => selectModel(model.model, true) },
      text: "Choisir",
    });
    return h("tr", { "data-model": model.model, class: index === 0 ? "is-recommended" : "", style: `animation-delay:${Math.min(index, 14) * 35}ms` },
      h("td", {}, h("span", { class: "hc-rank", text: index + 1 })),
      h("td", {}, model.model_label, index === 0 ? h("span", { class: "hc-tag hc-top-tag", text: "Meilleur F1" }) : null),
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
  setText("#benchmark-status", "Classement prêt. Les scores sont des moyennes de validation croisée, pas des probabilités médicales.");
}

function selectModel(modelId, userInitiated) {
  modelSelect.value = modelId;
  for (const row of $$("#benchmark-rows tr")) {
    const selected = row.dataset.model === modelId;
    row.classList.toggle("is-selected", selected);
    const button = $(".hc-pick", row);
    button.setAttribute("aria-pressed", String(selected));
    button.textContent = selected ? "Sélectionné ✓" : "Choisir";
  }
  if (userInitiated) {
    const label = state.leaderboard.find((m) => m.model === modelId)?.model_label || modelId;
    announce(`Modèle sélectionné : ${label}.`);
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
  const isClinician = state.role === "clinician";
  const id = `f${index}`;
  const labelText = info?.label || field.label;
  const unit = info?.unit || "";
  const meta = {
    field, id, kind: field.type === "choice" ? "choice" : "number",
    label: labelText, unit, edited: false, touched: false,
    min: field.minimum ?? null, max: field.maximum ?? null,
  };

  /* Liste fermée de codes (ex. type de douleur) : uniquement si elle correspond à la plage du jeu */
  let codeKeys = null;
  if (field.type === "number" && info?.codes) {
    const keys = Object.keys(info.codes).map(Number).filter((k) => k >= field.minimum && k <= field.maximum);
    if (keys.length >= 2 && keys.includes(field.minimum) && keys.includes(field.maximum)) codeKeys = keys;
  }

  let input;
  if (field.type === "choice" || codeKeys) {
    input = h("select", { class: "form-control", id: `${id}-input`, name: field.name });
    input.append(h("option", { value: "", text: "— Sélectionner —" }));
    if (codeKeys) {
      meta.kind = "codes";
      for (const key of codeKeys) input.append(h("option", { value: String(key), text: `${info.codes[key]} (${key})` }));
      const fallback = Number.isFinite(field.default) ? nearestKey(codeKeys, field.default) : null;
      input.value = fallback === null ? "" : String(fallback);
    } else {
      for (const choice of field.choices) input.append(h("option", { value: choice, text: choiceText(category, field.name, choice) }));
      input.value = field.default ?? "";
    }
  } else {
    input = h("input", { class: "form-control", id: `${id}-input`, name: field.name, type: "number", step: "any", inputmode: "decimal" });
    input.value = field.default ?? "";
    if (field.minimum !== null) input.dataset.referenceMinimum = field.minimum;
    if (field.maximum !== null) input.dataset.referenceMaximum = field.maximum;
  }
  input.required = true;
  input.setAttribute("aria-required", "true");
  meta.defaultValue = input.value;
  meta.input = input;

  const hintText = info?.hint
    || (field.type === "choice" ? "Sélectionnez la valeur correspondante." : "Saisissez la valeur telle que définie dans le jeu de données.");
  const hintEl = h("p", { class: "hc-hint", id: `${id}-hint`, text: hintText });
  const rangeEl = !isClinician && meta.kind === "number" && meta.min !== null && meta.max !== null
    ? h("p", { class: "hc-range", id: `${id}-range`, text: `Plage observée dans le jeu de données : ${fmt(meta.min, 2)} – ${fmt(meta.max, 2)}${unit ? ` ${unit}` : ""}` })
    : null;
  const prefill = input.value !== ""
    ? h("span", { class: "hc-prefill-tag", text: "Valeur typique pré-remplie — à vérifier" })
    : null;
  meta.errorEl = h("p", { class: "hc-field-error", id: `${id}-err` });
  meta.warnEl = h("p", { class: "hc-field-warning", id: `${id}-warn` });
  input.setAttribute("aria-describedby", [`${id}-hint`, rangeEl ? `${id}-range` : null, `${id}-err`, `${id}-warn`].filter(Boolean).join(" "));

  const label = h("label", { for: input.id },
    labelText, " ", h("span", { class: "hc-required", "aria-hidden": "true", text: "*" }),
    isClinician ? null : h("span", { class: "hc-var", "aria-hidden": "true", text: field.name }));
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
    const title = parts.length === 1 ? "Données du patient" : `Partie ${index + 1} sur ${parts.length}`;
    const legend = h("legend", { tabindex: "-1" }, title,
      h("small", { text: `${metas.length} champ${metas.length > 1 ? "s" : ""}` }));
    const element = h("fieldset", { class: "hc-group" }, legend,
      h("div", { class: "fields-grid" }, metas.map((m) => m.wrapper)));
    metas.forEach((m) => { m.group = index; });
    return { title, metas, element, legend, kind: "fields" };
  });
  if (isClinician) {
    const reviewList = h("dl", { class: "hc-recap", id: "review-list" });
    const legend = h("legend", { tabindex: "-1" }, "Vérification", h("small", { text: "avant le calcul" }));
    const element = h("fieldset", { class: "hc-group" }, legend,
      h("p", { class: "field-help", text: "Relisez les valeurs saisies. Utilisez « Retour » pour corriger une réponse." }),
      reviewList);
    state.groups.push({ title: "Vérification", metas: [], element, legend, kind: "review", reviewList });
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
        h("span", { text: group.kind === "review" ? "Vérification" : `Étape ${index + 1}` })))));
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
      announce(`${group.title}. Étape ${state.step + 1} sur ${state.groups.length}.`);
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
    const text = displayValue(meta) + (untouched ? " (pré-rempli)" : "");
    return h("div", { class: untouched ? "is-flag" : "" }, h("dt", { text: meta.label }), h("dd", { text }));
  }));
}

/* ---------- Validation ---------- */
function checkRange(meta) {
  meta.warnEl.textContent = "";
  if (meta.kind !== "number" || meta.input.value === "") return false;
  const value = Number(meta.input.value);
  if (!Number.isFinite(value) || meta.min === null || meta.max === null) return false;
  if (value < meta.min || value > meta.max) {
    meta.warnEl.textContent = `Valeur en dehors de la plage observée dans le jeu de données (${fmt(meta.min, 2)} – ${fmt(meta.max, 2)}). Vérifiez la saisie : le modèle est moins fiable hors de cette plage.`;
    return true;
  }
  return false;
}

function validateField(meta) {
  const { input } = meta;
  let error = "";
  if (meta.kind === "number") {
    if (input.validity.badInput) error = "Saisissez un nombre valide (ex. 12,5).";
    else if (input.value.trim() === "") error = "Ce champ est obligatoire.";
    else if (!Number.isFinite(Number(input.value))) error = "Saisissez un nombre valide (ex. 12,5).";
  } else if (input.value === "") {
    error = "Veuillez sélectionner une valeur.";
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
    h("strong", { text: `${problems.length} champ${problems.length > 1 ? "s" : ""} à corriger avant de continuer :` }), list);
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
    `${edited} champ${edited > 1 ? "s" : ""} saisi${edited > 1 ? "s" : ""} ou modifié${edited > 1 ? "s" : ""} sur ${total}. Les autres gardent la valeur typique pré-remplie : vérifiez-les.`,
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
    ? "Calcul en cours…"
    : state.loading
      ? (state.role === "ml_expert" ? "Comparaison des modèles…" : "Préparation des modèles…")
      : "Calculer le résultat expérimental";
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
  announce("Tous les champs ont été vidés. Renseignez-les avant de lancer le calcul.");
});

/* ==========================================================================
   Soumission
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
  computingPanel.hidden = false;
  setText("#computing-text", state.role === "ml_expert"
    ? "Vérification des données et exécution du modèle choisi. Le premier calcul d'une catégorie peut durer plus longtemps."
    : "Vérification des données et exécution du modèle. Le premier calcul d'une catégorie peut prendre un peu plus de temps.");
  startTimer("compute", $("#computing-timer"));
  updateControls();
  announce("Calcul en cours.");
  scrollToElement(computingPanel, "center");

  try {
    const result = await api("/api/predict", { method: "POST", body: JSON.stringify(request) });
    state.lastResult = { result, request, snapshot };
    renderResult(result, snapshot);
  } catch (failure) {
    if (!failure.sessionExpired) {
      showError(formError, failure.message);
      announce(`Erreur : ${failure.message}`);
      scrollToElement(formError, "center");
    }
  } finally {
    state.submitting = false;
    stopTimer("compute");
    computingPanel.hidden = true;
    updateControls();
  }
});

/* ==========================================================================
   Résultat
   ========================================================================== */
function hideResult() {
  resultPanel.hidden = true;
  resultPanel.classList.remove("tone-positive", "tone-negative");
  resultContent.replaceChildren();
}

function renderResult(result, snapshot) {
  const role = state.role;
  const detailed = role !== "clinician";
  const positive = result.prediction === 1;
  const categoryLabel = result.category_label || "cette catégorie";
  const performance = result.model_performance;
  const flaggedRange = snapshot.filter((s) => s.outOfRange);
  const flaggedPrefill = snapshot.filter((s) => s.prefilled);

  resultPanel.classList.toggle("tone-positive", positive);
  resultPanel.classList.toggle("tone-negative", !positive);

  const headline = positive
    ? "Le profil saisi ressemble aux cas positifs du jeu de données"
    : "Le profil saisi ressemble aux cas négatifs du jeu de données";

  /* --- En-tête --- */
  const chips = [
    h("span", { class: "hc-chip is-exp" }, icon("fa-flask"), " Résultat expérimental"),
    h("span", { class: "hc-chip" }, icon("fa-ban"), " Non diagnostique"),
    h("span", { class: "hc-chip" }, icon("fa-folder-open"), ` ${categoryLabel}`),
  ];
  if (detailed && result.technical?.model_label) chips.push(h("span", { class: "hc-chip" }, icon("fa-cogs"), ` ${result.technical.model_label}`));

  const head = h("div", { class: "hc-result-head" },
    h("div", { class: "hc-result-icon" }, icon("fa-stethoscope")),
    h("div", {},
      h("p", { class: "eyebrow", text: "RÉSULTAT DU MODÈLE" }),
      h("h3", { id: "result-title", tabindex: "-1", text: headline }),
      h("p", { class: "hc-result-sub", text: result.prediction_label }),
      h("div", { class: "hc-chip-row" }, chips)));

  /* --- Explication --- */
  const explain = h("div", { class: "hc-card" },
    h("h4", {}, icon("fa-lightbulb-o"), "Comment lire ce résultat"),
    h("p", {}, positive
      ? `Les valeurs saisies ressemblent davantage à celles des patients de la classe positive du jeu « ${categoryLabel} » qu'à celles de la classe négative. `
      : `Les valeurs saisies ressemblent davantage à celles des patients de la classe négative du jeu « ${categoryLabel} » qu'à celles de la classe positive. `,
      h("strong", { text: positive
        ? "Cela ne signifie pas que la personne est malade."
        : "Cela ne signifie pas que la personne est en bonne santé, ni qu'aucune maladie n'est présente." })),
    h("p", { text: "Le modèle compare un profil à des exemples passés. Il ne connaît ni les symptômes, ni les antécédents, ni les examens absents du formulaire." }),
    detailed && Number.isFinite(result.positive_score)
      ? h("p", { text: "Le score ci-contre indique de quel côté penche le modèle. Il n'est pas calibré : ce n'est pas une probabilité de maladie." })
      : null);

  /* --- Score (docteur / expert) ou points d'attention (clinicien) --- */
  let side;
  if (detailed && Number.isFinite(result.positive_score)) {
    const score = result.positive_score * 100;
    const number = h("b", { text: "0,0" });
    const fill = h("span", { class: "hc-gauge-fill" });
    side = h("div", { class: "hc-card" },
      h("h4", {}, icon("fa-tachometer"), "Score du modèle"),
      h("div", { class: "hc-gauge" },
        h("div", { class: "hc-gauge-value" }, number, h("span", { text: "% — score positif (non calibré)" })),
        h("div", { class: "hc-gauge-track", role: "img", "aria-label": `Score positif non calibré : ${fmtFixed(score, 1)} pour cent` },
          fill, h("span", { class: "hc-gauge-mid" })),
        h("div", { class: "hc-gauge-scale", "aria-hidden": "true" }, h("span", { text: "0 % · classe négative" }), h("span", { text: "100 % · classe positive" }))),
      h("p", { text: `Le seuil de décision se situe vers 50 % ; ici le score est de ${fmtFixed(score, 1)} %.` }));
    animateNumber(number, score, 1);
    afterPaint(() => { fill.style.width = `${Math.max(2, Math.min(100, score))}%`; });
  } else {
    side = h("div", { class: `hc-card${flaggedRange.length || flaggedPrefill.length ? " is-caution" : ""}` },
      h("h4", {}, icon("fa-search"), "Points d'attention sur la saisie"),
      attentionContent(flaggedRange, flaggedPrefill));
  }

  /* --- Recommandations --- */
  const recoItems = [];
  recoItems.push(["fa-user-md", false, role === "clinician"
    ? "Partagez ce résultat avec le médecin ou le professionnel de santé responsable, qui l'interprétera avec le dossier complet du patient."
    : "Faites interpréter ce résultat par un professionnel de santé qualifié, dans le contexte clinique complet."]);
  recoItems.push(["fa-pencil-square-o", false, "Vérifiez l'exactitude des valeurs saisies avant toute interprétation : une valeur erronée ou non modifiée fausse le résultat."]);
  recoItems.push(["fa-hand-paper-o", false, "Ne modifiez pas une prise en charge sur la seule base de ce résultat : l'outil est expérimental et n'a pas été validé cliniquement."]);
  recoItems.push(["fa-info-circle", false, positive
    ? "Un résultat « positif » du modèle ne confirme pas une maladie."
    : "Un résultat « négatif » du modèle n'exclut pas une maladie. En cas de symptômes ou de doute, l'avis d'un professionnel de santé reste nécessaire."]);
  if (flaggedPrefill.length) {
    recoItems.push(["fa-exclamation-triangle", true, `${flaggedPrefill.length} champ${flaggedPrefill.length > 1 ? "s" : ""} gardent la valeur typique pré-remplie. Confirmez qu'elles correspondent bien au cas étudié.`]);
  }
  if (flaggedRange.length) {
    recoItems.push(["fa-exclamation-triangle", true, `${flaggedRange.length} valeur${flaggedRange.length > 1 ? "s" : ""} dépasse${flaggedRange.length > 1 ? "nt" : ""} la plage observée dans le jeu de données : le modèle y est moins fiable.`]);
  }
  if (detailed && performance && levelFor(performance.roc_auc).caution) {
    recoItems.push(["fa-exclamation-triangle", true, "Pour cette catégorie, la capacité du modèle à séparer les deux classes est limitée lors de l'évaluation (AUC-ROC). Accordez une prudence supplémentaire à ce résultat."]);
  }
  if (role === "ml_expert" && state.leaderboard.length) {
    const rank = state.leaderboard.findIndex((m) => m.model === result.technical?.model) + 1;
    if (rank > 1) recoItems.push(["fa-sort-amount-desc", false, `Vous avez testé le modèle classé n° ${rank} sur ${state.leaderboard.length}. Comparez avec le modèle en tête pour vérifier la stabilité de la réponse.`]);
    else if (rank === 1) recoItems.push(["fa-balance-scale", false, "Vous avez testé le modèle en tête du classement. Comparez avec un autre modèle pour vérifier la stabilité de la réponse."]);
  }
  const reco = h("div", { class: "hc-card is-reco hc-card-wide" },
    h("h4", {}, icon("fa-list-ul"), "Recommandations pour la suite"),
    h("ul", { class: "hc-reco-list" }, recoItems.map(([ico, warn, text], i) =>
      h("li", { class: warn ? "is-warn" : "", style: `animation-delay:${120 + i * 70}ms` }, icon(ico), h("span", { text })))));

  const grid = h("div", { class: "hc-result-grid" }, explain, side);

  /* --- Fiabilité du modèle (docteur / expert) --- */
  const blocks = [grid];
  if (detailed && performance) {
    blocks.push(h("div", { class: "hc-card hc-card-wide", style: "margin-top:18px" },
      h("h4", {}, icon("fa-bar-chart"), "Fiabilité du modèle utilisé"),
      h("p", { text: `Indicateurs mesurés sur ${performance.cv_folds || 5} validations croisées pour « ${performance.model_label} ». Ils décrivent la performance globale du modèle sur le jeu de données, pas la certitude de ce résultat individuel.` }),
      h("div", { class: "hc-metrics" }, performanceCards(performance))));
  }
  const recoWrap = h("div", { style: "margin-top:18px" }, reco);
  blocks.push(recoWrap);

  /* --- Détails dépliables --- */
  blocks.push(h("details", { class: "hc-details" },
    h("summary", {}, icon("fa-list-alt"), "Voir les valeurs saisies"),
    h("div", {}, h("dl", { class: "hc-recap" }, snapshot.map((s) =>
      h("div", { class: s.outOfRange ? "is-flag" : "" },
        h("dt", { text: s.label }),
        h("dd", { text: s.value + (s.prefilled ? " (pré-rempli)" : "") })))))));

  if (detailed && result.technical) {
    const details = [
      ["Jeu de données", result.technical.dataset],
      ["Observations d'entraînement", fmt(result.technical.training_rows, 0)],
      ["Variables", fmt(result.technical.feature_count, 0)],
      ["Modèle", result.technical.model_label],
    ];
    if (performance) {
      details.push(
        ["F1 moyen (validation 5 plis)", fmtFixed(performance.f1, 4)],
        ["AUC-ROC moyen", fmtFixed(performance.roc_auc, 4)],
        ["Mode de sélection", result.selection_method === "expert" ? "Choix de l'expert ML" : "Meilleur F1 en validation croisée"],
      );
    }
    blocks.push(h("details", { class: "hc-details" },
      h("summary", {}, icon("fa-cogs"), "Détails techniques"),
      h("div", {}, h("dl", { class: "technical-grid", id: "technical-details" }, details.map(([term, value]) =>
        h("div", {}, h("dt", { text: term }), h("dd", { text: String(value) })))))));
  }

  /* --- Avertissement & actions --- */
  blocks.push(h("div", { class: "hc-disclaimer", role: "note" },
    icon("fa-exclamation-triangle"),
    h("div", {},
      h("strong", { text: "Résultat expérimental — pas un diagnostic." }),
      h("p", { id: "result-disclaimer", text: result.disclaimer || "Résultat expérimental non diagnostique. Il ne remplace pas l'évaluation d'un professionnel de santé." }))));

  const copyButton = h("button", { class: "quiet-button", type: "button", on: { click: () => copySummary(copyButton) } }, icon("fa-clipboard"), " Copier le résumé");
  blocks.push(h("div", { class: "hc-result-actions" },
    h("button", { class: "section-btn btn btn-default primary-button", type: "button", on: { click: newEvaluation } },
      icon("fa-plus"), " Nouvelle évaluation"),
    h("button", { class: "quiet-button", type: "button", on: { click: editValues } }, icon("fa-pencil"), " Modifier les valeurs"),
    copyButton,
    h("button", { class: "quiet-button", type: "button", on: { click: () => window.print() } }, icon("fa-print"), " Imprimer")));

  resultContent.replaceChildren(...blocks);
  resultPanel.hidden = false;
  $("#result-title").focus({ preventScroll: true });
  scrollToElement(resultPanel, "start");
  announce(`Résultat disponible : ${headline}. Résultat expérimental, non diagnostique.`);
}

function attentionContent(flaggedRange, flaggedPrefill) {
  if (!flaggedRange.length && !flaggedPrefill.length) {
    return h("p", { text: "Toutes les valeurs ont été saisies ou confirmées et se situent dans la plage observée dans le jeu de données." });
  }
  const items = [];
  if (flaggedPrefill.length) {
    items.push(h("p", { text: `${flaggedPrefill.length} champ${flaggedPrefill.length > 1 ? "s" : ""} n'${flaggedPrefill.length > 1 ? "ont" : "a"} pas été modifié${flaggedPrefill.length > 1 ? "s" : ""} (valeur typique pré-remplie) : ${flaggedPrefill.slice(0, 5).map((f) => f.label).join(", ")}${flaggedPrefill.length > 5 ? "…" : ""}.` }));
  }
  if (flaggedRange.length) {
    items.push(h("p", { text: `Hors de la plage du jeu de données : ${flaggedRange.map((f) => f.label).join(", ")}.` }));
  }
  return h("div", {}, items);
}

function summaryText() {
  const { result, snapshot } = state.lastResult;
  const positive = result.prediction === 1;
  const lines = [
    `Résultat expérimental — ${result.category_label}`,
    positive ? "Le profil saisi ressemble aux cas positifs du jeu de données." : "Le profil saisi ressemble aux cas négatifs du jeu de données.",
    result.prediction_label,
  ];
  if (state.role !== "clinician") {
    if (Number.isFinite(result.positive_score)) lines.push(`Score positif (non calibré) : ${fmtFixed(result.positive_score * 100, 1)} %`);
    if (result.technical?.model_label) lines.push(`Modèle : ${result.technical.model_label}`);
    if (result.model_performance) lines.push(`F1 moyen : ${fmtFixed(result.model_performance.f1, 3)} · AUC-ROC : ${fmtFixed(result.model_performance.roc_auc, 3)}`);
  }
  lines.push("", "Valeurs saisies :", ...snapshot.map((s) => `- ${s.label} : ${s.value}${s.prefilled ? " (pré-rempli)" : ""}`));
  lines.push("", result.disclaimer || "Résultat expérimental non diagnostique ; ne remplace pas un professionnel de santé.");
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
  button.textContent = copied ? "Résumé copié ✓" : "Copie impossible";
  announce(copied ? "Résumé copié dans le presse-papiers." : "La copie n'a pas pu être effectuée.");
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
  announce("Nouvelle évaluation prête.");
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
const $ = (id) => document.getElementById(id);
const state = {
  file: null,
  config: null,
  timer: null,
  started: 0,
  busy: false,
};

const el = {
  version: $("version"),
  file: $("file"),
  drop: $("drop"),
  dropTitle: $("drop-title"),
  dropMeta: $("drop-meta"),
  limitHint: $("limit-hint"),
  stock: $("stock"),
  stockNote: $("stock-note"),
  look: $("look"),
  blueLonger: $("blue-longer"),
  exposure: $("exposure"),
  exposureValue: $("exposure-value"),
  seed: $("seed"),
  newSeed: $("new-seed"),
  oversample: $("oversample"),
  negative: $("negative"),
  crop: $("crop"),
  render: $("render"),
  renderLabel: document.querySelector(".render-label"),
  renderTime: $("render-time"),
  status: $("status"),
  stageTitle: $("stage-title"),
  stageSub: $("stage-sub"),
  stageMeta: $("stage-meta"),
  placeholder: $("placeholder"),
  positive: $("positive"),
  caption: $("caption"),
  resultStrip: $("result-strip"),
  downloads: $("downloads"),
  negativeWrap: $("negative-wrap"),
  negativeView: $("negative-view"),
  facts: $("facts"),
};

function setStatus(text, isError = false) {
  el.status.textContent = text || "";
  el.status.classList.toggle("is-error", Boolean(isError));
}

function setBusy(busy) {
  state.busy = busy;
  el.render.disabled = busy || !state.file;
  el.renderLabel.textContent = busy ? "Developing…" : "Develop positive";
  if (!busy) {
    clearInterval(state.timer);
    state.timer = null;
  }
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024 * 1024) return (bytes / (1024 ** 3)).toFixed(1) + " GB";
  if (bytes >= 1024 * 1024) return (bytes / (1024 ** 2)).toFixed(1) + " MB";
  if (bytes >= 1024) return (bytes / 1024).toFixed(0) + " KB";
  return bytes + " B";
}

function tick() {
  if (!state.started) return;
  const seconds = (performance.now() - state.started) / 1000;
  el.renderTime.textContent = seconds.toFixed(1) + "s";
}

function selectFile(file) {
  if (!file) return;
  state.file = file;
  el.dropTitle.textContent = file.name;
  el.dropMeta.textContent = `${formatBytes(file.size)} · ready`;
  el.stageTitle.textContent = file.name;
  el.stageSub.textContent = "Ready to expose through the film stack.";
  el.positive.hidden = true;
  el.caption.hidden = true;
  el.placeholder.hidden = false;
  el.placeholder.innerHTML = "";
  const title = document.createElement("p");
  title.textContent = "Frame loaded";
  const sub = document.createElement("span");
  sub.textContent = "Set the stock and develop the positive.";
  el.placeholder.append(title, sub);
  el.negativeWrap.hidden = true;
  el.resultStrip.hidden = true;
  el.facts.hidden = true;
  el.stageMeta.textContent = "";
  setStatus("Frame ready.");
  el.render.disabled = state.busy;
}

el.file.addEventListener("change", () => {
  selectFile(el.file.files[0] || null);
});

for (const eventName of ["dragenter", "dragover"]) {
  el.drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    el.drop.classList.add("is-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  el.drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    el.drop.classList.remove("is-over");
  });
}
el.drop.addEventListener("drop", (event) => {
  const file = event.dataTransfer.files[0];
  if (file) selectFile(file);
});

el.exposure.addEventListener("input", () => {
  const value = Number(el.exposure.value);
  el.exposureValue.textContent = `${value >= 0 ? "+" : ""}${value.toFixed(1)} EV`;
});

el.newSeed.addEventListener("click", () => {
  el.seed.value = String(Math.floor(Math.random() * 1_000_000));
});

function updateStockNote() {
  const stock = state.config?.stocks.find((s) => s.name === el.stock.value);
  if (!stock) {
    el.stockNote.textContent = "";
    return;
  }
  el.stockNote.textContent = `ISO ${stock.iso} · anti-halation OD ${stock.anti_halation_od} · ${stock.description}`;
}

async function loadConfig() {
  try {
    const response = await fetch("/api/config", { cache: "no-store" });
    const config = await response.json();
    if (!response.ok) throw new Error(config.error || "could not load server config");
    state.config = config;
    el.version.textContent = "v" + config.version;
    el.stock.innerHTML = "";
    for (const stock of config.stocks) {
      const option = document.createElement("option");
      option.value = stock.name;
      option.textContent = stock.name;
      el.stock.append(option);
    }
    el.stock.value = "generic400";
    updateStockNote();
    el.limitHint.textContent = `Local processing · ${config.max_upload_mb} MB upload limit · ${(config.max_microcells / 1_000_000).toFixed(0)}M microcells per layer max.`;
  } catch (error) {
    setStatus(error.message, true);
  }
}

el.stock.addEventListener("change", updateStockNote);

function addDownload(label, href) {
  const link = document.createElement("a");
  link.href = href;
  link.textContent = label;
  link.download = "";
  el.downloads.append(link);
}

function fact(term, value) {
  const div = document.createElement("div");
  const dt = document.createElement("dt");
  dt.textContent = term;
  const dd = document.createElement("dd");
  dd.textContent = value;
  div.append(dt, dd);
  el.facts.append(div);
}

function validateCrop(text) {
  const value = text.trim();
  if (!value) return "";
  if (!/^\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*\d+$/.test(value)) {
    throw new Error("Crop must be X,Y,W,H with whole numbers.");
  }
  return value.replace(/\s+/g, "");
}

async function render() {
  if (!state.file || state.busy) return;
  let crop;
  try {
    crop = validateCrop(el.crop.value);
  } catch (error) {
    setStatus(error.message, true);
    el.crop.focus();
    return;
  }

  const params = new URLSearchParams({
    stock: el.stock.value,
    look: el.look.value,
    seed: el.seed.value || "0",
    oversample: el.oversample.value,
    exposure: el.exposure.value,
    blue_longer: el.blueLonger.checked ? "1" : "0",
    negative: el.negative.checked ? "1" : "0",
  });
  if (crop) params.set("crop", crop);

  setBusy(true);
  setStatus("Exposing crystals and developing dye clouds…");
  state.started = performance.now();
  el.renderTime.textContent = "0.0s";
  state.timer = setInterval(tick, 100);

  try {
    const response = await fetch(`/api/render?${params.toString()}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/octet-stream",
        "X-Filename": encodeURIComponent(state.file.name),
      },
      body: state.file,
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.ok) {
      throw new Error(result.error || `render failed (${response.status})`);
    }
    showResult(result);
    setStatus("Positive developed.");
  } catch (error) {
    setStatus(error.message || "render failed", true);
  } finally {
    setBusy(false);
    state.started = 0;
  }
}

function showResult(result) {
  el.stageTitle.textContent = result.filename;
  el.stageSub.textContent = `${result.stock} · ${result.look}${result.blue_longer ? " · blue 700 nm" : ""} · developed in ${result.elapsed_seconds}s`;
  el.stageMeta.textContent = `${result.geometry.width_px}×${result.geometry.height_px} px · ${result.geometry.pixel_pitch_um.toFixed(1)} µm`;
  el.placeholder.hidden = true;

  el.positive.hidden = false;
  el.positive.src = result.files.positive;
  el.positive.alt = `Positive developed from ${result.filename} with ${result.stock}`;
  el.caption.hidden = false;
  el.caption.textContent = `${result.stock} · ${result.look} · ${result.negative_preview ? "positive + negative" : "positive"} · seed ${result.seed}`;

  el.downloads.innerHTML = "";
  addDownload("positive.png · 16-bit", result.files.positive + "?download=1");
  addDownload("film_data.npz", result.files.film_data + "?download=1");
  addDownload("manifest.json", result.files.manifest + "?download=1");
  if (result.files.negative_raw) {
    addDownload("negative_raw_16bit.png", result.files.negative_raw + "?download=1");
  }
  if (result.files.negative_view) {
    addDownload("negative_view.png", result.files.negative_view + "?download=1");
  }
  el.resultStrip.hidden = false;

  if (result.negative_preview && result.files.negative_view) {
    el.negativeView.src = result.files.negative_view;
    el.negativeWrap.hidden = false;
  } else {
    el.negativeWrap.hidden = true;
  }

  el.facts.innerHTML = "";
  const centers = result.record_centers_rgb_nm.map((v) => `${v.toFixed(0)}`).join(" / ");
  const halation = result.records.mean_halation_fraction_of_total
    .map((v) => `${(v * 100).toFixed(1)}%`)
    .join(" / ");
  const developed = ["yellow", "magenta", "cyan"]
    .map((dye) => (result.records.mean_developed_fraction[dye] * 100).toFixed(0) + "%")
    .join(" / ");
  fact("Stock", result.stock);
  fact("Look", result.look);
  fact("Record centres R/G/B", `${centers} nm`);
  fact("Seed", String(result.seed));
  fact("Micro-lattice", `${result.oversample}× · ${(result.geometry.microcell_pitch_um || 0).toFixed(2)} µm`);
  fact("Exposure", `${result.exposure_stops >= 0 ? "+" : ""}${result.exposure_stops.toFixed(1)} EV`);
  fact("Mean halation share", `${halation} (Y/M/C)`);
  fact("Developed crystals", `${developed} (Y/M/C)`);
  fact("Frame", `${result.source_shape_wh[0]}×${result.source_shape_wh[1]} source${result.crop_xywh ? " · cropped" : ""}`);
  el.facts.hidden = false;
}

el.render.addEventListener("click", render);
loadConfig();

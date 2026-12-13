const byId = (id) => document.getElementById(id);
const status = byId("status");
const preview = byId("preview");
const ranking = byId("ranking");
let activeRequest;
let previewUrl;

function setStatus(text, error = false) {
  status.textContent = text;
  status.classList.toggle("error", error);
}

function showResults(predictions) {
  const [first] = predictions;
  const percent = (score) => `${(100 * score).toFixed(1)}%`;
  byId("winner").textContent = first.label;
  byId("score").textContent = percent(first.score);
  ranking.replaceChildren(...predictions.map(({ label, score }) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = label;
    const track = document.createElement("div");
    track.className = "track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = percent(score);
    track.append(fill);
    const value = document.createElement("span");
    value.textContent = percent(score);
    row.append(name, track, value);
    return row;
  }));
  byId("empty").hidden = true;
  byId("details").hidden = false;
}

async function analyze(image) {
  if (image.size > 10 * 1024 * 1024) {
    setStatus("Choose an image that is 10 MB or smaller.", true);
    return;
  }
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(image);
  preview.src = previewUrl;
  preview.hidden = false;
  byId("placeholder").hidden = true;
  byId("details").hidden = true;
  byId("empty").hidden = true;
  setStatus("Analyzing photo…");

  try {
    const response = await fetch("/predict", { method: "POST", body: image, signal: request.signal });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    if (activeRequest !== request) return;
    showResults(result.predictions);
    setStatus("");
  } catch (error) {
    if (request.signal.aborted) return;
    setStatus(error.message || "Could not analyze the photo. Please try again.", true);
  }
}

const input = byId("file");
byId("choose").onclick = () => input.click();
input.onchange = () => {
  if (input.files[0]) analyze(input.files[0]);
  input.value = "";
};
byId("sample").onclick = async () => {
  try {
    const response = await fetch("/sample.jpg");
    if (!response.ok) throw new Error();
    await analyze(await response.blob());
  } catch {
    setStatus("Could not load the sample. Choose a photo from your device.", true);
  }
};
const drop = byId("drop");
drop.ondragover = (event) => {
  event.preventDefault();
  drop.classList.add("drag");
};
drop.ondragleave = () => drop.classList.remove("drag");
drop.ondrop = (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  if (event.dataTransfer.files[0]) analyze(event.dataTransfer.files[0]);
};

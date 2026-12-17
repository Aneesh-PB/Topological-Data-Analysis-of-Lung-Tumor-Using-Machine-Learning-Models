"use strict";

// The article and local experiment have separate rankings. Match local scores by
// method, point limit and classifier so every comparison is like for like.
const paperMethods = (() => {
  const local = new Map(study.holdout.results.map(row => [modelKey(row), row]));
  const percent = x => (100 * x).toFixed(2) + "%";
  let showCT = false, predictionTable = null, sampleLabel = null;

  function cell(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  function methodHeading(id) {
    const [method, classifier] = id.split("|");
    const layer = method.startsWith("layer_");
    const heading = cell("th", layer ? "Layer-wise point cloud entropy" : methodName(method));
    heading.scope = "row";
    const limit = layer ? " · " + Number(method.slice(6)).toLocaleString("en-US") + " points per layer" : "";
    heading.append(cell("small", classifier + limit));
    return heading;
  }

  const table = document.createElement("table");
  table.setAttribute("aria-label", "Best published accuracy in each family and matching local scores");
  const head = table.createTHead().insertRow();
  const columns = ["Method", "Paper accuracy", "Paper F1", "Local accuracy", "Local macro-F1"];
  for (const label of columns) {
    const th = cell("th", label);
    th.scope = "col";
    head.append(th);
  }
  const body = table.createTBody();
  for (const paper of paperLeaders) {
    const key = modelKey(paper);
    const match = local.get(key);
    const row = body.insertRow();
    row.dataset.model = key;
    row.append(methodHeading(key));
    for (const value of [paper.accuracy, paper.f1, match.accuracy, match.macro_f1]) {
      const td = cell("td", percent(value));
      td.dataset.label = columns[row.cells.length];
      row.append(td);
    }
  }
  $("paper-table").append(table);

  function render() {
    const context = $("paper-context"), note = $("paper-note"), predictions = $("paper-predictions");
    $("paper-scores").setAttribute("aria-pressed", String(!showCT));
    $("paper-ct").setAttribute("aria-pressed", String(showCT));
    $("paper-table").hidden = showCT;
    predictions.hidden = !showCT || !predictionTable;
    $("paper-try").hidden = !showCT;
    predictions.replaceChildren();
    if (showCT) {
      context.textContent = predictionTable ?
        (sampleLabel ? "Sample label · " + sampleLabel : "Uploaded CT") + " · Locally trained models" :
        "Select a CT above to compare the paper’s four leading methods.";
      $("paper-try").textContent = predictionTable ? "View or change CT ↑" : "Choose a sample or upload a CT ↑";
      if (predictionTable) predictions.append(predictionTable(modelGroups.paper, methodHeading).table);
      note.textContent = "These models adapt the paper’s methods. Probabilities are uncalibrated and for research only.";
    } else {
      context.textContent = "Highest published accuracy per family · Matching local models on " + study.held_out + " test images";
      note.textContent = "Tables 6–8, 12 and 13 report the paper’s scores. The authors used different preprocessing and splits. Local macro-F1 weights each class equally.";
    }
  }

  $("paper-scores").onclick = () => { showCT = false; render(); };
  $("paper-ct").onclick = () => { showCT = true; render(); };
  render();
  return {
    setScan(buildTable, label) {
      predictionTable = buildTable;
      sampleLabel = label;
      if (showCT) render();
    }
  };
})();

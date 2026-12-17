"use strict";

// Only pair scores for the same input representation, point limit and classifier.
// Use the published tables as the allowlist, not the broader local model grid.
const paperMethods = (() => {
  const study = window.CT_STUDY;
  const group = $("paper-group");
  const key = row => row.method + "|" + row.classifier;
  const index = rows => new Map(rows.map(row => [key(row), row]));
  const localTest = index(study.holdout.results);
  const published = index(study.published);
  const localCV = new Map(study.knn_cv.map(row => [row.points, row]));

  // Jose et al., doi:10.3390/appliedmath6060095, Table 9. Percentages, mean ± SD.
  // These are five-fold KNN scores, never test scores or inputs to inference.
  const sampling = [
    [500, 93.38, 1.01, 93.23, 0.94],
    [800, 93.57, 1.09, 93.41, 1.09],
    [1000, 93.94, 0.84, 93.77, 0.86],
    [2000, 94.31, 1.81, 94.17, 1.83],
    [3000, 94.69, 1.58, 94.56, 1.58]
  ].map(([points, accuracy, accuracy_sd, f1, f1_sd]) => ({
    method: "layer_" + points, classifier: "KNN", points,
    accuracy: accuracy / 100, accuracy_sd: accuracy_sd / 100,
    f1: f1 / 100, f1_sd: f1_sd / 100
  }));
  const groups = {
    paper: study.representatives.map(pair => published.get(pair.join("|"))),
    paperAll: study.published,
    paperKnn: sampling
  };
  const keys = scope => groups[scope]?.map(key);
  const percent = x => (100 * x).toFixed(2) + "%";
  const names = {direct: "Direct image entropy", hand: "Handcrafted image features", cnn: "Convolutional neural network"};
  let showCT = false, predictionTable = null, sampleLabel = null;

  function cell(tag, text) {
    const node = document.createElement(tag);
    node.textContent = text;
    return node;
  }

  function methodHeading(id) {
    const [method, classifier] = id.split("|");
    const layer = method.startsWith("layer_");
    const heading = cell("th", layer ? "Layer-wise point cloud entropy" : names[method]);
    heading.scope = "row";
    const limit = layer ? " · " + Number(method.slice(6)).toLocaleString("en-US") + " points per layer" : "";
    heading.append(cell("small", classifier + limit));
    return heading;
  }

  function scores(rows, cv) {
    const table = document.createElement("table");
    table.setAttribute("aria-label", cv ? "Five-fold KNN results" : "Published and local test results");
    const head = table.createTHead().insertRow();
    const columns = ["Method", "Paper accuracy", "Paper F1", "Local accuracy", "Local macro-F1"];
    for (const label of columns) {
      const th = cell("th", label);
      th.scope = "col";
      head.append(th);
    }
    const body = table.createTBody();
    for (const paper of rows) {
      const id = key(paper);
      const local = cv ? localCV.get(paper.points) : localTest.get(id);
      const row = body.insertRow();
      row.dataset.model = id;
      row.append(methodHeading(id));
      for (const [data, metric] of [[paper, "accuracy"], [paper, "f1"], [local, "accuracy"], [local, "macro_f1"]]) {
        const td = cell("td", percent(data[metric]));
        td.dataset.label = columns[row.cells.length];
        if (cv) td.append(cell("small", "± " + percent(data[metric + "_sd"])));
        row.append(td);
      }
    }
    return table;
  }

  function render() {
    const scope = group.value;
    const cv = scope === "paperKnn";
    const context = $("paper-context"), note = $("paper-note");
    const predictions = $("paper-predictions"), table = $("paper-table");
    $("paper-scores").setAttribute("aria-pressed", String(!showCT));
    $("paper-ct").setAttribute("aria-pressed", String(showCT));
    table.hidden = showCT;
    predictions.hidden = !showCT || !predictionTable;
    $("paper-try").hidden = !showCT;
    predictions.replaceChildren();
    if (showCT) {
      table.replaceChildren();
      context.textContent = predictionTable ?
        (sampleLabel ? "Sample label · " + sampleLabel : "Uploaded CT") + " · Locally trained models" :
        "Select a CT above to compare class probabilities for these methods.";
      $("paper-try").textContent = predictionTable ? "View or change CT ↑" : "Choose a sample or upload a CT ↑";
      if (predictionTable) predictions.append(predictionTable(keys(scope), methodHeading).table);
      note.textContent = "These models adapt the paper’s methods. Probabilities are uncalibrated and for research only.";
      return;
    }
    context.textContent = cv ?
      "Five-fold KNN · Mean ± standard deviation · " + study.development + " local development images" :
      (scope === "paper" ? "Four methods from Table 14" : "All 17 published test configurations") +
      " · " + study.holdout.n + " local test images";
    table.replaceChildren(scores(groups[scope], cv));
    note.textContent = (cv ? "The local folds group identical slices. " :
      "Published scores come from Tables 6–8, 12 and 13. ") +
      "The studies use different preprocessing and splits. Paper F1 follows the authors’ reporting. Local macro-F1 gives each class equal weight.";
  }

  $("paper-scores").onclick = () => { showCT = false; render(); };
  $("paper-ct").onclick = () => { showCT = true; render(); };
  group.onchange = render;
  render();
  return {
    keys,
    setScan(buildTable, label) {
      predictionTable = buildTable;
      sampleLabel = label;
      if (showCT) render();
    }
  };
})();

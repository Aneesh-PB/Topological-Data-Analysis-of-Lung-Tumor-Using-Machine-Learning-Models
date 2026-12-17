"use strict";

(() => {
  const tabs = [...document.querySelectorAll(".method-tabs button")];
  const area = $("method-table");
  const percent = x => (100 * x).toFixed(2) + "%";
  const {n, unique, settings, results} = study.holdout;

  function node(tag, text) {
    const el = document.createElement(tag);
    el.textContent = text;
    return el;
  }

  // Only show the exact classifier and the same three outer folds in every row.
  function cv(row, index = 0) {
    const key = modelKey(row);
    if (study.matched_cv?.[key]) return study.matched_cv[key][index];
    const source = row.classifier === "3-NN" ? study.hybrid_cv.tuning : study.entropy_cv;
    const split = index ? source.folds[index - 1] : source.pooled;
    if (row.classifier === "3-NN") return split.models[row.method];
    if (row.method === "direct" && row.classifier !== "KNN") return null;
    return split[row.method];
  }

  function score(x, strong) {
    const wrap = node("div", percent(x));
    wrap.className = strong ? "study-bar strong" : "study-bar";
    const track = document.createElement("span");
    const fill = document.createElement("i");
    fill.style.width = (x * 100) + "%";
    track.append(fill);
    wrap.append(track);
    return wrap;
  }

  const views = {
    local: {
      columns: ["Test accuracy", "Test macro-F1", "Correct", "CV accuracy", "CV macro-F1"],
      cells(r) {
        const pooled = cv(r);
        return [score(r.accuracy, false), score(r.macro_f1, true), r.correct + " / " + n,
          pooled ? percent(pooled.accuracy) : "—", pooled ? percent(pooled.macro_f1) : "—"];
      },
      note: "CV uses pooled predictions from three grouped development folds. The test set was used to rank models, so these scores are exploratory."
    },
    classes: {
      columns: study.classes.map(title),
      cells: r => r.matrix.map((counts,i) => {
        const total = counts.reduce((a,b) => a+b, 0);
        const box = node("div", counts[i] + " / " + total);
        box.append(node("small", percent(counts[i] / total) + " recall"));
        return box;
      }),
      note: "Each column shows how many test images of that class the model identified correctly. The percentage is recall."
    },
    folds: {
      columns: ["Fold 1", "Fold 2", "Fold 3", "Pooled"],
      cells: r => [1,2,3,0].map(i => {
        const metrics = cv(r, i);
        if (!metrics) return "—";
        const box = node("div", percent(metrics.macro_f1));
        box.append(node("small", percent(metrics.accuracy) + " accuracy"));
        return box;
      }),
      note: "Macro-F1 appears above accuracy. Each of the " + study.development +
        " development images was scored outside its training fold. Identical slices stay together. The folds also informed model design."
    }
  };

  function render(view) {
    const {columns,cells,note} = views[view];
    tabs.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.view === view)));
    const table = document.createElement("table");
    table.setAttribute("aria-label", "Family leaders · " + tabs.find(b => b.dataset.view === view).textContent);
    const labels = table.createTHead().insertRow();
    for (const label of ["Method", ...columns]) {
      const th = node("th", label);
      th.scope = "col";
      labels.append(th);
    }
    const body = table.createTBody();
    for (const r of leaders) {
      const row = body.insertRow();
      row.dataset.model = modelKey(r);
      const th = node("th", methodName(r.method));
      th.scope = "row";
      const config = settings[r.method];
      th.append(node("small", r.method === "cnn" ? "100 × 100 input" :
        r.classifier + (config ? " · " + config.columns.toLocaleString("en-US") + " features" : "")));
      row.append(th);
      cells(r).forEach((value,i) => {
        const td = row.insertCell();
        td.dataset.column = columns[i];
        td.append(value);
      });
    }
    area.replaceChildren(table);
    area.scrollLeft = 0;
    $("method-note").textContent = note;
  }

  $("method-summary").textContent = "Highest test macro-F1 per family · " + n + " images · " + unique + " distinct slices";
  $("download").title = "Download all " + results.length + " test configurations";
  tabs.forEach(button => button.onclick = () => render(button.dataset.view));
  function followLink(initial = false) {
    const legacy = ["#tuning", "#hybrid", "#entropy"].includes(location.hash);
    if (legacy) history.replaceState(null, "", "#methods");
    if (initial || location.hash === "#methods") render("local");
    if (legacy) $("methods").scrollIntoView();
  }
  followLink(true);
  window.addEventListener("hashchange", () => followLink());
  document.querySelector('nav a[href="#methods"]').onclick = () => render("local");
})();

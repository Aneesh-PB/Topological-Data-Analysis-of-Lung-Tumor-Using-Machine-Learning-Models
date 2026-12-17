"use strict";

(() => {
  const area = $("method-table");
  const select = $("method-choice");
  const buttons = [...document.querySelectorAll("[data-view]")];
  const choice = {local: "main", paper: "main", tuning: "pooled", entropy: "pooled"};
  const linkedView = () => ["#hybrid", "#tuning", "#entropy"].includes(location.hash) ? location.hash.slice(1) :
    location.hash === "#methods" ? "local" : null;
  let view = linkedView() || "local";
  const report = window.CT_STUDY;
  const percent = x => (100 * x).toFixed(2) + "%";
  const name = method => {
    if (method.startsWith("layer_")) return "Layer-wise entropy · " +
        Number(method.slice(6)).toLocaleString("en-US");
    return {direct: "Direct image entropy", hand: "Handcrafted features", cnn: "Convolutional network",
      texture: "Texture alone", hybrid: "Original hybrid", combined: "Optimized hybrid",
      entropy_profile: "Direct entropy profile", entropy_hybrid: "Entropy hybrid",
      selection: "Selection only", weighting: "Weighting only",
      whole_cubical: "Cubical + texture", whole_ripser: "Grid Ripser + texture"}[method];
  };

  function element(tag, text) {
    const el = document.createElement(tag);
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function heading(text, summary = "", note = "") {
    $("method-heading").textContent = text;
    $("method-summary").textContent = summary;
    $("method-note").textContent = note;
  }

  function table(columns, rows) {
    const t = element("table");
    t.dataset.view = view;
    t.setAttribute("aria-label", $("method-heading").textContent);
    const labels = t.createTHead().insertRow();
    columns.forEach(text => {
      const th = element("th", text);
      th.scope = "col";
      labels.append(th);
    });
    const body = t.createTBody();
    rows.forEach(values => {
      const row = body.insertRow();
      values.forEach((value, index) => {
        const cell = element(index ? "td" : "th");
        cell.dataset.column = columns[index];
        if (!index) cell.scope = "row";
        cell.append(value);
        row.append(cell);
      });
    });
    area.append(t);
    area.scrollLeft = 0;
  }

  function method(row) {
    const cell = element("div", name(row.method));
    const config = report.holdout?.settings[row.method];
    cell.append(element("small", row.classifier + (config ? " · " + config.columns + " features" : "")));
    return cell;
  }

  function bar(x, highlight = true, format = percent) {
    const wrap = element("div", format(x));
    wrap.className = "study-bar" + (highlight ? " strong" : "");
    const track = element("span");
    const fill = element("i");
    fill.style.width = (100 * x) + "%";
    track.append(fill);
    wrap.append(track);
    return wrap;
  }

  function showHoldout() {
    const {results, settings, n, unique} = report.holdout;
    const byName = method => results.find(r => r.method === method);
    const focus = ["texture", "hybrid", "combined", "entropy_hybrid"];
    const sorted = [...results].sort((a, b) => b.macro_f1 - a.macro_f1);
    const views = [
      ["main", "Hybrids vs texture"], ["all", "All " + results.length + " configurations"],
      ["project", "Nine project pipelines"], ["study", "29 paper-style models"],
      ["representatives", "Four paper representatives"], ["layers", "Layer-wise entropy"],
      ["direct", "Direct image entropy"], ["hand", "Handcrafted features"], ["changes", "Prediction changes"]
    ];
    select.replaceChildren(...views.map(([value, label]) => new Option(label, value)));
    select.value = choice.local;
    $("method-filter").hidden = false;
    const filters = {
      main: r => focus.includes(r.method),
      project: r => !!settings[r.method],
      study: r => !settings[r.method],
      representatives: r => report.representatives.some(([m,c]) => m === r.method && c === r.classifier),
      layers: r => r.method.startsWith("layer_"),
      direct: r => ["direct", "entropy_profile"].includes(r.method),
      hand: r => r.method === "hand",
      changes: r => r.method !== "combined",
      all: () => true
    };
    const visible = sorted.filter(filters[select.value]);
    const main = select.value === "main";
    const changes = select.value === "changes";
    const note = "Patient IDs were unavailable. This test set was used in earlier experiments. Results are exploratory and exact duplicates stay in one split.";
    heading(changes ? "Switching to the optimized hybrid" :
      main ? "Hybrid models and texture alone" : visible.length + " configurations ranked by macro-F1",
      n + " held-out images · " + unique + " distinct slices · " + report.development + " development images",
      (main ? "CV pools predictions from three grouped development folds. These folds also informed the entropy hybrid’s design. " :
        changes ? "Both wrong counts changes between two incorrect labels. " :
        "Precision, recall and F1 are support-weighted. AUCs are macro averages. ") + note);
    const optimized = byName("combined");
    const pp = x => (x > 0 ? "+" : "") + (x * 100).toFixed(2) + " pp";
    if (main) {
      const cv = {...report.hybrid_cv.tuning.pooled.models, entropy_hybrid: report.entropy_cv?.pooled.entropy_hybrid};
      table(["Method", "Test accuracy", "Test macro-F1", "Correct", "CV accuracy", "CV macro-F1"],
        visible.map(r => [method(r), bar(r.accuracy, false), bar(r.macro_f1), r.correct + " / " + n,
          percent(cv[r.method].accuracy), percent(cv[r.method].macro_f1)]));
    } else if (changes) {
      table(["Compared with", "Δ accuracy", "Δ macro-F1", "Corrected", "New errors", "Both wrong", "Net correct"],
        visible.map(r => [method(r), pp(optimized.accuracy-r.accuracy), pp(optimized.macro_f1-r.macro_f1),
          r.corrected, r.regressed, r.both_wrong, optimized.correct-r.correct]));
    } else {
      table(["Method", "Accuracy", "Macro-F1", "Correct", "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"],
        visible.map(r => [method(r), bar(r.accuracy, false), bar(r.macro_f1), r.correct + " / " + n,
          ...[r.precision, r.recall, r.f1, r.pr_auc, r.roc_auc].map(percent)]));
    }
    const detail = $("hybrid-detail");
    detail.hidden = false;
    const card = element("section");
    card.className = "hybrid-changes holdout";
    const label = element("label", "Compare the optimized hybrid with ");
    const compare = element("select");
    compare.id = "holdout-control";
    const controls = results.filter(r => r !== optimized);
    controls.forEach((r, i) => compare.add(new Option(name(r.method) + " · " + r.classifier, i)));
    compare.value = choice.control ?? "1";
    label.append(compare);
    const output = element("div");
    output.setAttribute("aria-live", "polite");
    const draw = () => {
      const r = controls[Number(compare.value)];
      choice.control = compare.value;
      const delta = optimized.correct - r.correct;
      const counts = element("div");
      counts.className = "hybrid-counts";
      report.classes.forEach((key, i) => {
        const cell = element("div");
        const total = r.matrix[i].reduce((a,b) => a+b, 0);
        cell.append(element("strong", title(key)), element("span",
          r.matrix[i][i] + " → " + optimized.matrix[i][i] + " of " + total));
        counts.append(cell);
      });
      const summary = element("p");
      summary.append(element("strong", (delta > 0 ? "+" : "") + delta + " correct overall"),
        " · " + pp(optimized.accuracy-r.accuracy) + " accuracy · " +
        pp(optimized.macro_f1-r.macro_f1) + " macro-F1");
      output.replaceChildren(summary, element("p", "Switching to the optimized hybrid corrected " + r.corrected +
        (r.corrected === 1 ? " error" : " errors") + " and introduced " + r.regressed +
        (r.regressed === 1 ? " new error." : " new errors.") +
        (r.both_wrong ? " Both were wrong on " + r.both_wrong + " other changed predictions." : "")),
        element("small", "Correct by class · " + name(r.method) + " → optimized hybrid"), counts);
    };
    compare.onchange = draw;
    draw();
    card.append(label, output);
    const c = settings.combined;
    const recipe = element("details");
    recipe.className = "tuning-settings";
    recipe.append(element("summary", "How the optimized hybrid uses " + c.columns + " features"),
      element("p", "The development folds selected " + c.cubical + " cubical and " + c.layer +
        " layer-wise Ripser features by ANOVA score. All 30 texture features were retained. " +
        "The mean squared distances for texture, cubical and Ripser get weights of 1, " +
        c.cubical_weight + " and " + c.layer_weight + ". Scaling and selection were refitted on all " +
        report.development + " development images before test prediction with distance-weighted 3-NN."));
    detail.append(card, recipe);
  }

  function showEntropy() {
    const {entropy_cv: cv, holdout} = report;
    if (!cv) return heading("Run the entropy comparison in the notebook to enable this view.");
    const choices = [["pooled", "All folds pooled"], ...cv.folds.map((_, i) => [String(i), "Fold " + (i+1)])];
    select.replaceChildren(...choices.map(([key,label]) => new Option(label, key)));
    select.value = choice.entropy;
    $("method-filter").hidden = false;
    select.setAttribute("aria-label", "Development fold");
    const dev = select.value === "pooled" ? cv.pooled : cv.folds[Number(select.value)];
    const test = key => holdout.results.find(r => r.method === key && (key !== "direct" || r.classifier === "KNN"));
    const rows = ["direct", "entropy_profile", "entropy_hybrid", "cnn"].map(test);
    const [base, profile, hybrid] = rows;
    const published = report.published.find(r => r.method === "direct" && r.classifier === "KNN");
    heading("Direct entropy, hybrid and CNN",
      report.development + " development images across three grouped folds · " + holdout.n +
      " test images. Changing the fold updates only the CV columns.",
      "The project used development scores to choose the extensions. The CNN used a separate validation split inside each fold. " +
      "These are exploratory image-level comparisons. The test set was used before and patient overlap is unknown.");
    table(["Method", "CV accuracy", "CV macro-F1", "Test accuracy", "Test macro-F1", "Test correct", "Benign correct"],
      rows.map(r => [method(r), percent(dev[r.method].accuracy), percent(dev[r.method].macro_f1),
        bar(r.accuracy, false), bar(r.macro_f1), r.correct + " / " + holdout.n,
        r.matrix[0][0] + " / " + r.matrix[0].reduce((a,b) => a+b)]));
    const detail = $("hybrid-detail");
    detail.hidden = false;
    const panel = element("div");
    panel.className = "hybrid-changes entropy-detail";
    panel.append(element("strong", "What changed in the direct model?"),
      element("p", "The original KNN uses just two entropy values. It called " + base.matrix[0][2] +
        " benign test slices normal. The profile keeps separate entropies by birth and death intensity at three scales. " +
        "It uses one nearest neighbor. The entropy hybrid adds layer-wise point clouds and texture to the finest scale. " +
        "Both are project extensions. The article reports " + percent(published.accuracy) + " accuracy for direct KNN on a different split."),
      element("p", "Compared with the CNN on the same " + holdout.n + " images, the direct profile corrected " +
        profile.vs_cnn.corrected + " errors and introduced " + profile.vs_cnn.regressed +
        ". The entropy hybrid corrected " + hybrid.vs_cnn.corrected + " and introduced " + hybrid.vs_cnn.regressed + "."));
    const link = element("a", "Compare these four on a CT ↑");
    link.href = "#scan";
    link.onclick = () => {
      $("scan-filter").value = "entropy";
      $("scan-filter").dispatchEvent(new Event("change"));
    };
    panel.append(link);
    detail.append(panel);
  }

  function showMetrics(published) {
    const rows = published ? report.published : report.results;
    const options = [["main", "Four representatives"], ["all", "All " + rows.length + " configurations"]];
    const inputs = [...new Set(rows.map(r => r.method))];
    inputs.forEach(id => options.push([id, name(id)]));
    select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
    $("method-filter").hidden = false;
    select.value = choice[view];
    const visible = rows.filter(r => {
      if (select.value === "main") return report.representatives.some(([m,c]) => r.method === m && r.classifier === c);
      return select.value === "all" || select.value === r.method;
    });
    const metric = published ? "accuracy" : "macro_f1";
    visible.sort((a,b) => b[metric] - a[metric]);
    if (published) {
      heading("Reported in the paper · 1,097 source images",
        "Tables 6–8, 12 and 13, ranked by reported accuracy. F1 follows the authors’ convention.",
        "These numbers come from the article. The local study uses different screening, background handling, Rips distances and data splits.");
    } else {
      heading(report.held_out + " held-out images · " + report.unique_test + " distinct slices",
        "Ranked by macro-F1. All methods used the same test images. The development set had " + report.development + " images.",
        "Precision, recall and F1 are support-weighted. Both AUCs are macro averages. Patient IDs were unavailable and this test set has been used before. Results are exploratory.");
    }
    const columns = ["Method", "Accuracy", ...(published ? [] : ["Macro-F1", "Correct"]),
                     "Precision", "Recall", "F1", "PR-AUC", "ROC-AUC"];
    table(columns, visible.map(r => [method(r), bar(r.accuracy, published),
      ...(published ? [] : [bar(r.macro_f1), r.correct + " / " + report.held_out]),
      ...[r.precision, r.recall, r.f1, r.pr_auc, r.roc_auc].map(percent)]));
  }

  function showFolds() {
    heading("Layer-wise entropy · five-fold KNN",
      "Mean ± standard deviation across five folds of the " + report.development + " development images.",
      "Identical slices are grouped. Without patient IDs, images from the same person can still occur in different folds.");
    const keys = ["accuracy", "macro_f1", "pr_auc", "roc_auc"];
    table(["Points per layer", "Accuracy", "Macro-F1", "PR-AUC", "ROC-AUC"],
      report.knn_cv.map(row => [row.points.toLocaleString("en-US"),
        ...keys.map(k => percent(row[k]) + " ± " + percent(row[k + "_sd"]))]));
  }

  function showHybrid() {
    const cv = report.hybrid_cv;
    if (!cv) {
      heading("Hybrid vs texture", "Run the updated notebook through Section 11 to publish this comparison.");
      return;
    }
    const {pooled, folds, features} = cv;
    const formatDelta = x => (x > 0 ? "+" : "") + (100 * x).toFixed(2) + " pp";
    const delta = (row, key) => formatDelta(row.hybrid[key] - row.texture[key]);
    const net = pooled.hybrid.correct - pooled.texture.correct;
    const result = net === 0 ? "Both models tied on accuracy" :
      (net > 0 ? "Hybrid" : "Texture alone") + " got " + Math.abs(net) + " more " +
      (Math.abs(net) === 1 ? "image" : "images") + " right";
    const radius = cv.radius === null ? "full filtration" : cv.radius + "-pixel cutoff";
    heading(result + " out of " + pooled.n,
      "Three grouped folds · " + cv.unique + " distinct development slices. Each image was scored once outside its training fold.",
      "Both models use standardization fitted within each fold and distance-weighted 3-NN. The hybrid combines " +
      features.texture + " texture, " + features.cubical + " cubical TDA and " + features.layer +
      " layer-wise Ripser features (" + cv.points.toLocaleString("en-US") + " points per layer at most, " +
      radius + "). Exact duplicates stay together. Patient overlap is unknown.");

    const scope = (label, row) => {
      const cell = element("div", label);
      cell.append(element("small", row.n + " images"));
      return cell;
    };
    const scores = (row, label) => [scope(label, row),
      bar(row.texture.accuracy, false), bar(row.hybrid.accuracy), delta(row, "accuracy"),
      bar(row.texture.macro_f1, false), bar(row.hybrid.macro_f1), delta(row, "macro_f1")];
    table(["Group", "Texture acc.", "Hybrid acc.", "Δ accuracy", "Texture macro-F1", "Hybrid macro-F1", "Δ macro-F1"],
      [scores(pooled, "Pooled"), ...folds.map(row => scores(row, "Fold " + row.fold))]);
    const detail = $("hybrid-detail");
    detail.hidden = false;
    detail.append(element("p", "Δ shows hybrid minus texture in percentage points. The hybrid got " +
                  pooled.hybrid.correct + " correct and texture alone got " + pooled.texture.correct + "."));
    const changed = pooled.corrected + pooled.regressed + pooled.both_wrong;
    const changes = element("div");
    changes.className = "hybrid-changes";
    changes.append(element("h3", changed + " predictions changed"),
      element("p", "The hybrid corrected " + pooled.corrected + " errors and introduced " + pooled.regressed +
        " new ones. On " + pooled.both_wrong + (pooled.both_wrong === 1 ? " image, " : " images, ") +
        "the models chose different incorrect labels."));
    const counts = element("div");
    counts.className = "hybrid-counts";
    report.classes.forEach((label, i) => {
      const total = pooled.texture.confusion_matrix[i].reduce((a,b) => a+b, 0);
      const before = pooled.texture.confusion_matrix[i][i];
      const after = pooled.hybrid.confusion_matrix[i][i];
      const cell = element("div");
      cell.append(element("strong", title(label)), element("span", before + " → " + after + " of " + total));
      counts.append(cell);
    });
    changes.append(element("p", "Correct by class · texture → hybrid"), counts);
    detail.append(changes);
  }

  function showTuning() {
    const study = report.hybrid_cv?.tuning;
    if (!study) {
      heading("Feature tuning", "Run the updated notebook through Section 11 to publish these results.");
      return;
    }
    const labels = {texture: "Texture alone", hybrid: "Original hybrid", selection: "Selection only",
                    weighting: "Weighting only", combined: "Optimized hybrid"};
    const scopes = [["pooled", "All folds pooled"], ...study.folds.map(r => [String(r.fold), "Fold " + r.fold])];
    select.replaceChildren(...scopes.map(([value, text]) => new Option(text, value)));
    select.setAttribute("aria-label", "Validation fold to show");
    select.value = choice.tuning;
    $("method-filter").hidden = false;
    const isPooled = choice.tuning === "pooled";
    const group = isPooled ? study.pooled : study.folds.find(r => String(r.fold) === choice.tuning);
    const options = study.choices.filter(c => isPooled || c.fold === group.fold);
    const {models, n} = group;
    const keys = Object.keys(labels).sort((a,b) => models[b].macro_f1 - models[a].macro_f1);
    const best = keys[0];
    const scope = isPooled ? "All three outer folds" : "Outer fold " + group.fold;
    heading(labels[best] + " leads on macro-F1 · " + percent(models[best].macro_f1),
      scope + " · " + n + " development images. The last three columns count correct predictions by class.",
      "All five use distance-weighted 3-NN on 512 × 512 whole slices. Each training split used three inner grouped folds to choose settings by mean macro-F1. Exact duplicates stay together. Patient overlap is unknown.");
    function methodLabel(key) {
      const cell = element("div", labels[key]);
      const dims = [...new Set(options.filter(c => c.method === key).map(c => c.columns))].sort((a,b) => a-b);
      const count = dims.length ? dims.join(" or ") : (key === "texture" ? report.hybrid_cv.features.texture :
        Object.values(report.hybrid_cv.features).reduce((a,b) => a+b));
      cell.append(element("small", count + " features"));
      return cell;
    }
    const maximum = metric => Math.max(...keys.map(key => models[key][metric]));
    table(["Approach", "Accuracy", "Macro-F1", "Correct", ...report.classes.map(title)],
      keys.map(key => {
        const s = models[key];
        return [methodLabel(key), bar(s.accuracy, s.accuracy === maximum("accuracy")),
          bar(s.macro_f1, s.macro_f1 === maximum("macro_f1")), s.correct + " / " + n,
          ...s.confusion_matrix.map((row, i) => row[i] + " / " + row.reduce((a,b) => a+b, 0))];
      }));

    const detail = $("hybrid-detail");
    detail.hidden = false;
    const highlight = element("div");
    highlight.className = "hybrid-changes";
    highlight.append(element("h3", "Selection + weighting compared with each baseline"));
    const pp = n => (n > 0 ? "+" : "") + (n * 100).toFixed(2) + " pp";
    for (const control of ["texture", "hybrid"]) {
      const {corrected, regressed, both_wrong} = models.combined.vs[control];
      const row = element("p");
      row.append(element("strong", labels[control] + "  ·  "),
        pp(models.combined.accuracy - models[control].accuracy) + " accuracy, " +
        pp(models.combined.macro_f1 - models[control].macro_f1) + " macro-F1. " +
        corrected + " errors corrected, " + regressed + " new errors, " + both_wrong + " changes between incorrect labels.");
      highlight.append(row);
    }
    highlight.append(element("small", "Differences are in percentage points (pp)."));
    const settings = element("details");
    settings.className = "tuning-settings";
    settings.append(element("summary", "Selected features and weights by fold"),
      element("p", "Each model keeps all 30 texture features. Selection ranks each topology group by its ANOVA F score. Weighting multiplies each group’s mean squared distance by the chosen weight. Texture has weight 1."));
    for (const fold of study.folds) {
      if (!isPooled && fold.fold !== group.fold) continue;
      const section = element("div");
      section.append(element("strong", "Fold " + fold.fold));
      for (const c of options.filter(c => c.fold === fold.fold)) {
        const weights = c.cubical_weight === null ? "ordinary Euclidean distance" :
          "cubical weight " + c.cubical_weight + ", Ripser weight " + c.layer_weight;
        section.append(element("p", labels[c.method] + " · " + c.cubical + " cubical and " +
          c.layer + " Ripser features · " + weights));
      }
      settings.append(section);
    }
    detail.append(highlight, settings);
  }

  function render() {
    buttons.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.view === view)));
    area.replaceChildren();
    $("hybrid-detail").replaceChildren();
    $("hybrid-detail").hidden = true;
    $("method-filter").hidden = true;
    select.setAttribute("aria-label", "Configurations to show");
    if (!report) return heading("Results unavailable", "Keep results.js next to this page or rerun Section 11 of the notebook.");
    else if (view === "entropy") return showEntropy();
    else if (view === "hybrid") return showHybrid();
    else if (view === "tuning") return showTuning();
    else if (view === "folds") showFolds();
    else if (view === "local" && report.holdout) showHoldout();
    else showMetrics(view === "paper");
    if (report && view !== "paper") {
      const radius = report.radius === null ? "full filtration" : report.radius + "-pixel cutoff";
      $("method-note").prepend("Whole slices at 512 × 512. Layer-wise entropy uses a " + radius +
        ". The CNN uses a 100 × 100 copy. ");
    }
  }

  select.onchange = () => { choice[view] = select.value; render(); };
  buttons.forEach(b => b.onclick = () => {
    view = b.dataset.view;
    const hasLink = ["hybrid", "tuning", "entropy"].includes(view);
    if (linkedView() || hasLink) {
      history.replaceState(null, "", hasLink ? "#" + view : "#methods");
    }
    render();
  });
  window.addEventListener("hashchange", () => {
    if (linkedView()) {
      view = linkedView();
      render();
    }
  });
  render();
})();

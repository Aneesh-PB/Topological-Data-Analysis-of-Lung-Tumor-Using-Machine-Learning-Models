"use strict";
const $ = id => document.getElementById(id);
const title = text => text.charAt(0).toUpperCase() + text.slice(1);

// Use the same configuration for the aggregate table and every CT, regardless of its label.
const modelKey = row => row.method + "|" + row.classifier;
const modelFamily = method => {
  if (method.startsWith("layer_")) return "layer";
  if (["direct", "entropy_profile"].includes(method)) return "direct";
  if (["texture", "hand", "cnn"].includes(method)) return method;
  if (["hybrid", "combined", "selection", "weighting", "whole_cubical", "whole_ripser",
       "entropy_hybrid"].includes(method)) return "hybrid";
  throw Error("Unclassified method: " + method);
};
function bestInFamily(rows, primary, secondary) {
  const sorted = [...rows].sort((a,b) => b[primary] - a[primary] || b[secondary] - a[secondary] ||
    modelKey(a).localeCompare(modelKey(b)));
  const leaders = new Map();
  for (const row of sorted) {
    const family = modelFamily(row.method);
    if (!leaders.has(family)) leaders.set(family, row);
  }
  return [...leaders.values()];
}
const study = window.CT_STUDY;
const leaders = bestInFamily(study.holdout.results, "macro_f1", "accuracy");
const paperLeaders = bestInFamily(study.published, "accuracy", "f1");
const modelGroups = {main: leaders.map(modelKey), paper: paperLeaders.map(modelKey)};
const methodName = method => {
  if (method.startsWith("layer_")) return "Layer-wise entropy · " + Number(method.slice(6)).toLocaleString("en-US") + " points";
  return {texture:"Texture alone", hybrid:"Original hybrid", combined:"Optimized hybrid",
    entropy_profile:"Direct entropy profile", entropy_hybrid:"Entropy hybrid",
    selection:"Selection only", weighting:"Weighting only", whole_cubical:"Cubical + texture",
    whole_ripser:"Grid Ripser + texture", direct:"Direct image entropy", hand:"Handcrafted features",
    cnn:"CNN"}[method];
};

// Decorative sampled curves, independent of patient data.
const svg = $("contours");
for (let i = 0; i < 16; i++) {
  const path = document.createElementNS(svg.namespaceURI, "path");
  const x = 5 + i * 2, y = 73 + i * 3.7;
  path.setAttribute("d", `M ${x} ${y} C 58 ${y+20} 58 ${-40+7*i} 113 ${27+5*i}
    S 177 ${114+1.8*i} 212 ${55+3*i} S 254 ${8+5*i} ${293-i} ${50+4*i}`);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", i === 6 ? "#d05b29" : "#268269");
  path.setAttribute("stroke-width", i === 6 ? 2.7 : 1.15);
  svg.append(path);
}
if (window.CT_STUDY) {
  const results = window.CT_STUDY.holdout.results;
  const top = leaders[0];
  $("overview").textContent = "Compare the top model in each of " + leaders.length + " families. " +
    methodName(top.method) + " led on macro-F1, with " + top.correct + " of " + study.held_out +
    " held-out images classified correctly.";
  const download = $("download");
  download.disabled = false;
  download.onclick = () => {
    const columns = ["method","classifier","correct","accuracy","macro_f1","precision","recall","f1","pr_auc","roc_auc",
                     "corrected","regressed","both_wrong"];
    const rows = results.map(row => columns.map(key => row[key]).join(","));
    const file = new Blob([[columns.join(","), ...rows].join("\r\n")], {type:"text/csv"});
    const a = document.createElement("a");
    a.href = URL.createObjectURL(file);
    a.download = "lung-ct-held-out-results.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}

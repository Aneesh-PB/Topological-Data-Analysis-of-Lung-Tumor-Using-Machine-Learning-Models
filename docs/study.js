"use strict";
const $ = id => document.getElementById(id);
const title = text => text.charAt(0).toUpperCase() + text.slice(1);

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
  const result = key => results.find(r => r.method === key && (key !== "direct" || r.classifier === "KNN"));
  $("overview").textContent = result("entropy_hybrid") ?
    "On " + window.CT_STUDY.held_out + " held-out images, the original direct entropy model classified " +
      result("direct").correct + " correctly, the direct entropy profile " + result("entropy_profile").correct +
      ", the entropy hybrid " + result("entropy_hybrid").correct + " and the CNN " + result("cnn").correct + "." :
    "Explore " + results.length + " configurations on the same held-out images, alongside grouped validation and published results.";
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

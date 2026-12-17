"use strict";
(() => {
  const file=$("file"), drop=$("drop"), filter=$("scan-filter"), view=$("scan-view");
  const canvas=$("preview"), context=canvas.getContext("2d");
  const classes=["Benign","Malignant","Normal"];
  const names={
    texture:"Texture alone", hybrid:"Original hybrid", combined:"Optimized hybrid",
    entropy_profile:"Direct entropy profile", entropy_hybrid:"Entropy hybrid",
    selection:"Selection only", weighting:"Weighting only", whole_cubical:"Cubical + texture",
    whole_ripser:"Grid Ripser + texture", direct:"Direct entropy", hand:"Handcrafted features", cnn:"CNN"
  };
  const entropyModels=["direct|KNN","entropy_profile|1-NN","entropy_hybrid|1-NN","cnn|CNN"];
  const main=["entropy_profile|1-NN","entropy_hybrid|1-NN","texture|3-NN","hybrid|3-NN","combined|3-NN","whole_cubical|3-NN","whole_ripser|3-NN",
              "layer_3000|KNN","hand|Random Forest","direct|KNN","cnn|CNN"];
  const samples=[...document.querySelectorAll("#samples [data-sample]")];
  let worker, active=0, running=false, results=null, selected=null, request=null;

  function make(tag,text) {
    const node=document.createElement(tag);
    if (text!==undefined) node.textContent=text;
    return node;
  }
  function clear() {
    active++;
    request?.abort();
    request=null;
    selected=null;
    for(const button of samples) button.setAttribute("aria-pressed","false");
    $("sample-score").textContent="";
    $("sample-score").hidden=true;
    if (worker) worker.terminate();
    worker=null;
    running=false;
    results=null;
    paperMethods.setScan(null, null);
    file.value="";
    context.clearRect(0,0,512,512);
    $("filename").textContent="";
    $("dimensions").textContent="";
    $("choose-label").textContent="Upload CT image";
    $("predictions").replaceChildren();
    $("scan-title").textContent="";
    $("scan-progress").textContent="";
    $("scan-error").textContent="";
    $("scan-error").hidden=$("reset").hidden=view.hidden=filter.hidden=$("caution").hidden=true;
  }
  function fail(message) {
    clear();
    $("scan-error").textContent=message;
    $("scan-error").hidden=false;
  }
  function modelHeading(key) {
    const [method,clf]=key.split("|");
    const label=names[method] || "Layer-wise Ripser · "+Number(method.slice(6)).toLocaleString("en-US");
    const th=make("th",label);
    th.scope="row";
    th.append(make("small",method==="cnn" ? "100 × 100 input" : clf==="1-NN" ? "1-NN · single vote" : clf));
    return th;
  }
  function probabilityTable(keys, heading=modelHeading) {
    const table=make("table");
    table.setAttribute("aria-label","Class probabilities for the selected CT slice");
    const labels=table.createTHead().insertRow();
    for (const label of ["Method","Prediction",...classes]) {
      const th=make("th",label); th.scope="col"; labels.append(th);
    }
    const body=table.createTBody(), votes=[0,0,0];
    for (const key of keys) {
      const p=results[key], best=p.indexOf(Math.max(...p));
      votes[best]++;
      const row=body.insertRow();
      row.append(heading(key),make("td",classes[best]));
      row.dataset.model=key;
      p.forEach((v,i)=>{
        const single=key.endsWith("|1-NN");
        const cell=make("td",single ? (i===best ? "1 vote" : "0 votes") : (100*v).toFixed(2)+"%");
        cell.dataset.label=classes[i];
        cell.dataset.probability=String(v);
        if (i===best) cell.className="winning";
        const meter=make("span"), fill=make("i");
        meter.className="meter";
        fill.style.width=(100*v)+"%";
        meter.append(fill); cell.append(meter); row.append(cell);
      });
    }
    return {table, votes};
  }
  function draw() {
    if (!results) return;
    const scope=filter.value;
    const keys=scope==="main" ? main : scope==="entropy" ? entropyModels : paperMethods.keys(scope) ?? Object.keys(results).filter(k=>{
      if (scope==="all") return true;
      const clf=k.split("|")[1];
      if (scope==="project") return ["1-NN","3-NN"].includes(clf);
      return scope==="knn" ? ["KNN","1-NN","3-NN"].includes(clf) :
        clf==={forest:"Random Forest",boost:"XGBoost",svm:"SVM"}[scope];
    });
    const {table,votes}=probabilityTable(keys);
    $("scan-title").textContent=votes.includes(keys.length) ? "All "+keys.length+" predict "+classes[votes.indexOf(keys.length)].toLowerCase() :
      "The displayed models disagree";
    $("scan-progress").textContent=votes.map((v,i)=>v+" "+classes[i].toLowerCase()).join(" · ");
    if (selected) {
      const matches=votes[classes.indexOf(selected.dataset.sample)];
      $("sample-score").textContent=matches+" of "+keys.length+" displayed models match the dataset label.";
      $("sample-score").hidden=false;
    }
    $("predictions").replaceChildren(table);
    $("caution").textContent=(keys.some(k=>k.endsWith("|1-NN")) ?
      "A 1-NN vote shows the closest training slice’s label. It does not measure certainty. " : "") +
      "Class probabilities are uncalibrated. Agreement does not establish a diagnosis.";
    $("loading").hidden=true;
    filter.hidden=$("caution").hidden=false;
  }

  // Inspect the image format and size before allocating a decoded bitmap.
  function validate(bytes) {
    const v=new DataView(bytes);
    const check=(w,h)=>{
      if(Math.min(w,h)<512) throw Error("Choose an original image at least 512 pixels wide and high.");
      if(w*h>16000000) throw Error("The image exceeds 16 megapixels.");
    };
    if(bytes.byteLength<26) throw Error("The image is incomplete.");
    if(v.getUint32(0)===0x89504e47 && v.getUint32(4)===0x0d0a1a0a) {
      check(v.getUint32(16),v.getUint32(20));
      if (v.getUint8(24)!==8 || ![0,2,6].includes(v.getUint8(25)))
        throw Error("Choose an 8-bit grayscale or RGB PNG.");
      for(let i=8;i+12<=bytes.byteLength;i+=12+v.getUint32(i)) {
        if(v.getUint32(i+4)===0x6163544c) throw Error("Select a single CT slice. Animated PNGs are unsupported.");
      }
      return "image/png";
    }
    if(v.getUint16(0)===0xffd8){
      for(let i=2;i+10<bytes.byteLength;){
        if(v.getUint8(i++)!==255) break;
        let marker=v.getUint8(i++);
        while(marker===255 && i+10<bytes.byteLength) marker=v.getUint8(i++);
        if([192,193,194].includes(marker)) {
          check(v.getUint16(i+5),v.getUint16(i+3));
          if (v.getUint8(i+2)!==8 || ![1,3].includes(v.getUint8(i+7)))
            throw Error("Choose an 8-bit grayscale or RGB JPEG.");
          return "image/jpeg";
        }
        const size=v.getUint16(i);
        if(size<2 || marker===218) break;
        i+=size;
      }
    }
    throw Error("Use a single JPEG or PNG export. DICOM, PDF and other file types are unsupported.");
  }
  async function decode(f) {
    if(!f.size || f.size>20*1024*1024) throw Error("Choose a nonempty file of 20 MB or less.");
    const bytes=await f.arrayBuffer(), type=validate(bytes);
    const bitmap=await createImageBitmap(new Blob([bytes],{type}),{colorSpaceConversion:"none",imageOrientation:"from-image"});
    try {
      const {width,height}=bitmap;
      if(width*height>16000000 || Math.min(width,height)<512) throw Error("Unsupported image dimensions.");
      const surface=make("canvas");
      surface.width=width; surface.height=height;
      const ctx=surface.getContext("2d",{willReadFrequently:true});
      ctx.drawImage(bitmap,0,0);
      const rgba=ctx.getImageData(0,0,width,height).data;
      const gray=new Uint8Array(width*height);
      for(let i=0,j=0;i<gray.length;i++,j+=4) {
        if(rgba[j+3]!==255) throw Error("Transparent pixels are unsupported. Use an opaque export.");
        gray[i]=(rgba[j]*19595+rgba[j+1]*38470+rgba[j+2]*7471+32768)>>16;
      }
      return {gray,width,height};
    } finally { bitmap.close(); }
  }

  async function analyze(files, sample=null) {
    const input=Array.from(files);
    if (!sample && !input.length) return;
    clear();
    const current=active;
    if (!sample && input.length!==1) return fail("Please select one CT slice at a time.");
    if (location.protocol==="file:") return fail("Use the live GitHub Pages site or serve this folder over localhost for on-device predictions.");
    selected=sample;
    selected?.setAttribute("aria-pressed","true");
    $("reset").hidden=false;
    $("choose-label").textContent=sample ? "Upload CT image" : "Change image";
    $("reset").textContent="Cancel";
    running=true;
    try {
      let f=input[0];
      if (sample) {
        $("scan-title").textContent="Loading "+sample.dataset.sample.toLowerCase()+" sample…";
        $("loading").removeAttribute("value");
        $("loading").hidden=view.hidden=false;
        request=new AbortController();
        const response=await fetch(sample.querySelector("img").src,{
          signal:request.signal, credentials:"omit", referrerPolicy:"no-referrer"
        });
        if (!response.ok) throw Error("Sample unavailable. Try another slice or upload an image.");
        f=await response.blob();
        if (current!==active) return;
        request=null;
      }
      const image=await decode(f);
      if (current!==active) return;
      $("filename").textContent=sample ? "Dataset label · "+sample.dataset.sample : f.name;
      $("dimensions").textContent=image.width+" × "+image.height+" source · 512 × 512 preview";
      $("scan-title").textContent="Comparing 38 configurations";
      $("scan-progress").textContent="Checking image quality…";
      $("loading").removeAttribute("value");
      $("loading").hidden=view.hidden=false;
      worker=new Worker("scan-worker.js?v=2");
      worker.onerror=()=>{if(current===active)fail("The analysis worker could not start. Reload the page and try again.");};
      worker.onmessage=({data})=>{
        if(current!==active || !running) return;
        if(data.type==="error") return fail(data.message);
        if(data.type==="preview") {
          const preview=context.createImageData(512,512);
          data.pixels.forEach((x,i)=>{
            preview.data[4*i]=preview.data[4*i+1]=preview.data[4*i+2]=x;
            preview.data[4*i+3]=255;
          });
          context.putImageData(preview,0,0);
        }
        if(data.type==="progress"){
          $("scan-progress").textContent=data.text;
          $("loading").value=data.value;
        }
        if(data.type==="results"){
          worker.terminate(); worker=null;
          running=false;
          $("reset").textContent="Clear";
          results=data.result;
          draw();
          paperMethods.setScan(probabilityTable, selected?.dataset.sample);
        }
      };
      worker.postMessage(image,[image.gray.buffer]);
    } catch (e) {
      if(current===active) fail(sample ? "Could not load the sample. Check your connection or try another slice." :
        e instanceof DOMException ? "Cannot decode this image. Choose a valid 8-bit JPEG or PNG." : e.message);
    }
  }
  $("choose").onclick=()=>file.click();
  for(const button of samples) button.onclick=()=>analyze([],button);
  file.onchange=()=>analyze(file.files);
  $("reset").onclick=()=>{const previous=selected; clear(); (previous||$("choose")).focus();};
  filter.onchange=draw;
  $("paper-try").onclick=()=>{
    filter.value=$("paper-group").value;
    draw();
  };
  drop.ondragover=e=>{e.preventDefault();drop.classList.add("drag");};
  drop.ondragleave=()=>drop.classList.remove("drag");
  drop.ondrop=e=>{e.preventDefault();drop.classList.remove("drag");analyze(e.dataTransfer.files);};
  for(const event of ["dragover","drop"]) window.addEventListener(event,e=>{
    if(e.dataTransfer?.types.includes("Files")) e.preventDefault();
  });
  window.addEventListener("pagehide",clear);
})();

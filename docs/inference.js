"use strict";
// Binary model parameters are little-endian typed arrays, never executable model code.
function unpack(buffer) {
  const length=new DataView(buffer).getUint32(0,true);
  const offset=Math.ceil((length+4)/8)*8;
  const types={f4:Float32Array,f8:Float64Array,u1:Uint8Array,i4:Int32Array};
  const text=new TextDecoder().decode(new Uint8Array(buffer,4,length));
  const data=JSON.parse(text,(_,v)=>v?.dtype ?
    new types[v.dtype](buffer,offset+v.offset,v.length) : v);
  if(data.version!==1 || data.classes.join("/")!=="benign/malignant/normal") throw Error("Unexpected model format");
  for(const model of Object.values(data.paper)){
    if(model.x) continue;
    const width=model.mean.length, row=data.hybrid.mean.length;
    model.x=new Float64Array(width*data.labels.length);
    for(let i=0;i<data.labels.length;i++)model.x.set(data.hybrid.x.subarray((i+1)*row-width,(i+1)*row),i*width);
  }
  return data;
}

function standardize(x,model) {
  const z=Float64Array.from(x,(v,j)=>(v-model.mean[j])/model.scale[j]);
  if(z.length!==model.mean.length || !z.every(Number.isFinite)) throw Error("Unexpected feature values");
  return z;
}
function neighbors(x, model, labels, selected) {
  const dist=new Float64Array(labels.length);
  for(let i=0;i<labels.length;i++) {
    let d=0, start=i*x.length;
    if(selected) {
      const {idx,weights}=selected;
      for(let j=0;j<idx.length;j++) {
        const k=idx[j];
        d+=((x[k]-model.x[start+k])*weights[j])**2;
      }
    } else if(model.p===1) {
      for(let j=0;j<x.length;j++) d+=Math.abs(x[j]-model.x[start+j]);
    } else {
      for(let j=0;j<x.length;j++) d+=(x[j]-model.x[start+j])**2;
    }
    dist[i]=model.p===1 ? d : Math.sqrt(d);
  }
  const ids=Array.from(dist.keys()).sort((a,b)=>dist[a]-dist[b]).slice(0,model.k||3);
  const exact=dist[ids[0]]<1e-9, votes=[0,0,0];
  for(const i of ids) votes[labels[i]]+=exact ? Number(dist[i]<1e-9) : 1/dist[i];
  const s=sum(votes);
  return votes.map(v=>v/s);
}

function softmax(logits) {
  const best=Math.max(...logits), e=Array.from(logits,v=>Math.exp(v-best)), total=sum(e);
  return e.map(v=>v/total);
}

function trees(x,model) {
  const {nodes,roots,classId,base}=model;
  const scores=Array(3).fill(base||0);
  for(let t=0;t<roots.length;t++){
    let j=roots[t]*4;
    while(nodes[j]>=0){
      const v=Math.fround(x[nodes[j]]);
      const left=classId ? v<nodes[j+1] : v<=nodes[j+1];
      j=4*nodes[j+(left?2:3)];
    }
    if(classId) scores[classId[t]]=Math.fround(scores[classId[t]]+nodes[j+1]);
    else for(let k=0;k<3;k++) scores[k]+=nodes[j+k+1];
  }
  return classId ? softmax(scores) : scores.map(x=>x/roots.length);
}

// Pairwise probabilities and multiclass coupling for the three-class SVC.
function svc(x,model) {
  const {support,coeff,counts,kernel,degree,gamma,a,b,bias}=model.svm;
  const n=support.length, poly=kernel==="poly";
  const K=Float64Array.from(support,id=>{
    let s=0, start=id*x.length;
    for(let j=0;j<x.length;j++) {
      const v=model.x[start+j];
      s+=poly?x[j]*v:(x[j]-v)**2;
    }
    return poly?(gamma*s)**degree:Math.exp(-gamma*s);
  });
  const start=[0,counts[0],counts[0]+counts[1],n];
  const Q=Array.from({length:3},()=>[0,0,0]);
  let t=0;
  for(let i=0;i<3;i++)for(let j=i+1;j<3;j++){
    let s=0;
    for(let r=start[i];r<start[i+1];r++)s+=coeff[(j-1)*n+r]*K[r];
    for(let r=start[j];r<start[j+1];r++)s+=coeff[i*n+r]*K[r];
    const p=Math.min(1-1e-7,Math.max(1e-7,1/(1+Math.exp((s+bias[t])*a[t]+b[t]))));
    t++;
    Q[i][i]+=(1-p)**2; Q[j][j]+=p*p;
    Q[i][j]=Q[j][i]=-p*(1-p);
  }
  const probs=[1/3,1/3,1/3];
  for(let it=0;it<100;it++) {
    const qp=Q.map(row=>row.reduce((s,x,i)=>s+x*probs[i],0));
    let pqp=qp.reduce((s,x,i)=>s+x*probs[i],0);
    if(Math.max(...qp.map(v=>Math.abs(pqp-v)))<.005/3)break;
    for(let i=0;i<3;i++){
      const diff=(pqp-qp[i])/Q[i][i];
      probs[i]+=diff;
      pqp=(pqp+diff*(diff*Q[i][i]+2*qp[i]))/(1+diff)**2;
      for(let j=0;j<3;j++){
        qp[j]=(qp[j]+diff*Q[i][j])/(1+diff);
        probs[j]/=1+diff;
      }
    }
  }
  return probs;
}

// Valid 3x3 convolutions, 2x2 max pooling and dense layers from paper_cnn.py.
function convolutional(pixels,weights) {
  let a=Float32Array.from(areaResize(pixels,N,N,100,100),v=>v/255), width=100, channels=1;
  for(let stage=0;stage<6;stage+=2){
    const kernel=weights[stage], bias=weights[stage+1], c=bias.length;
    const w=Math.floor((width-2)/2), out=new Float32Array(w*w*c);
    const acc=new Float64Array(c);
    for(let y=0;y<w*2;y++) for(let x=0;x<w*2;x++) {
      acc.set(bias);
      let k=0;
      for(let r=0;r<3;r++) {
        const offset=((y+r)*width+x)*channels;
        for(let j=0;j<3*channels;j++,k+=c) {
          const v=a[offset+j];
          if(v!==0) for(let z=0;z<c;z++) acc[z]+=v*kernel[k+z];
        }
      }
      const base=((y>>1)*w+(x>>1))*c;
      for(let z=0;z<c;z++)if(acc[z]>out[base+z])out[base+z]=acc[z];
    }
    a=out; width=w; channels=c;
  }
  for(let stage=6;stage<12;stage+=2) {
    const matrix=weights[stage], out=Float64Array.from(weights[stage+1]);
    for(let j=0;j<a.length;j++) if(a[j]!==0)
      for(let k=0;k<out.length;k++)out[k]+=a[j]*matrix[j*out.length+k];
    a=Float32Array.from(out,v=>stage<10 ? Math.max(v,0) : v);
  }
  return softmax(a);
}

// Nearest-neighbor voting for two local extensions, independent of the paper models.
function profileVotes(data, profile, hybrid) {
  const {x, width, weight}=data.profiles;
  if (width!==profile.length || x.length!==width*data.labels.length)
    throw Error("Incompatible entropy profiles");
  const nearest=[Infinity,Infinity], votes=[[0,0,0],[0,0,0]];
  const h=data.hybrid, size=h.mean.length;
  data.labels.forEach((label,i)=>{
    let squared=0, fine=0, layer=0, texture=0;
    for (let j=0;j<width;j++) {
      const delta=profile[j]-x[i*width+j];
      squared+=delta*delta;
      if (j<1024) fine+=Math.abs(delta);
    }
    for (let j=0;j<30;j++) texture+=Math.abs(hybrid[j]-h.x[i*size+j]);
    for (let j=126;j<size;j++) layer+=Math.abs((hybrid[j]-h.x[i*size+j])*h.scale[j]);
    const mixed=fine/1024+layer/512+weight*texture/30;
    [squared,mixed].forEach((d,k)=>{
      if (d<nearest[k]) {
        nearest[k]=d;
        votes[k].fill(0);
        votes[k][label]=1;
      }
    });
  });
  return votes;
}

function infer(data, values, pixels, progress=()=>{}, required=null) {
  const result={};
  // The offline parity test still exercises the full bundle when no list is supplied.
  const wanted=(method,clf)=>!required || required.includes(method+"|"+clf);
  const insert=(method,clf,prob)=>{
    if(!prob.every(v=>v>=0 && v<=1 && Number.isFinite(v)) || Math.abs(sum(prob)-1)>1e-5)
      throw Error("Invalid model probabilities");
    result[method+"|"+clf]=prob;
  };
  progress(5,"Measuring texture and shape");
  const hand=handcrafted(pixels), all=texture(values,pixels);
  progress(14,"Computing cubical persistence");
  const {direct,profile}=cubicalFeatures(values,pixels,all);
  const useGrid=wanted("whole_ripser","3-NN");
  if(useGrid) {
    progress(31,"Building the grid point cloud");
    gridFeatures(values,all);
  }
  // The hybrid distance uses the 3,000-point layer profile even when another cap wins.
  const caps=[500,800,1000,2000,3000].filter(n=>n===3000 || !required ||
    required.some(k=>k.startsWith("layer_"+n+"|")));
  const paper={hand,direct,...layers(pixels,caps,
    i=>progress(38+Math.round(i/256*47),"Computing layer-wise persistence"))};
  const hybrid=standardize([...data.hybrid.names.slice(0,126).map(name=>all[name]),...paper.layer_3000],data.hybrid);
  const grid=useGrid ? standardize(data.grid.names.map(name=>all[name]),data.grid) : null;
  progress(86,"Comparing model predictions");
  const [profileVote,hybridVote]=profileVotes(data,profile,hybrid);
  if(wanted("entropy_profile","1-NN")) insert("entropy_profile","1-NN",profileVote);
  if(wanted("entropy_hybrid","1-NN")) insert("entropy_hybrid","1-NN",hybridVote);
  for(const [key,spec] of Object.entries(data.project)){
    if(!wanted(key,"3-NN")) continue;
    const isGrid=key==="whole_ripser";
    insert(key,"3-NN",neighbors(isGrid?grid:hybrid,isGrid?data.grid:data.hybrid,data.labels,spec));
  }
  for(const [key,model] of Object.entries(data.paper)) {
    if(required && !required.some(k=>k.startsWith(key+"|"))) continue;
    const x=standardize(paper[key],model);
    if(wanted(key,"KNN")) insert(key,"KNN",neighbors(x,model,data.labels));
    if(wanted(key,"Random Forest")) insert(key,"Random Forest",trees(x,model.forest));
    if(wanted(key,"SVM")) insert(key,"SVM",svc(x,model));
    if(wanted(key,"XGBoost")) insert(key,"XGBoost",trees(x,model.boost));
  }
  progress(95,"Running the convolutional network");
  if(wanted("cnn","CNN")) insert("cnn","CNN",convolutional(pixels,data.cnn));
  if(required?.some(k=>!result[k])) throw Error("A selected model is unavailable. Reload the page.");
  return result;
}

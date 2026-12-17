"use strict";
// Persistent homology on the same grayscale filtration and point samples as the Python study.
const N = 512, SIZE = N * N;
const sum = values => values.reduce((a,b) => a+b, 0);
const entropy = life => {
  const total = sum(life);
  if (!total || life.length < 2) return 0;
  let h = 0;
  for (const l of life) if (l > 0) h -= l/total * Math.log(l/total);
  return h;
};

function describe(out, key, pairs, essential, maximum = 1) {
  const lengths = [];
  const bins = new Int32Array(16);
  let max = 0;
  for (const [a,b] of pairs) {
    if (b-a <= 1/255) continue;
    lengths.push(b-a);
    max = Math.max(max, b-a);
    for (let i=0; i<16; i++) {
      const t = i === 15 ? maximum : (maximum/15) * i;
      if (a <= t && t < b) bins[i]++;
    }
  }
  const count = lengths.length, total = sum(lengths), mean = total / (count || 1);
  const std = Math.sqrt(lengths.reduce((s,x) => s+(x-mean)**2,0)/(count || 1));
  const h = entropy(lengths);
  const stats = {count, essential, total, mean, std, max, entropy:h, normalized_entropy:count>1?h/Math.log(count):0};
  for (const [k,x] of Object.entries(stats)) out[key+"_"+k] = x;
  bins.forEach((x,i) => out[key+"_betti_"+String(i).padStart(3,"0")] = x);
}

function find(parent, i) {
  while (parent[i] !== i) {
    parent[i] = parent[parent[i]];
    i = parent[i];
  }
  return i;
}

// A top-cell cubical filtration connects touching corners. The vertex construction uses
// edge neighbors. In dimension 1 use the complementary connectivity plus the exterior.
function cubical(field, ascending, corners, exterior) {
  const parent = new Int32Array(SIZE+1).fill(-1);
  const pairs = [];
  parent[SIZE] = SIZE;
  function join(i, j, level) {
    if (parent[j] === -1) return;
    let a = find(parent,i), b = find(parent,j);
    if (a === b) return;
    if (b===SIZE || (a!==SIZE && (ascending ? field[b]<field[a] : field[b]>field[a]))) {
      const t = a; a=b; b=t;
    }
    if (level !== field[b]) pairs.push(ascending ? [field[b],level] : [level,field[b]]);
    parent[b] = a;
  }
  const order = Uint32Array.from({length:SIZE}, (_,i) => i).sort((a,b) => field[a]-field[b]);
  for (let j=0; j<SIZE; j++) {
    const i = order[ascending ? j : SIZE-1-j], x = i % N;
    const level = field[i];
    parent[i] = i;
    if (exterior && (x===0 || x===N-1 || i<N || i>=SIZE-N)) join(i,SIZE,level);
    if (x) join(i,i-1,level);
    if (x<N-1) join(i,i+1,level);
    if (i>=N) {
      join(i,i-N,level);
      if (corners && x) join(i,i-N-1,level);
      if (corners && x<N-1) join(i,i-N+1,level);
    }
    if (i<SIZE-N) {
      join(i,i+N,level);
      if (corners && x) join(i,i+N-1,level);
      if (corners && x<N-1) join(i,i+N+1,level);
    }
  }
  return pairs;
}

// The global values and the project profiles use exactly the same finite bars.
function entropyProfile(diagrams) {
  const profile=[];
  for (const width of [1,4,16]) for (const axis of [0,1]) for (const pairs of diagrams) {
    const mass=new Float64Array(256/width), terms=new Float64Array(256/width);
    for (const pair of pairs) {
      const bin=Math.floor(Math.round(255*pair[axis])/width);
      const length=Math.round(255*(pair[1]-pair[0]));
      if (length>0) {
        mass[bin]+=length;
        terms[bin]+=length*Math.log(length);
      }
    }
    mass.forEach((m,j)=>profile.push(m ? Math.log(m)-terms[j]/m : 0));
  }
  return profile;
}

function cubicalFeatures(values, pixels, out) {
  for (const [name, field] of [["sublevel",values], ["superlevel",values.map(v => 1-v)]]) {
    describe(out,"tda_"+name+"_h0",cubical(field,true,true,false),1);
    describe(out,"tda_"+name+"_h1",cubical(field,false,false,true),0);
  }
  const f = Float64Array.from(pixels, a => a/255);
  const diagrams=[cubical(f,true,false,false), cubical(f,false,true,true)];
  return {direct:diagrams.map(pairs => entropy(pairs.map(([a,b]) => b-a))),
          profile:entropyProfile(diagrams)};
}

// PCG64 and bounded draws for numpy.default_rng(42).choice(..., replace=False).
function sampler() {
  let state = 274674114334540486603088602300644985544n, cached = null;
  function word() {
    if (cached !== null) { const v = cached; cached = null; return v; }
    state = BigInt.asUintN(128, state * 47026247687942121848144207491837523525n +
      332724090758049132448979897138935081983n);
    const x = BigInt.asUintN(64, state ^ (state >> 64n)), r = state >> 122n;
    const bits = BigInt.asUintN(64, (x >> r) | (x << (64n-r)));
    cached = Number(bits >> 32n);
    return Number(bits & 0xffffffffn);
  }
  function pick(n) {
    if (n <= 1) return 0;
    let p;
    do { p = word()*n; } while ((p>>>0) < 4294967296%n);
    return Math.floor(p/4294967296);
  }
  function shuffle(a, start) {
    for (let j=a.length-1; j>=Math.max(start,1); j--) {
      const k=pick(j+1), tmp=a[j]; a[j]=a[k]; a[k]=tmp;
    }
  }
  return points => {
    const n=points.length, count=Math.min(n,3000);
    if (n<=500) return points;
    if (n>10000 && count>Math.floor(n/50)) {
      shuffle(points,n-count);
      return points.slice(n-count);
    }
    const used = new Set(), result=[];
    for (let i=n-count; i<n; i++) {
      const j = pick(i+1), index=used.has(j) ? i : j;
      used.add(index);
      result.push(points[index]);
    }
    shuffle(result,1);
    return result;
  };
}

// Symmetric difference of sorted sparse binary columns.
const EMPTY = [];
function xor(a,b) {
  if (a===b) return EMPTY;
  if (!a.length) return b;
  if (!b.length) return a;
  const c=[];
  let i=0, j=0;
  while (i<a.length || j<b.length) {
    if (j===b.length || a[i]<b[j]) c.push(a[i++]);
    else if (i===a.length || b[j]<a[i]) c.push(b[j++]);
    else { i++; j++; }
  }
  return c.length ? c : EMPTY;
}

// Insert edges by length. The first triangle at an edge eliminates that edge.
// Further triangles reduce against the remaining cycle generators over F2.
function rips(n, edges, distance) {
  const parent = Int32Array.from({length:n},(_,i) => i);
  const adj=Array.from({length:n},() => new Map());
  const birth=[], relations=[], h0=[], h1=[];
  let loops=0;
  for (const code of edges) {
    const u=Math.floor(code/n), v=code%n;
    const a=find(parent,u), b=find(parent,v);
    const d=distance(code);
    let path=EMPTY;
    if (a!==b) {
      parent[b]=a;
      h0.push([0,d]);
    } else {
      let left=adj[u], right=adj[v];
      if (left.size>right.size) { const t=left; left=right; right=t; }
      let triangle=false;
      for (const [k,p] of left) {
        const q=right.get(k);
        if (!q) continue;
        if (!loops && triangle) break;
        const other=xor(p,q);
        if (!triangle) { path=other; triangle=true; continue; }
        let col=xor(path,other);
        while (col.length) {
          const pivot=col[col.length-1];
          if (!relations[pivot]) {
            relations[pivot]=col;
            loops--;
            if (d>birth[pivot]) h1.push([birth[pivot],d]);
            break;
          }
          col=xor(col,relations[pivot]);
        }
      }
      if (!triangle) {
        path=[birth.length];
        birth.push(d);
        loops++;
      }
    }
    adj[u].set(v,path);
    adj[v].set(u,path);
  }
  return {h0,h1,loops};
}

function layerEntropies(points) {
  const n=points.length;
  if (n<2) return [0,0];
  const buckets=Array.from({length:145},() => []);
  const cells=Array.from({length:43*43},() => []);
  for (let i=0;i<n;i++) {
    const x=points[i]%N,y=points[i]>>9, gx=Math.floor(x/12),gy=Math.floor(y/12);
    for (let b=Math.max(gy-1,0);b<=Math.min(gy+1,42);b++) {
      for (let a=Math.max(gx-1,0);a<=Math.min(gx+1,42);a++) {
        for (const j of cells[b*43+a]) {
          const d=(x-points[j]%N)**2+(y-(points[j]>>9))**2;
          if (d<=144) buckets[d].push(i*n+j);
        }
      }
    }
    cells[gy*43+gx].push(i);
  }
  const edges=[].concat(...buckets);
  const pairs=rips(n,edges,code=>{
    const i=points[Math.floor(code/n)], j=points[code%n];
    return Math.sqrt((i%N-j%N)**2+((i>>9)-(j>>9))**2);
  });
  return [pairs.h0,pairs.h1].map(bars => entropy(bars.map(([a,b])=>b-a)));
}

function layers(pixels, caps, progress) {
  const byLevel=Array.from({length:256},()=>[]);
  pixels.forEach((v,i) => byLevel[v].push(i));
  const choose=sampler(), output={};
  for (const cap of caps) output["layer_"+cap]=new Float64Array(512);
  for (let i=0;i<256;i++) {
    const pts=choose(byLevel[i]);
    let count=-1, values;
    for (const cap of caps) {
      const n=Math.min(cap,pts.length);
      if (count!==n) values=layerEntropies(pts.slice(0,n));
      count=n;
      output["layer_"+cap].set(values,2*i);
    }
    if (i%8===0 && progress) progress(i);
  }
  return output;
}

// Compensated products preserve the training runtime's dot-product rounding on grid ties.
function fma(a,b,c) {
  const p=a*b, t=p+c;
  if (!p || !c) return t;
  const ar=a*134217729, br=b*134217729;
  const ah=ar-(ar-a), bh=br-(br-b);
  const al=a-ah, bl=b-bh;
  const e=(((ah*bh-p)+ah*bl)+al*bh)+al*bl;
  const s=p>=c ? (p-t)+c : (c-t)+p;
  return t+(s+e);
}

function gridFeatures(image, out) {
  const pts=[];
  for (let i=0;i<1024;i++) {
    const y=Math.round(Math.floor(i/32)*511/31), x=Math.round((i%32)*511/31);
    pts.push([y/511,x/511,image[y*N+x]]);
  }
  // Greedy farthest point permutation with the first grid sample as anchor.
  const n=256, closest=new Float64Array(1024).fill(Infinity);
  const selected=[], dist=new Float32Array(n*n), edges=[];
  let index=0;
  for (let i=0;i<n;i++) {
    const [x,y,z]=pts[index];
    selected.push(index);
    let max=-1;
    for (let j=0;j<1024;j++) {
      const [a,b,c]=pts[j];
      const dot=fma(z,c,fma(x,a,y*b));
      const d=Math.sqrt(Math.max(0,-2*dot+(a*a+c*c+b*b)+(x*x+z*z+y*y)));
      if (d<closest[j]) closest[j]=d;
      if (closest[j]>max) {max=closest[j]; index=j;}
    }
    for (let j=0;j<i;j++) {
      const [a,b,c]=pts[selected[j]];
      const code=i*n+j;
      dist[code]=Math.sqrt((x-a)**2+(y-b)**2+(z-c)**2);
      edges.push(code);
    }
  }
  edges.sort((a,b)=>dist[a]-dist[b]);
  const {h0,h1,loops}=rips(n,edges,i=>dist[i]);
  describe(out,"tda_pointcloud_h0",h0,1,Math.sqrt(3));
  describe(out,"tda_pointcloud_h1",h1,loops,Math.sqrt(3));
}

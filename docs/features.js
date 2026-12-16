"use strict";
// Match the screening rules for single-frame 8-bit exports used by the study.
function even(x) {
  const a=Math.floor(x);
  return x-a===.5 ? a+(a%2) : Math.round(x);
}
function mirror(i,n) {return i<0 ? -i : i>=n ? 2*n-2-i : i;}
function areaResize(a,w,h,width,height) {
  function weights(n,m) {
    const r=n/m;
    return Array.from({length:m},(_,i)=>{
      const start=i*r, end=(i+1)*r, pairs=[];
      for (let j=Math.floor(start);j<Math.min(n,Math.ceil(end));j++) {
        const f=Math.min(end,j+1)-Math.max(start,j);
        if (f>1e-3) pairs.push([j,Math.fround(f/r)]);
      }
      return pairs;
    });
  }
  const xs=weights(w,width), ys=weights(h,height);
  const mid=new Float32Array(width*h), out=new Uint8Array(width*height);
  for (let y=0;y<h;y++) for (let x=0;x<width;x++) {
    let s=0;
    for (const [j,v] of xs[x]) s=Math.fround(s+Math.fround(a[y*w+j]*v));
    mid[y*width+x]=s;
  }
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    let s=0;
    for (const [j,v] of ys[y]) s=Math.fround(s+Math.fround(mid[j*width+x]*v));
    out[y*width+x]=even(s);
  }
  return out;
}

function screen(a,w,h,width,height) {
  if (w<N || h<N) throw Error("Choose an original image at least 512 pixels wide and high.");
  let min=255, max=0, valid=0;
  const hist=new Int32Array(511);
  for (let i=0;i<a.length;i++) {
    const z=a[i];
    min=Math.min(min,z); max=Math.max(max,z);
    if (i>=w && i%w && z>22 && z<252) {
      hist[Math.abs(z-a[i-w]-a[i-1]+a[i-w-1])]++;
      valid++;
    }
  }
  if (max-min<32 || valid<.03*a.length) throw Error("Too little grayscale contrast. Try a clearer export.");
  const median=k=>{let s=0; for(let i=0;i<511;i++) if ((s+=hist[i])>k) return i;};
  if (median((valid-1)>>1)+median(valid>>1)>44) throw Error("High image noise. Choose a cleaner export.");
  const frame=new Uint8Array(SIZE), px=(N-width)>>1, py=(N-height)>>1;
  const b=w===N && h===N ? a : areaResize(a,w,h,width,height);
  for(let y=0;y<height;y++) frame.set(b.subarray(y*width,(y+1)*width),(y+py)*N+px);
  let total=0, squares=0, missing=0;
  const stride=N+1, area=new Int32Array(stride*stride);
  for(let y=0;y<N;y++) for(let x=0;x<N;x++){
    const i=y*N+x, k=(y+1)*stride+x+1;
    const lap=frame[y*N+mirror(x-1,N)]+frame[y*N+mirror(x+1,N)]+
      frame[mirror(y-1,N)*N+x]+frame[mirror(y+1,N)*N+x]-4*frame[i];
    total+=lap; squares+=lap*lap;
    area[k]=area[k-1]+area[k-stride]-area[k-stride-1]+Number(frame[i]>20);
  }
  if (squares/SIZE-(total/SIZE)**2 < 8) throw Error("Insufficient edge detail. Choose a sharper CT export.");
  for (let y=77;y<N-77;y++) for (let x=77;x<N-77;x++) {
    const k=(y-15)*stride+x-15, r=k+31*stride;
    if (frame[y*N+x]<5 && area[r+31]-area[r]-area[k+31]+area[k]>.7*961) missing++;
  }
  if (missing>.01*(N-154)**2) throw Error("Too many gaps in the image. Choose an intact whole slice.");
}

// Anti-aliased linear resize with reflected filter boundaries and edge padding.
function normalize(a,w,h) {
  const scale=N/Math.max(w,h), width=Math.max(1,even(w*scale)), height=Math.max(1,even(h*scale));
  screen(a,w,h,width,height);
  function blur(src, n, m, lines, stride, lineStride) {
    const sigma=(n/m-1)/2, r=Math.round(4*sigma);
    if (!r) return src;
    const kernel=Array.from({length:2*r+1},(_,i)=>Math.exp(-.5/(sigma*sigma)*(i-r)**2));
    const factor=sum(kernel);
    const out=new Float64Array(src.length);
    for(let line=0;line<lines;line++){
      const get=i=>src[line*lineStride+mirror(i,n)*stride];
      for(let j=0;j<n;j++){
        let s=get(j)*(kernel[r]/factor);
        for(let k=r;k>0;k--) s+=(get(j-k)+get(j+k))*(kernel[k+r]/factor);
        out[line*lineStride+j*stride]=s;
      }
    }
    return out;
  }
  let v=Float64Array.from(a,x=>x/255);
  if (w!==N || h!==N) {
    const t=blur(v,h,height,w,w,1);
    const u=blur(t,w,width,h,1,w);
    const padX=(N-width)>>1, padY=(N-height)>>1;
    v=new Float64Array(SIZE);
    for(let y=0;y<N;y++)for(let x=0;x<N;x++){
      const j=Math.max(0,Math.min(width-1,x-padX)), k=Math.max(0,Math.min(height-1,y-padY));
      const sx=(j+.5)*(w/width)-.5, sy=(k+.5)*(h/height)-.5;
      const x0=Math.floor(sx), y0=Math.floor(sy);
      const a=1-(sx-x0), b=1-(sy-y0), i=y0*w+x0;
      v[y*N+x]=u[i]*b*a+u[i+1]*b*(1-a)+u[i+w]*(1-b)*a+u[i+w+1]*(1-b)*(1-a);
    }
  }
  return {values:v,pixels:Uint8Array.from(v,x=>even(255*x))};
}

function glcm(pixels, levels, dx, dy) {
  const g=new Uint32Array(levels*levels);
  let total=0;
  for(let y=Math.max(0,-dy);y<N-Math.max(0,dy);y++) for(let x=Math.max(0,-dx);x<N-Math.max(0,dx);x++){
    const a=pixels[y*N+x],b=pixels[(y+dy)*N+x+dx];
    g[a*levels+b]++; g[b*levels+a]++; total+=2;
  }
  let contrast=0,dissimilarity=0,homogeneity=0, ASM=0,mean=0,second=0,cross=0;
  for(let i=0;i<g.length;i++) if(g[i]) {
    const a=Math.floor(i/levels),b=i%levels, p=g[i]/total, d=Math.abs(a-b);
    contrast+=p*d*d; dissimilarity+=p*d; homogeneity+=p/(1+d*d); ASM+=p*p;
    mean+=p*a; second+=p*a*a; cross+=p*a*b;
  }
  const variance=second-mean*mean;
  return {contrast,dissimilarity,homogeneity,ASM,energy:Math.sqrt(ASM),
          correlation:variance>1e-15?(cross-mean*mean)/variance:1};
}
function texture(values,pixels) {
  const q=Uint8Array.from(values,x=>Math.min(31,Math.floor(x*32)));
  const hist=new Int32Array(32),lbp=new Int32Array(10);
  const mean=sum(values)/SIZE;
  const out={texture_mean:mean,texture_std:Math.sqrt(values.reduce((s,x)=>s+(x-mean)**2,0)/SIZE)};
  const sorted=values.slice().sort();
  for (const k of [10,25,50,75,90]) {
    const j=(SIZE-1)*k/100,i=Math.floor(j);
    out["texture_p"+k]=sorted[i]+(sorted[Math.ceil(j)]-sorted[i])*(j-i);
  }
  const offset=[0,.70711,1,.70711,0,-.70711,-1,-.70711,0,.70711];
  for(let y=0;y<N;y++) for(let x=0;x<N;x++) {
    const i=y*N+x;
    hist[q[i]]++;
    let prev,ones=0,changes=0;
    for(let k=0;k<8;k++) {
      const a=y-offset[k], b=x+offset[k+2], y0=Math.floor(a),x0=Math.floor(b);
      const y1=Math.ceil(a),x1=Math.ceil(b),dy=a-y0,dx=b-x0;
      const at=(r,c)=>r<0||r>=N||c<0||c>=N ? 0 : pixels[r*N+c];
      const top=(1-dx)*at(y0,x0)+dx*at(y0,x1);
      const bottom=(1-dx)*at(y1,x0)+dx*at(y1,x1);
      const bit=(1-dy)*top+dy*bottom>=pixels[i];
      if (k && bit!==prev) changes++;
      prev=bit; ones+=Number(bit);
    }
    lbp[changes<=2?ones:9]++;
  }
  out.texture_entropy=entropy(hist);
  lbp.forEach((n,i)=>out["texture_lbp_"+i]=n/SIZE);
  const g=[[1,0],[1,1],[0,1],[-1,1],[3,0],[2,2],[0,3],[-2,2]].map(([x,y])=>glcm(q,32,x,y));
  for(const key of Object.keys(g[0])) {
    const m=g.reduce((s,r)=>s+r[key],0)/8;
    out["texture_glcm_"+key+"_mean"]=m;
    out["texture_glcm_"+key+"_std"]=Math.sqrt(g.reduce((s,r)=>s+(r[key]-m)**2,0)/8);
  }
  return out;
}

// Trace the outer boundary of each eight-connected foreground component.
function shape(pixels) {
  const seen=new Uint8Array(SIZE), queue=new Int32Array(SIZE);
  const dx=[1,1,0,-1,-1,-1,0,1],dy=[0,1,1,1,0,-1,-1,-1];
  const neighbor=(i,k)=>{
    const x=i%N+dx[k], y=(i>>9)+dy[k];
    return x<0||x>=N||y<0||y>=N ? -1 : y*N+x;
  };
  let best=[],area=0;
  for(let s=0;s<SIZE;s++) {
    if(seen[s]||pixels[s]<128) continue;
    let tail=1;
    queue[0]=s; seen[s]=1;
    for(let head=0;head<tail;head++) for(let k=0;k<8;k++){
      const j=neighbor(queue[head],k);
      if(j>=0 && pixels[j]>=128 && !seen[j]){seen[j]=1;queue[tail++]=j;}
    }
    if(tail<3) continue;
    let current=s, prev=4, first=-1, twice=0;
    const pts=[];
    for(let step=0;step<8*tail;step++){
      let j=-1,k=prev;
      for(let t=1;t<=8;t++) {
        k=(prev+t)%8;
        j=neighbor(current,k);
        if(j>=0 && pixels[j]>=128) break;
      }
      if(current===s && j===first) break;
      if(first<0)first=j;
      const x=current%N,y=current>>9;
      pts.push([x,y]); twice+=x*(j>>9)-y*(j%N);
      current=j;prev=(k+4)%8;
    }
    if(Math.abs(twice)/2>=area) {area=Math.abs(twice)/2; best=pts;}
  }
  if(!area)return [0,0,0,0,0];
  let perimeter=0,mx=0,my=0,xx=0,yy=0,xy=0;
  for(let j=0;j<best.length;j++){
    const [a,b]=best[j], [x,y]=best[(j+1)%best.length], f=a*y-x*b;
    perimeter+=Math.fround(Math.hypot(x-a,y-b));
    mx+=(a+x)*f/6; my+=(b+y)*f/6;
    xx+=(a*a+a*x+x*x)*f/12; yy+=(b*b+b*y+y*y)*f/12;
    xy+=(2*a*b+a*y+x*b+2*x*y)*f/24;
  }
  xx-=mx*mx/area; yy-=my*my/area; xy-=mx*my/area;
  const trace=xx+yy,gap=Math.hypot(xx-yy,2*xy);
  const ecc=Math.sqrt(Math.max(0,Math.min(1,2*gap/(trace+gap))));
  const cross=(o,a,b)=>(a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0]);
  function hullPart(sorted) {
    const part=[];
    for(const p of sorted){
      while(part.length>=2 && cross(part.at(-2),part.at(-1),p)<=0)part.pop();
      part.push(p);
    }
    return part.slice(0,-1);
  }
  best.sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
  const hull=hullPart(best).concat(hullPart(best.reverse()));
  const convex=Math.abs(hull.reduce((s,p,j)=>s+cross([0,0],p,hull[(j+1)%hull.length]),0))/2;
  return [perimeter,area,ecc,area/convex,perimeter**2/(4*Math.PI*area)];
}
function handcrafted(pixels) {
  const g=glcm(pixels,256,1,0);
  const mean=sum(pixels)/SIZE, sd=Math.sqrt(pixels.reduce((s,v)=>s+(v-mean)**2,0)/SIZE);
  return [...shape(pixels),g.contrast,g.energy,g.homogeneity,g.correlation,mean/255,sd/255];
}

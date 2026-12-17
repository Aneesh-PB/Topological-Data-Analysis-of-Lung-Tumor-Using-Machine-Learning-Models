"use strict";
importScripts("topology.js?v=2","features.js","inference.js?v=3");

const progress=(value,text)=>postMessage({type:"progress",value,text});

async function loadModels(){
  progress(1,"Downloading model data…");
  if (!self.DecompressionStream) throw Error("Use a current browser with gzip decompression support.");
  const [models,profiles]=await Promise.all(["models-v1.bin","profiles-v1.bin"].map(async file=>{
    const response=await fetch(file,{credentials:"omit",referrerPolicy:"no-referrer"});
    if (!response.ok) throw Error("Could not load the model data. Check your connection and try again.");
    const buffer=await new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    return unpack(buffer);
  }));
  models.profiles=profiles;
  return models;
}

self.onmessage=async ({data:{gray,width,height,required}})=>{
  try {
    const {values,pixels}=normalize(gray,width,height);
    postMessage({type:"preview",pixels});
    const data=await loadModels();
    const result=infer(data,values,pixels,progress,required);
    postMessage({type:"results",result});
  } catch (error) {
    postMessage({type:"error",message:error.message || "Cannot analyze the image."});
  }
};

"use strict";
// Read packed grayscale arrays from the Python verifier. Only probabilities leave this process.
const fs=require("node:fs"), path=require("node:path"), zlib=require("node:zlib"), vm=require("node:vm");
const docs=path.join(__dirname,"../docs");
for(const name of ["topology.js","features.js","inference.js"])
  vm.runInThisContext(fs.readFileSync(path.join(docs,name),"utf8"),{filename:name});
const bytes=zlib.gunzipSync(fs.readFileSync(path.join(docs,"models-v1.bin")));
const models=unpack(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length));
const profileBytes=zlib.gunzipSync(fs.readFileSync(path.join(docs,"profiles-v1.bin")));
models.profiles=unpack(profileBytes.buffer.slice(profileBytes.byteOffset,profileBytes.byteOffset+profileBytes.length));

function read(n) {
  const data=Buffer.alloc(n);
  let offset=0;
  while(offset<n) {
    const count=fs.readSync(0,data,offset,n-offset,null);
    if (!count) {
      if (!offset) return null;
      throw Error("Incomplete image");
    }
    offset+=count;
  }
  return data;
}
while(true) {
  const header=read(8);
  if (!header) break;
  const w=header.readUInt32LE(0),h=header.readUInt32LE(4);
  if(w*h>16000000) throw Error("Image too large");
  const {values,pixels}=normalize(read(w*h),w,h);
  console.log(JSON.stringify(infer(models,values,pixels)));
}

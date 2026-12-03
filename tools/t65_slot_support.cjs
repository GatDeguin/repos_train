"use strict";
function sha1(bytes){
 const len=bytes.length, size=Math.ceil((len+9)/64)*64, b=new Uint8Array(size);b.set(bytes);b[len]=128;
 const view=new DataView(b.buffer);view.setUint32(size-8,Math.floor(len*8/4294967296));view.setUint32(size-4,(len*8)>>>0);
 const w=new Uint32Array(80),rot=(x,n)=>(x<<n)|(x>>>(32-n));
 let h0=0x67452301,h1=0xefcdab89,h2=0x98badcfe,h3=0x10325476,h4=0xc3d2e1f0;
 for(let i=0;i<size;i+=64){for(let t=0;t<16;t++)w[t]=view.getUint32(i+4*t);for(let t=16;t<80;t++)w[t]=rot(w[t-3]^w[t-8]^w[t-14]^w[t-16],1);
 let a=h0,c=h2,d=h3,e=h4,bb=h1;
 for(let t=0;t<80;t++){let f,k;if(t<20){f=(bb&c)|(~bb&d);k=0x5a827999}else if(t<40){f=bb^c^d;k=0x6ed9eba1}else if(t<60){f=(bb&c)|(bb&d)|(c&d);k=0x8f1bbcdc}else{f=bb^c^d;k=0xca62c1d6}
 const z=(rot(a,5)+f+e+k+w[t])>>>0;e=d;d=c;c=rot(bb,30)>>>0;bb=a;a=z}
 h0=(h0+a)>>>0;h1=(h1+bb)>>>0;h2=(h2+c)>>>0;h3=(h3+d)>>>0;h4=(h4+e)>>>0}
 return [h0,h1,h2,h3,h4].map(x=>x.toString(16).padStart(8,"0")).join("");
}
function decodeNpy(b64, row){
 const alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
 const tbl=new Int16Array(128).fill(-1);for(let i=0;i<64;i++)tbl[alphabet.charCodeAt(i)]=i;
 const s=b64.replace(/\s/g,"");if(s.length%4)throw Error("base64 length");
 const n=s.length/4*3-(s.endsWith("==")?2:s.endsWith("=")?1:0);
 const b=new Uint8Array(n);let at=0;
 for(let i=0;i<s.length;i+=4){let v=0;for(let k=0;k<4;k++){let c=s.charCodeAt(i+k);const t=c===61?0:tbl[c];if(!(t>=0))throw Error("base64 alphabet");v=(v<<6)|t}if(at<n)b[at++]=(v>>>16)&255;if(at<n)b[at++]=(v>>>8)&255;if(at<n)b[at++]=v&255}
 if(b.length!==row[5])throw Error("size mismatch");
 if(b[0]!==0x93||String.fromCharCode(...b.slice(1,6))!=="NUMPY"||b[6]!==1||b[7]!==0)throw Error("not NPY1");
 const hlen=b[8]+256*b[9],header=String.fromCharCode(...b.slice(10,10+hlen));
 const m=header.match(/'shape':\s*\((\d+),\s*225\)/);if(!m||Number(m[1])!==row[4]||!/'descr':\s*'<f8'/.test(header)||!/'fortran_order':\s*False/.test(header))throw Error("layout");
 if(10+hlen+row[4]*225*8!==b.length)throw Error("payload");
 const prefix=Array.from("blob "+b.length+"\0",c=>c.charCodeAt(0));
 const all=new Uint8Array(prefix.length+b.length);all.set(prefix);all.set(b,prefix.length);
 if(sha1(all)!==row[6])throw Error("Git blob hash mismatch");
 const d=new DataView(b.buffer,10+hlen);const f=[];
 for(let i=0;i<row[4];i++){const points=[];for(let j=0;j<75;j++){const k=(i*225+3*j)*8;const p=[d.getFloat64(k,true),d.getFloat64(k+8,true),d.getFloat64(k+16,true)];if(!p.every(Number.isFinite))throw Error("nonfinite");points.push(p)}f.push(points)}
 return f;
}
function normalize(fr){
 const mask=fr.map(p=>p.some(v=>v!==0)), a=fr[11],b=fr[12],scale=Math.hypot(a[0]-b[0],a[1]-b[1]);
 const ok=mask[11]&&mask[12]&&scale>1e-5;
 return [33,54].map(w=>{
 const valid=Array.from({length:21},(_,j)=>ok&&mask[w]&&mask[w+j]);
 const x=valid.map((v,j)=>v?[Math.max(-8,Math.min(8,(fr[w+j][0]-(a[0]+b[0])/2)/scale)),Math.max(-8,Math.min(8,(fr[w+j][1]-(a[1]+b[1])/2)/scale))]:[0,0]);
 return {x,m:valid,good:valid.filter(Boolean).length>=5&&valid[0]};
 });
}
function edge(a,b){
 if(!a.good||!b.good)return null;
 const ix=a.m.map((v,i)=>v&&b.m[i]?i:-1).filter(i=>i>=0);
 if(ix.length<5||ix[0]!==0)return null;
 return ix;
}
function costs(a,b){
 if(!a.every(h=>h.good)||!b.every(h=>h.good))return null;
 const ix=Array.from({length:21},(_,i)=>i).filter(i=>a.every(h=>h.m[i])&&b.every(h=>h.m[i]));
 if(ix.length<5||ix[0]!==0)return null;
 const cost=(j,k)=>ix.reduce((s,i)=>s+(a[j].x[i][0]-b[k].x[i][0])**2+(a[j].x[i][1]-b[k].x[i][1])**2,0)/ix.length;
 const direct=cost(0,0)+cost(1,1),cross=cost(0,1)+cost(1,0);
 return {direct,cross,relativeGap:Math.abs(direct-cross)/Math.max(direct+cross,1e-12)};
}
function audit(frames){
 const z=frames.map(normalize);const r={frames:z.length,edges:Math.max(0,z.length-1),both_observed:0,any_compatible:0,without_common_support:0,cross_only:0,two_by_two_common_support:0,prefer_cross:0,prefer_direct:0,exact_tie:0,near_tie_5pct:0,one_to_one:0,one_to_two_or_two_to_one:0,two_to_two:0};
 const eps=1e-10;
 for(let t=1;t<z.length;t++){
 const a=z[t-1],b=z[t],na=a.filter(h=>h.good).length,nb=b.filter(h=>h.good).length;
 if(!na||!nb)continue;r.both_observed++;
 if(na===1&&nb===1)r.one_to_one++;else if(na===2&&nb===2)r.two_to_two++;else r.one_to_two_or_two_to_one++;
 const g=[[edge(a[0],b[0]),edge(a[0],b[1])],[edge(a[1],b[0]),edge(a[1],b[1])]];
 if(!g.flat().some(Boolean))r.without_common_support++;else{r.any_compatible++;if(!g[0][0]&&!g[1][1])r.cross_only++}
 const c=costs(a,b);
 if(c){r.two_by_two_common_support++;if(Math.abs(c.direct-c.cross)<=eps)r.exact_tie++;else if(c.cross<c.direct)r.prefer_cross++;else r.prefer_direct++;if(c.relativeGap<=.05)r.near_tie_5pct++;}
 }
 if(r.both_observed!==r.without_common_support+r.any_compatible||r.both_observed!==r.one_to_one+r.one_to_two_or_two_to_one+r.two_to_two||r.two_by_two_common_support!==r.prefer_cross+r.prefer_direct+r.exact_tie)throw Error("counts");
 return r;
}
function selftest(){
 if(sha1(new Uint8Array([97,98,99]))!=="a9993e364706816aba3e25717850c26c9cd0d89d")throw Error("sha");
 const f=(first,second)=>{let a=Array.from({length:75},()=>[0,0,0]);a[11]=[.25,.3,0];a[12]=[.75,.3,0];for(const [w,base,indices] of [[33,.3,first],[54,.7,second]])for(const i of indices)a[w+i]=[base+i*.001,.4+i*.001,0];return a};
 const full=Array.from({length:21},(_,i)=>i);
 const a=f([0,1,2,3,4],[]),b=f([0,5,6,7,8],[]),c=f([],full),d=f(full,full);
 const swapped=d.slice(0,33).concat(d.slice(54,75),d.slice(33,54));
 const r=audit([a,b]),s=audit([a,c]),q=audit([d,swapped]);
 if(r.both_observed!==1||r.without_common_support!==1||s.cross_only!==1||q.prefer_cross!==1)throw Error("fixture");
 return {checks:5,no_common_support:r.without_common_support,cross_only:s.cross_only,cross_preferred:q.prefer_cross};
}
module.exports={decodeNpy,audit,selftest};

import {MeshoptSimplifier as S} from 'meshoptimizer/simplifier';import fs from 'fs';await S.ready;
const f=(p,A)=>{const b=fs.readFileSync(p);return new A(b.buffer.slice(b.byteOffset,b.byteOffset+b.length))};
const P=f('l_p.raw',Float32Array),A=f('l_a.raw',Float32Array),K=f('l_k.raw',Uint8Array),I=f('l_i.raw',Uint32Array);
const run=(I,P,A,n,w,K,r,e,fl=[])=>S.simplifyWithAttributes(I,P,3,A,n,w,K,Math.floor(I.length*r/3)*3,e,fl)[0];
const w=[.25,.25,.25,.5,.5,.4,.5,.3,.3];
fs.writeFileSync('l_1.raw',run(I,P,A,9,w,K,.36,.02));fs.writeFileSync('l_2.raw',run(I,P,A,9,w,null,.07,.08));
const p=f('q_p.raw',Float32Array),a=f('q_a.raw',Float32Array),i=f('q_i.raw',Uint32Array),g=JSON.parse(fs.readFileSync('q_g.json'));
for(const[k,r,e]of[[1,.36,.004],[2,.1,.02]]){const o=[],t=[];let s=0;for(const[G,m,b,n]of g){const q=run(i.slice(b,b+n),p,a,6,[.15,.15,.15,.4,.4,.4],null,r,e,k===2?['Prune']:[]);t.push([G,m,s,q.length]);o.push(Buffer.from(q.buffer,q.byteOffset,q.byteLength));s+=q.length}fs.writeFileSync(`q_${k}.raw`,Buffer.concat(o));fs.writeFileSync(`q_g${k}.json`,JSON.stringify(t))}

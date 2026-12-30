// 누끼: 사진에서 눈에 띄는 물건을 찾는 모델(U2Netp)을 화면과 따로 돌린다. 사진은 이 기기 안에서만 쓴다
import * as ort from './ort.wasm.min.mjs';
ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('./',import.meta.url).href;
// 연산 파일은 압축해 두고 여기서 푼다(ort-wasm.bin = ort-wasm-simd-threaded.wasm 을 gzip 한 것)
const get=async n=>{const r=await fetch(new URL(n,import.meta.url));if(!r.ok)throw Error(n+' '+r.status);return r.arrayBuffer()};
const open=async b=>{const u=new Uint8Array(b,0,2);return u[0]==31&&u[1]==139?new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer():b};
const ready=(async()=>{const[w,m]=await Promise.all([get('ort-wasm.bin').then(open),get('u2netp.onnx')]);ort.env.wasm.wasmBinary=w;return ort.InferenceSession.create(new Uint8Array(m),{executionProviders:['wasm']})})();
ready.then(()=>postMessage({ready:1}),e=>postMessage({fail:String(e)}));
let line=Promise.resolve();
onmessage=e=>{line=line.then(async()=>{const{id,px}=e.data;try{const s=await ready,n=320*320,a=new Float32Array(3*n),M=[.485,.456,.406],V=[.229,.224,.225];for(let i=0;i<n;i++)for(let j=0;j<3;j++)a[j*n+i]=(px[4*i+j]/255-M[j])/V[j];const o=await s.run({[s.inputNames[0]]:new ort.Tensor('float32',a,[1,3,320,320])}),d=Float32Array.from(o[s.outputNames[0]].data);postMessage({id,d},[d.buffer])}catch(x){postMessage({id,err:String(x)})}})};

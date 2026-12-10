// One long-lived app-server and one ephemeral (in-memory) thread per physical episode.
// The installed exec SDK resumes from disk between runs, which is incompatible with
// --ephemeral. This transport uses the installed CLI's supported app-server protocol.
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';

const cli=fileURLToPath(new URL('../node_modules/@openai/codex/bin/codex.js',import.meta.url));
export function toml(v){
 if(Array.isArray(v))return '['+v.map(toml).join(',')+']';
 if(v&&typeof v==='object')return '{'+Object.entries(v).map(([k,x])=>JSON.stringify(k)+'='+toml(x)).join(',')+'}';
 return JSON.stringify(v);
}
export class SingleSession {
 constructor({config={},overrides=[],spawnProcess=spawn}={}){
  const args=[cli,'app-server','--stdio'];
  for(const line of [...Object.entries(config).map(([k,v])=>k+'='+toml(v)),...overrides])args.push('-c',line);
  this.child=spawnProcess(process.execPath,args,{windowsHide:true,stdio:['pipe','pipe','pipe']});
  this.pending=new Map();this.serial=0;this.threadId=null;this.started=false;this.closed=false;this.events=[];this.waiter=null;this.turnBusy=false;
  this.child.stderr.resume(); // Do not persist potentially sensitive server/provider text.
  this.reader=createInterface({input:this.child.stdout});
  this.reader.on('line',line=>{try{this.receive(JSON.parse(line));}catch{this.fail(Error('Malformed app-server protocol'));}});
  this.child.on('error',()=>this.fail(Error('App-server startup failed')));
  this.child.on('exit',()=>this.fail(Error('App-server exited; automatic session replacement forbidden')));
 }
 receive(message){
  if(message.id!==undefined&&message.method){
   // No approvals, filesystem tools, user input, or dynamically requested tools.
   this.send({id:message.id,error:{code:-32601,message:'Capability not registered for robot policy'}});return;
  }
  if(message.id!==undefined){
   const p=this.pending.get(message.id);if(!p)return;
   this.pending.delete(message.id);clearTimeout(p.timer);
   if(message.error)p.reject(Error('App-server RPC rejected: '+message.error.code));else p.resolve(message.result);return;
  }
  if(this.waiter){const w=this.waiter;this.waiter=null;w.resolve(message);}else this.events.push(message);
 }
 fail(error){
  this.error=error;for(const p of this.pending.values()){clearTimeout(p.timer);p.reject(error);}this.pending.clear();
  if(this.waiter){this.waiter.reject(error);this.waiter=null;}
 }
 send(message){if(this.closed||this.error)throw this.error??Error('Session closed');this.child.stdin.write(JSON.stringify(message)+'\n');}
 request(method,params){
  if(this.error||this.closed)return Promise.reject(this.error??Error('Session closed'));
  const id=++this.serial;
  return new Promise((resolve,reject)=>{
   const timer=setTimeout(()=>{this.pending.delete(id);const e=Error('Unresolved app-server request; do not retry turn/start');this.fail(e);reject(e);},60000);
   this.pending.set(id,{resolve,reject,timer});try{this.send({id,method,params});}catch(e){clearTimeout(timer);this.pending.delete(id);reject(e);}
  });
 }
 async start({model,effort,cwd,baseInstructions,developerInstructions}){
  if(this.started)throw Error('A physical episode cannot create a second thread');this.started=true;
  await this.request('initialize',{clientInfo:{name:'univtac_harness_v3',version:'3.0.0'},capabilities:{experimentalApi:true}});
  this.send({method:'initialized'});
  const result=await this.request('thread/start',{model,cwd,approvalPolicy:'never',sandbox:'read-only',ephemeral:true,
   baseInstructions,developerInstructions,
   config:{model_reasoning_effort:effort,project_doc_max_bytes:0}});
  if(!result.thread?.id||result.thread.ephemeral!==true||result.thread.path)throw Error('Expected one in-memory thread without rollout path');
  this.threadId=result.thread.id;this.model=model;this.effort=effort;return this.threadId;
 }
 async next(){if(this.error)throw this.error;if(this.events.length)return this.events.shift();return new Promise((resolve,reject)=>{this.waiter={resolve,reject};});}
 async turn(text,{signal,onEvent=async()=>{}}={}){
  if(!this.threadId||this.turnBusy)throw Error('Serial turns require the original thread');
  if(signal?.aborted)throw Error('Episode stopped');this.turnBusy=true;let turnId=null;
  const interrupt=()=>{if(turnId&&!this.error)this.request('turn/interrupt',{threadId:this.threadId,turnId}).catch(()=>{});};
  signal?.addEventListener('abort',interrupt,{once:true});
  try{
   const result=await this.request('turn/start',{threadId:this.threadId,input:[{type:'text',text}],model:this.model,effort:this.effort});
   turnId=result.turn?.id;if(!turnId)throw Error('Missing original turn identity');if(signal?.aborted)interrupt();
   while(true){
    const event=await this.next();
    if(event.params?.threadId&&event.params.threadId!==this.threadId)throw Error('Cross-thread event');
    await onEvent(event);
    if(event.method==='turn/completed'&&event.params?.turn?.id===turnId)return event.params.turn;
   }
  }finally{signal?.removeEventListener('abort',interrupt);this.turnBusy=false;}
 }
 async close(){
  if(this.closed)return;this.closed=true;this.reader.close();this.child.stdin.end();
  if(this.child.exitCode===null)await new Promise(resolve=>{
   const timer=setTimeout(()=>{this.child.kill();resolve();},3000);this.child.once('exit',()=>{clearTimeout(timer);resolve();});
  });
  this.fail(Error('Session closed'));
 }
}

import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const cli=fileURLToPath(new URL('../node_modules/@openai/codex/bin/codex.js',import.meta.url));
function toml(value){
  if(Array.isArray(value))return '['+value.map(toml).join(',')+']';
  if(value&&typeof value==='object')return '{'+Object.entries(value).map(([k,v])=>JSON.stringify(k)+'='+toml(v)).join(',')+'}';
  return JSON.stringify(value);
}
export function isolatedServer(server=null){
  const result=spawnSync(process.execPath,[cli,'mcp','list','--json'],{encoding:'utf8',windowsHide:true});
  if(result.status!==0)throw new Error(result.stderr);
  const disabled=Object.fromEntries(JSON.parse(result.stdout).map(s=>[s.name,{command:process.execPath,args:[],enabled:false}]));
  return ['mcp_servers='+toml({...disabled,friction:server?{...server,enabled:true}:
    {command:process.execPath,args:[],enabled:false}})];
}

// Per-process transport choice; keeps the installed native ChatGPT endpoint and
// authentication. Does not edit the user's Codex configuration or credentials.
export function nativeHttpsProvider(){
  return {model_provider:'univtac_openai_https',model_providers:{univtac_openai_https:{
    name:'UniVTAC native OpenAI HTTPS',base_url:'https://chatgpt.com/backend-api/codex',
    wire_api:'responses',requires_openai_auth:true,supports_websockets:false}}};
}

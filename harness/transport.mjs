import {spawn} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';

export function invokeMailbox(caseDir, request, timeout, python, host) {
  return new Promise((resolve, reject) => {
    const mailbox = fileURLToPath(new URL('./mailbox.py', import.meta.url));
    let executable = python;
    let args = [mailbox, caseDir, '--timeout', String(timeout)];
    if (host) {
      if (!/^[a-zA-Z0-9][a-zA-Z0-9_.@-]*$/.test(host) || !caseDir.startsWith('/'))
        throw Error('SSH requires a host alias and an absolute simulator case path');
      const quote = s => "'" + s.replaceAll("'", "'\\''") + "'";
      // Send the checked-out mailbox implementation without installing it remotely.
      args = ['-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '--', host,
        [python, '-c', readFileSync(mailbox, 'utf8'), caseDir, '--timeout', String(timeout)].map(quote).join(' ')];
      executable = 'ssh';
    }
    const child = spawn(executable, args, {windowsHide:true, stdio:['pipe','pipe','inherit']});
    const chunks = [];
    child.on("error", reject);
    child.stdout.on("data", chunk => chunks.push(chunk));
    child.on("close", code => {
      if (code !== 0) return reject(Error("Native mailbox did not return a verified receipt"));
      try { resolve(JSON.parse(Buffer.concat(chunks).toString())); } catch (e) { reject(e); }
    });
    child.stdin.on("error", reject);
    child.stdin.end(JSON.stringify(request));
  });
}

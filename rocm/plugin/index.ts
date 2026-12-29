import { execFile } from 'node:child_process';
import { readFileSync, realpathSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import type { ExtensionAPI, ExtensionContext } from '@oh-my-pi/pi-coding-agent';
import { lookup } from '@oh-my-pi/pi-coding-agent/config/registry';
import { isSettingsInitialized } from '@oh-my-pi/pi-coding-agent/config/settings';

const endpoint = 'http://127.0.0.1:8791/v1/spotlight';
const model = 'rocm-sunbeam-medium-4bit';
const root = dirname(realpathSync(import.meta.dir));

const keyFile = join(process.env.LOCALAPPDATA!, 'omp-spotlight-rocm', '8791.key');

async function state(warm: boolean) {
    let response: Response;
    try {
        response = await fetch(endpoint, {
            headers: warm && process.env.STENCIL_API_KEY?.startsWith('local-rocm-')
                ? { 'X-Local-Spotlight': 'warm', Authorization: 'Bearer ' + process.env.STENCIL_API_KEY } : {},
            signal: AbortSignal.timeout(warm ? 15000 : 2000),
            redirect: 'error',
        });
    } catch (e) {
        if ((e as NodeJS.ErrnoException).code === 'ConnectionRefused' ||
            (e as NodeJS.ErrnoException).code === 'ECONNREFUSED') return 'absent';
        throw e;
    }
    await response.body?.cancel();
    if (response.headers.get('x-model') !== model) throw new Error('Another service owns port 8791');
    if (response.status === 204) return 'ready';
    if (response.status === 503) return 'loading';
    throw new Error('Unexpected Spotlight response: ' + response.status);
}

async function ensure() {
    const current = await state(true);
    if (current === 'ready') return;
    if (current === 'absent') {
        // A native Windows process must outlive the launching SSH/terminal job.
        const shell = join(process.env.SystemRoot!, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
        await promisify(execFile)(shell, ['-NoProfile', '-NonInteractive', '-Command',
            "$ErrorActionPreference='Stop'; $r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CurrentDirectory=$PWD.Path;CommandLine=([string][char]34+(Join-Path $PWD.Path '.venv\\Scripts\\pythonw.exe')+[char]34+' -B server.py --log')}; exit $r.ReturnValue"],
            { cwd: root, windowsHide: true, timeout: 15000 });
    }
    const end = Date.now() + 60000;
    while (Date.now() < end) {
        await Bun.sleep(250);
        if (await state(false) === 'ready') return;
    }
    throw new Error('Spotlight startup timed out. Check ' + join(root, 'server.log'));
}

export default function spotlight(pi: ExtensionAPI) {
    if (process.platform !== 'win32' || !isSettingsInitialized()) return;
    const settings = pi.pi.settings;
    let pending: Promise<void> | undefined;
    let issued: string | undefined;
    function release() {
        if (issued && process.env.STENCIL_API_KEY === issued) delete process.env.STENCIL_API_KEY;
        issued = undefined;
    }
    function authorize() {
        // 19.8.16 uses this variable for custom Spotlight URLs too. Never
        // replace a configured account or write an API key to global settings.
        const current = process.env.STENCIL_API_KEY;
        if (current && current !== issued && !current.startsWith('local-rocm-')) {
            throw new Error('An existing Stencil API key is set. The ROCm plugin will not replace it.');
        }
        const key = readFileSync(keyFile, 'ascii').trim();
        if (!/^local-rocm-[A-Za-z0-9_-]{43}$/.test(key)) throw new Error('Invalid local Spotlight service key');
        issued = key;
        process.env.STENCIL_API_KEY = key;
    }
    function start(ctx: ExtensionContext) {
        if (lookup('spotlight.experiment.enabled')?.get(settings) !== true ||
            lookup('spotlight.url')?.get(settings) !== endpoint ||
            (process.env.STENCIL_SPOTLIGHT_URL && process.env.STENCIL_SPOTLIGHT_URL !== endpoint)) {
            release();
            return;
        }
        pending ??= ensure().then(async () => {
            const first = !issued;
            authorize();
            if (first) await state(true);
            if (ctx.hasUI) ctx.ui.setStatus('local-spotlight', 'Spotlight · ROCm 4-bit');
        }).catch(error => {
            if (ctx.hasUI) ctx.ui.notify(String(error), 'error');
            else console.error('Spotlight ROCm:', error);
        }).finally(() => { pending = undefined; });
        return pending;
    }
    pi.on('session_shutdown', release);
    pi.on('session_start', (_event, ctx) => start(ctx));
    pi.on('turn_start', (_event, ctx) => { void start(ctx); });
}

import { execFile } from 'node:child_process';
import { existsSync, readFileSync, realpathSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { promisify } from 'node:util';
import type { ExtensionAPI, ExtensionContext } from '@oh-my-pi/pi-coding-agent';
import { orderedSettings } from '@oh-my-pi/pi-coding-agent/config/all-settings';
import { lookup, register } from '@oh-my-pi/pi-coding-agent/config/registry';
import { isSettingsInitialized } from '@oh-my-pi/pi-coding-agent/config/settings';

const origin = 'http://127.0.0.1:8791';
const endpoint = `${origin}/v1/spotlight`;
const command = 'local-spotlight-ranking';
const sessionUrl = Symbol.for('omp-local-spotlight.session-url');
const root = dirname(realpathSync(import.meta.dir));
function selectBackend() {
    const requested = process.env.OMP_SPOTLIGHT_BACKEND;
    if (requested !== undefined) {
        if (requested !== 'rocm' && requested !== 'cuda') throw new TypeError('OMP_SPOTLIGHT_BACKEND must be rocm or cuda');
        return requested;
    }
    const system = process.env.SystemRoot;
    const hip = join(root, '.venv', 'Lib', 'site-packages', '_rocm_sdk_core', 'bin', 'amdhip64_7.dll');
    return system && !existsSync(hip) && existsSync(join(system, 'System32', 'nvcuda.dll')) ? 'cuda' : 'rocm';
}

const backend = selectBackend();
const deviceLabel = backend === 'cuda' ? 'NVIDIA CUDA' : 'AMD ROCm';
const defaultModel = `${backend}-sunbeam-medium-4bit`;
const levels = ['low', 'medium', 'high'];
const options = levels.map(level => ({
    value: `${backend}-sunbeam-${level}-4bit`, label: `Sunbeam 1 Tiny ${level}`,
    description: `${deviceLabel}, 4-bit. Noncommercial use only (CC BY-NC-SA 4.0)`,
}));
const models = options.map(option => option.value);
const actions = ['on', 'off', 'status', ...models, ...levels.map(level => `mlx-sunbeam-${level}-4bit`)];
const localKey = new RegExp(`^local-${backend}-[A-Za-z0-9_-]{43}$`);

type Config = { readonly model: string; readonly preferred: string };
function canonical(value: string) {
    const id = value.replace(/^(?:mlx|rocm|cuda)-/, `${backend}-`);
    return models.includes(id) ? id : undefined;
}

function toolSetting(spec: Parameters<typeof register>[0]) {
    const setting = lookup(spec.id) ?? register(spec);
    const panel = orderedSettings();
    // OMP 19.8 caches the panel separately from the registry, including across reloads.
    if (Array.isArray(panel) && !panel.includes(setting)) panel.push(setting);
    return setting;
}

function serviceKey() {
    const dir = process.env.LOCALAPPDATA;
    if (!dir) throw new TypeError('LOCALAPPDATA is not set');
    const key = readFileSync(join(dir, `omp-spotlight-${backend}`, '8791.key'), 'ascii').trim();
    if (!localKey.test(key)) throw new TypeError('Invalid local Spotlight service key');
    return key;
}

async function state(key?: string) {
    // Bun fetch honors HTTP_PROXY even for loopback. Exclude the local service for OMP's client too.
    const bypass = process.env.NO_PROXY ?? process.env.no_proxy ?? '';
    if (!bypass.split(',').includes('127.0.0.1')) process.env.NO_PROXY = [bypass, '127.0.0.1'].filter(Boolean).join(',');
    let response: Response;
    try {
        response = await fetch(endpoint, {
            headers: key ? { 'X-Local-Spotlight': 'warm', Authorization: `Bearer ${key}` } : {},
            // Windows can take just over two seconds to report a refused loopback connection.
            signal: AbortSignal.timeout(key ? 15000 : 4000), redirect: 'error',
        });
    } catch (error) {
        if (error instanceof Error && 'code' in error &&
            (error.code === 'ConnectionRefused' || error.code === 'ECONNREFUSED')) return undefined;
        throw error;
    }
    await response.body?.cancel();
    const model = response.headers.get('x-model');
    if (!model || !models.includes(model)) throw new TypeError(`Port 8791 is not serving ${deviceLabel}. Stop the other server before switching backends.`);
    if (response.status !== 204 && response.status !== 503) throw new TypeError(`Unexpected Spotlight response: ${response.status}`);
    return { ready: response.status === 204, model, servedBy: response.headers.get('x-served-by'),
        preferred: decodeURIComponent(response.headers.get('x-preferred') ?? '') };
}

async function control(key: string, config?: Config) {
    const response = await fetch(`${origin}/${config ? 'configure' : 'shutdown'}`, {
        method: 'POST', headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
        body: JSON.stringify(config ?? {}), signal: AbortSignal.timeout(config ? 65000 : 5000), redirect: 'error',
    });
    if (response.status !== 204) {
        const data: unknown = await response.json();
        throw new TypeError(data && typeof data === 'object' && 'message' in data && typeof data.message === 'string'
            ? data.message : `Spotlight control failed: ${response.status}`);
    }
}

async function ensure() {
    const current = await state();
    if (current?.ready) return current;
    if (!current) {
        // A native Windows process must outlive the launching SSH/terminal job.
        if (!process.env.SystemRoot) throw new TypeError('SystemRoot is not set');
        const shell = join(process.env.SystemRoot, 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe');
        await promisify(execFile)(shell, ['-NoProfile', '-NonInteractive', '-Command',
            `$ErrorActionPreference='Stop'; $r=Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CurrentDirectory=$PWD.Path;CommandLine=([string][char]34+(Join-Path $PWD.Path '.venv\\Scripts\\pythonw.exe')+[char]34+' -B server.py --log --backend ${backend}')}; exit $r.ReturnValue`],
            { cwd: root, windowsHide: true, timeout: 15000 });
    }
    const end = Date.now() + 60000;
    while (Date.now() < end) {
        await Bun.sleep(250);
        const server = await state();
        if (server?.ready) return server;
    }
    throw new RangeError('Spotlight startup timed out. Check ' + join(root, 'server.log'));
}

export default function spotlight(pi: ExtensionAPI) {
    if (process.platform !== 'win32' || !isSettingsInitialized()) return;
    const settings = pi.pi.settings;
    const url = lookup('spotlight.url');
    const experiment = lookup('spotlight.experiment.enabled');
    if (!url || !experiment) throw new TypeError('Missing OMP Spotlight settings');
    const enabled = toolSetting({
        id: `${command}.enabled`, type: 'boolean', default: url.get(settings) === endpoint && experiment.get(settings) === true,
        ui: { tab: 'tools', label: 'Local Spotlight Ranking',
            description: `Rank tool output with Sunbeam on ${deviceLabel}. All sessions share one server. Turning this off does not disable the Spotlight Experiment in OMP.` },
    });
    const preferred = toolSetting({
        id: `${command}.preferredUrl`, type: 'string', default: '',
        ui: { tab: 'tools', label: 'Local Spotlight Ranking: Preferred Server',
            description: 'Address of a faster server, such as 192.168.1.20. If unavailable, rank on this PC. Plain HTTP sends tool output unencrypted; use only on trusted networks. Empty uses this PC.' },
    });
    const model = toolSetting({
        id: `${command}.model`, type: 'string', default: defaultModel,
        ui: { tab: 'tools', label: 'Local Spotlight Ranking: Model', options,
            description: 'Select the Sunbeam effort level on this PC.' },
    });
    const choice = () => ({ model: canonical(String(model.get(settings))) ?? defaultModel,
        preferred: String(preferred.get(settings) ?? '').trim() });
    const isOn = () => enabled.get(settings) === true;
    // OMP captures the URL before session_start. Reloading the extension cannot replace that client.
    if (!Reflect.has(globalThis, sessionUrl)) Reflect.set(globalThis, sessionUrl, url.get(settings));
    const initialExperiment = process.env.PI_SPOTLIGHT_EXPERIMENT;
    const restoreExperiment = () => {
        if (initialExperiment === undefined) delete process.env.PI_SPOTLIGHT_EXPERIMENT;
        else process.env.PI_SPOTLIGHT_EXPERIMENT = initialExperiment;
    };
    const release = () => {
        if (localKey.test(process.env.STENCIL_API_KEY ?? '')) delete process.env.STENCIL_API_KEY;
    };
    let waiting = false;
    let lastOn = isOn();
    let pending: string | undefined;
    let revision = 0;
    let failedRevision = 0;
    let queue = Promise.resolve();
    let unlisten: (() => void)[] = [];
    const route = (on: boolean, persist: boolean) => {
        const target = on ? endpoint : url.default;
        if (!on || Reflect.get(globalThis, sessionUrl) !== endpoint) release();
        if (on && process.env.STENCIL_API_KEY && !localKey.test(process.env.STENCIL_API_KEY)) {
            if (Reflect.get(globalThis, sessionUrl) === endpoint) process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
            throw new TypeError('An existing Stencil API key is set. The local plugin will not replace it.');
        }
        if (persist) url.set(settings, target);
        if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = '1';
        else restoreExperiment();
        waiting = experiment.get(settings) === true && (Reflect.get(globalThis, sessionUrl) !== url.get(settings) ||
            (on && (url.get(settings) !== endpoint || (process.env.STENCIL_SPOTLIGHT_URL ?? endpoint) !== endpoint)) ||
            (!on && url.get(settings) === endpoint));
        if (waiting) {
            release();
            process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
        }
        return on ? 'local' : waiting || experiment.get(settings) === true ? 'stencil' : 'off';
    };
    // Arm the experiment before OMP builds its session. Report credential conflicts via the session UI.
    if (lastOn && (!process.env.STENCIL_API_KEY || localKey.test(process.env.STENCIL_API_KEY))) {
        route(true, url.layered(settings) !== endpoint);
    } else if (url.get(settings) !== endpoint || !lastOn) release();
    else process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
    const apply = (ctx: ExtensionContext, explicit = false) => {
        const on = isOn();
        const config = choice();
        const request = JSON.stringify(on ? config : null);
        if (!explicit && pending === request) return queue;
        const changed = lastOn !== on;
        lastOn = on;
        const mine = ++revision;
        const show = (detail: string) => ctx.hasUI && ctx.ui.setStatus('local-spotlight', `spotlight-ranking: ${detail}`);
        const fail = (error: Error) => {
            if (mine !== revision) return;
            failedRevision = mine;
            show('failed');
            if (ctx.hasUI) ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, 'error');
            else console.error(`Spotlight ${deviceLabel}:`, error);
        };
        let mode: string;
        try {
            mode = route(on, changed || explicit);
        } catch (error) {
            if (!(error instanceof Error)) throw error;
            fail(error);
            return Promise.resolve();
        }
        if (ctx.hasUI && (changed || explicit) && mode === 'stencil') {
            ctx.ui.notify('Stencil ranking sends tool output, your task and commands to Stencil Cloud.', 'warning');
        }
        if (ctx.hasUI && waiting && (changed || explicit || mine === 1)) {
            ctx.ui.notify('Restart omp to use this ranking. Until then this session ranks nothing. Check STENCIL_SPOTLIGHT_URL if the route is overridden.', 'info');
        }
        const label = waiting ? `${mode} (from next session)` : mode;
        if (!on) show(label);
        pending = request;
        queue = queue.then(async () => {
            if (mine !== revision) return;
            if (!on) {
                if ((changed || explicit) && await state()) await control(serviceKey());
                return;
            }
            const server = await ensure();
            if (mine !== revision) return;
            const key = serviceKey();
            if (server.model !== config.model || server.preferred !== config.preferred) await control(key, config);
            if (mine !== revision) return;
            const warm = await state(key);
            if (mine !== revision) return;
            if (!warm?.ready) throw new TypeError('Spotlight server is not ready');
            if (!waiting && url.get(settings) === endpoint && (!process.env.STENCIL_API_KEY || localKey.test(process.env.STENCIL_API_KEY))) {
                process.env.STENCIL_API_KEY = key;
            }
            show(warm.servedBy ? `${label} via ${warm.servedBy}` : label);
        }).catch(fail).finally(() => { if (mine === revision) pending = undefined; });
        return queue;
    };
    function stopListening() {
        for (const stop of unlisten) stop();
        unlisten = [];
    }
    pi.on('session_start', (_event, ctx) => {
        stopListening();
        if (ctx.hasUI) unlisten = [enabled, model, preferred].map(setting => setting.listen(settings, () => apply(ctx)));
        return apply(ctx);
    });
    pi.on('session_shutdown', () => { revision++; pending = undefined; stopListening(); release(); restoreExperiment(); });
    pi.on('turn_start', (_event, ctx) => { void apply(ctx); });
    pi.registerCommand(command, {
        description: 'Rank tool output with your chosen model: on, off, status or a model name',
        getArgumentCompletions: prefix => actions.filter(value => value.startsWith(prefix)).map(value => ({ value, label: value })),
        handler: async (args, ctx) => {
            const action = args.trim().toLowerCase() || 'status';
            const selected = actions.includes(action) ? canonical(action) : undefined;
            if (action === 'on' || action === 'off' || selected) {
                if (selected) model.set(settings, selected);
                else enabled.set(settings, action === 'on');
                const result = apply(ctx, !selected);
                const requested = revision;
                await result;
                if (requested !== revision || requested === failedRevision) return;
                ctx.ui.notify(`Local Spotlight Ranking ${isOn() ? 'on' : 'off'} with ${choice().model}.`, 'info');
            } else if (action === 'status') {
                const config = choice();
                try {
                    const server = await state();
                    const actual = server ? `${server.ready ? 'ready' : 'loading'} (${server.model}; preferred: ${server.preferred || 'none'})${server.servedBy ? ` via ${server.servedBy}` : ''}` : 'not running';
                    ctx.ui.notify(`Local Spotlight Ranking is ${isOn() ? 'on' : 'off'}${waiting ? ' (from next session)' : ''} with ${config.model}; preferred: ${config.preferred || 'none'}; server ${actual}.`, 'info');
                } catch (error) {
                    if (!(error instanceof Error)) throw error;
                    ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, 'error');
                }
            } else ctx.ui.notify(`Usage: /${command} on|off|status|MODEL, where MODEL is ${models.join(', ')}`, 'warning');
        },
    });
}

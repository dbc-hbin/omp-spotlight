import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import type { ExtensionAPI, ExtensionContext } from '@oh-my-pi/pi-coding-agent';
import { orderedSettings } from '@oh-my-pi/pi-coding-agent/config/all-settings';
import { lookup, register } from '@oh-my-pi/pi-coding-agent/config/registry';
import { isSettingsInitialized } from '@oh-my-pi/pi-coding-agent/config/settings';
import {
    backend, control, defaultModel, deviceLabel, endpoint, ensure, levels, localKey, models,
    root, scoreRecall, serviceKey, state,
} from './service';

const command = 'local-spotlight-ranking';
const sessionUrl = Symbol.for('omp-local-spotlight.session-url');
const options = levels.map(level => ({
    value: `${backend}-sunbeam-${level}-4bit`, label: `Sunbeam 1 Tiny ${level}`,
    description: `${deviceLabel}, 4-bit. Noncommercial use only (CC BY-NC-SA 4.0)`,
}));
const actions = ['on', 'off', 'status', ...models, ...levels.map(level => `mlx-sunbeam-${level}-4bit`)];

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

export default async function spotlight(pi: ExtensionAPI) {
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
    const selectedModel = () => canonical(String(model.get(settings))) ?? defaultModel;
    const choice = () => ({ model: selectedModel(),
        preferred: String(preferred.get(settings) ?? '').trim() });
    const isOn = () => enabled.get(settings) === true;
    // OMP captures the URL before session_start. Reloading the extension cannot replace that client.
    if (!Reflect.has(globalThis, sessionUrl)) Reflect.set(globalThis, sessionUrl, url.get(settings));
    const capturedUrl = Reflect.get(globalThis, sessionUrl);
    const initialExperiment = process.env.PI_SPOTLIGHT_EXPERIMENT;
    const restoreExperiment = () => {
        if (initialExperiment === undefined) delete process.env.PI_SPOTLIGHT_EXPERIMENT;
        else process.env.PI_SPOTLIGHT_EXPERIMENT = initialExperiment;
    };
    const hasLocalKey = () => localKey.test(process.env.STENCIL_API_KEY ?? '');
    const conflict = () => !!process.env.STENCIL_API_KEY && !hasLocalKey();
    const release = () => { if (hasLocalKey()) delete process.env.STENCIL_API_KEY; };
    let waiting = false;
    let lastOn = isOn();
    let pending: string | undefined;
    let revision = 0;
    let failedRevision = 0;
    const recallPath = join(root, 'recall', 'index.ts');
    if (existsSync(recallPath)) {
        const { registerRecall }: typeof import('../../recall/index') = await import(pathToFileURL(recallPath).href);
        registerRecall(pi, {
            active: () => isOn() && !waiting && revision !== failedRevision && selectedModel() === defaultModel &&
                url.get(settings) === endpoint && hasLocalKey(),
            score: scoreRecall,
        });
    }
    let queue = Promise.resolve();
    let unlisten: (() => void)[] = [];
    const route = (on: boolean, persist: boolean) => {
        if (!on || capturedUrl !== endpoint) release();
        if (on && conflict()) {
            if (capturedUrl === endpoint) process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
            throw new TypeError('An existing Stencil API key is set. The local plugin will not replace it.');
        }
        if (persist) url.set(settings, on ? endpoint : url.default);
        if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = '1';
        else restoreExperiment();
        const current = url.get(settings);
        const experimentOn = experiment.get(settings) === true;
        waiting = experimentOn && (capturedUrl !== current || on !== (current === endpoint) ||
            (on && (process.env.STENCIL_SPOTLIGHT_URL ?? endpoint) !== endpoint));
        if (waiting) {
            release();
            process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
        }
        return on ? 'local' : experimentOn ? 'stencil' : 'off';
    };
    // Arm the experiment before OMP builds its session. Report credential conflicts via the session UI.
    if (lastOn && !conflict()) route(true, url.layered(settings) !== endpoint);
    else if (url.get(settings) !== endpoint || !lastOn) release();
    else process.env.PI_SPOTLIGHT_EXPERIMENT = '0';
    const apply = (ctx: ExtensionContext, explicit = false) => {
        const on = isOn();
        const config = choice();
        const request = JSON.stringify(on ? config : null);
        if (!explicit && pending === request) return queue;
        const persist = lastOn !== on || explicit;
        lastOn = on;
        const mine = ++revision;
        const show = (detail: string) => ctx.hasUI && ctx.ui.setStatus('local-spotlight', `spotlight-ranking: ${detail}`);
        const fail = (error: Error) => {
            if (mine !== revision) return;
            pending = undefined;
            failedRevision = mine;
            show('failed');
            if (ctx.hasUI) ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, 'error');
            else console.error(`Spotlight ${deviceLabel}:`, error);
        };
        let mode: string;
        try {
            mode = route(on, persist);
        } catch (error) {
            if (!(error instanceof Error)) throw error;
            fail(error);
            return Promise.resolve();
        }
        if (ctx.hasUI && persist && mode === 'stencil') {
            ctx.ui.notify('Stencil ranking sends tool output, your task and commands to Stencil Cloud.', 'warning');
        }
        if (ctx.hasUI && waiting && (persist || mine === 1)) {
            ctx.ui.notify('Restart omp to use this ranking. Until then this session ranks nothing. Check STENCIL_SPOTLIGHT_URL if the route is overridden.', 'info');
        }
        const label = waiting ? `${mode} (from next session)` : mode;
        if (!on) show(label);
        pending = request;
        queue = queue.then(async () => {
            if (mine !== revision) return;
            if (!on) {
                if (persist && await state() && mine === revision) await control(serviceKey());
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
            if (!waiting && url.get(settings) === endpoint && !conflict()) process.env.STENCIL_API_KEY = key;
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
    pi.on('turn_start', (_event, ctx) => { if (lastOn || isOn()) void apply(ctx); });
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
                ctx.ui.notify(`Local Spotlight Ranking ${isOn() ? 'on' : 'off'} with ${selectedModel()}.`, 'info');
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

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { orderedSettings } from "@oh-my-pi/pi-coding-agent/config/all-settings";
import { lookup, register } from "@oh-my-pi/pi-coding-agent/config/registry";
import { isSettingsInitialized } from "@oh-my-pi/pi-coding-agent/config/settings";
import { registerMacOutput } from "./recall/output";

const LOCAL_ORIGIN = "http://127.0.0.1:8791";
const ENDPOINT = `${LOCAL_ORIGIN}/v1/spotlight`;
const STATUS = "local-spotlight";
const SESSION_URL = Symbol.for("omp-local-spotlight.session-url");
/** Loading can stall answers for a while; longer silence means no server is there. */
const SILENCE_MS = 60_000;
const READY_TIMEOUT_MS = 30 * 60_000;
const PYTHON = path.join(import.meta.dir, ".venv", "bin", "python");
const LOG = path.join(os.homedir(), ".omp", "agent", "local-spotlight.log");
const COMMAND = "local-spotlight-ranking";
const DEFAULT_MODEL = "mlx-sunbeam-medium-4bit";
const modelOptions = ["low", "medium", "high"].map(level => ({
	value: `mlx-sunbeam-${level}-4bit`,
	label: `Sunbeam 1 Tiny ${level} (MLX, 4-bit)`,
	description: `Noncommercial use only (CC BY-NC-SA 4.0); ${level === "medium" ? "1.21 GB prebuilt pack or " : ""}5.3 GB source checkpoint`,
}));

const models = modelOptions.map(option => option.value);
const actions = ["on", "off", "status", ...models];

// OMP keeps both the registry and the settings panel across extension reloads.
const panelSettings = orderedSettings();
function toolSetting(spec: Parameters<typeof register>[0]) {
	const setting = lookup(spec.id) ?? register(spec);
	if (Array.isArray(panelSettings) && !panelSettings.includes(setting)) panelSettings.push(setting);
	return setting;
}

const cfgEnabled = toolSetting({
	id: `${COMMAND}.enabled`, type: "boolean", default: false,
	ui: {
		tab: "tools", label: "Local Spotlight Ranking",
		description: "Rank tool output with Sunbeam on Apple Silicon. All sessions share one server. Turning this off does not disable the Spotlight Experiment in OMP.",
	},
});
const cfgPreferred = toolSetting({
	id: `${COMMAND}.preferredUrl`, type: "string", default: "",
	ui: {
		tab: "tools", label: "Local Spotlight Ranking: Preferred Server",
		description: "Address of a faster machine on your network running this plugin's server, such as 192.168.1.20. This Mac ranks locally if the server does not answer. Plain http sends tool output unencrypted, so use it only on a network you trust. Empty uses this Mac",
	},
});
const cfgModel = toolSetting({
	id: `${COMMAND}.model`, type: "string", default: DEFAULT_MODEL,
	ui: {
		tab: "tools", label: "Local Spotlight Ranking: Model", options: modelOptions,
		description: "Select the Sunbeam effort level. Without a matching local pack, the server downloads the source checkpoint.",
	},
});
const cfgSpotlightUrl = lookup("spotlight.url");
const cfgSpotlight = lookup("spotlight.experiment.enabled");

// Object identity distinguishes superseded launches even after an A → B → A change.
let applied: Choice & { starting?: Promise<string | undefined>; modelChecked?: boolean };

type Settings = ExtensionAPI["pi"]["settings"];

// OMP fixes the ranking URL at startup. Reloading the extension does not replace its client.
function applyEnvironment({ on }: Choice, settings: Settings) {
	if (!cfgSpotlightUrl || !cfgSpotlight) throw new TypeError("OMP Spotlight settings are unavailable.");
	const url = on ? ENDPOINT : String(cfgSpotlightUrl.default);
	process.env.STENCIL_SPOTLIGHT_URL = url;
	if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = "1";
	else delete process.env.PI_SPOTLIGHT_EXPERIMENT;
	const wanted = cfgSpotlight.get(settings) === true;
	const shared = globalThis as { [SESSION_URL]?: string };
	shared[SESSION_URL] ??= wanted ? url : "none";
	const waitsForNextSession = wanted && shared[SESSION_URL] !== url;
	if (waitsForNextSession) process.env.PI_SPOTLIGHT_EXPERIMENT = "0";
	return { mode: on ? "local" : wanted ? "stencil" : "off", waitsForNextSession };
}

async function serverState() {
	try {
		const response = await fetch(ENDPOINT, { redirect: "error", signal: AbortSignal.timeout(2_000) });
		const model = response.headers.get("x-model");
		if (!model || (response.status !== 204 && response.status !== 503)) return;
		const state = response.status === 204 ? "ready" : (await response.json()).error;
		if (typeof state === "string" && state) {
			return { state, model, via: response.headers.get("x-served-by") };
		}
	} catch {
		return undefined;
	}
}

function run(command: string, args: string[], detached: boolean) {
	const log = fs.openSync(LOG, "a");
	try {
		const child = spawn(command, args, { cwd: import.meta.dir, detached, stdio: ["ignore", log, log] });
		if (detached) child.unref();
		return new Promise<number | string>(resolve => {
			child.once("error", error => resolve(error.message));
			child.once("exit", code => resolve(code ?? "killed"));
		});
	} finally {
		fs.closeSync(log);
	}
}

async function control(action: "prefer" | "shutdown", preferred?: string) {
	const response = await fetch(`${LOCAL_ORIGIN}/${action}`, {
		method: "POST",
		redirect: "error",
		headers: { "x-local-spotlight": "1" },
		body: action === "prefer" ? JSON.stringify(preferred || null) : undefined,
		signal: AbortSignal.timeout(action === "prefer" ? 2_000 : 5_000),
	}).catch(() => undefined);
	if (action === "prefer" && response?.status === 400) throw new Error((await response.json()).message);
	return response?.ok;
}

async function launch(chosen: Choice, mayReplace: boolean, show: (detail: string) => void) {
	if (process.platform !== "darwin" || process.arch !== "arm64") {
		throw new RangeError("Local Spotlight requires an Apple Silicon Mac.");
	}
	const { preferred, model } = chosen;
	let found = await serverState();
	if (chosen !== applied) return;
	if (found && mayReplace && found.model !== model) {
		found = await stop(chosen);
		if (chosen !== applied) return;
	}
	if (found) {
		const accepted = await control("prefer", preferred);
		if (chosen !== applied) return;
		// Clearing a preference cannot change an already-ready local result.
		if (accepted && !preferred && !found.via && found.state === "ready") return;
		found = await serverState();
		if (chosen !== applied) return;
	}
	let exit: number | string | undefined;
	if (!found) {
		show("installing");
		const result = await run("uv", ["sync", "--locked", "--inexact"], false);
		if (result !== 0) throw new Error(`uv sync failed (${result}); see ${LOG}`);
		if (chosen !== applied) return;
		show("loading");
		fs.writeFileSync(LOG, "");
		const args = ["server.py", `--model=${model}`];
		if (preferred) args.push(`--prefer=${preferred}`);
		void run(PYTHON, args, true).then(code => { exit = code; });
	}

	let silentSince = Date.now();
	let deadline = silentSince + READY_TIMEOUT_MS;
	let last: string | undefined;
	found ??= await serverState();
	while (chosen === applied) {
		if (found?.state === "ready") return found.via ? `via ${found.via}` : undefined;
		if (found) {
			const { state } = found;
			show(state);
			silentSince = Date.now();
			if (state !== last) deadline = silentSince + READY_TIMEOUT_MS;
			last = state;
		} else if (Date.now() - silentSince > SILENCE_MS) {
			throw new Error(`ranking server is not answering (exit ${exit ?? "unknown"}); see ${LOG}`);
		}
		await Bun.sleep(500);
		if (chosen !== applied) return;
		if (Date.now() >= deadline) throw new Error(`ranking server was not ready in time; see ${LOG}`);
		found = await serverState();
	}
}

async function stop(chosen: Choice) {
	await control("shutdown");
	for (let i = 0; chosen === applied && i < 50; i++) {
		if (!await serverState()) return;
		await Bun.sleep(100);
	}
	if (chosen === applied && chosen.on) return serverState();
}

function choice(settings: Settings) {
	const on = cfgEnabled.get(settings) === true;
	const saved = String(cfgModel.get(settings));
	const model = models.includes(saved) ? saved : DEFAULT_MODEL;
	const preferred = String(cfgPreferred.get(settings) ?? "").trim();
	return { on, preferred, model, key: on ? `${model} ${preferred}` : "off" };
}
type Choice = ReturnType<typeof choice>;

async function apply(settings: Settings, ctx: ExtensionContext): Promise<void> {
	const chosen = choice(settings);
	const { mode, waitsForNextSession } = applyEnvironment(chosen, settings);
	if (chosen.key !== applied.key) {
		applied = chosen;
		if (!chosen.on) await stop(chosen);
		if (chosen !== applied) return;
		if (ctx.hasUI && mode === "stencil") {
			ctx.ui.notify("Stencil ranking sends tool output, your task and commands to Stencil Cloud.", "warning");
		}
		if (ctx.hasUI && waitsForNextSession) {
			ctx.ui.notify("Restart omp to use this ranking. Until then this session ranks nothing.", "info");
		}
	}
	const current = applied;
	const show = (detail?: string) => {
		if (!ctx.hasUI || current !== applied) return;
		const note = waitsForNextSession ? "from next session" : detail;
		ctx.ui.setStatus(STATUS, `spotlight-ranking: ${mode}${note ? ` (${note})` : ""}`);
	};
	if (!current.on) return show();
	if (!current.starting) {
		const mayReplace = ctx.hasUI && !current.modelChecked;
		current.starting = launch(current, mayReplace, show).finally(() => { delete current.starting; });
		if (mayReplace) current.modelChecked = true;
	}
	void current.starting.then(show, error => {
		if (current !== applied || !ctx.hasUI) return;
		show("failed");
		ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, "error");
	});
}

export default function localSpotlightRanking(pi: ExtensionAPI): void {
	// `omp plugin install` loads extensions to validate them, before any settings exist.
	if (!isSettingsInitialized()) return;
	const settings = pi.pi.settings;
	const isOn = () => cfgEnabled.get(settings) === true;
	registerMacOutput(pi, isOn, () => choice(settings).model === DEFAULT_MODEL);
	let unlisten: (() => void)[] = [];
	const stopListening = () => {
		for (const stopOne of unlisten) stopOne();
		unlisten = [];
	};

	const initial = choice(settings);
	if (initial.key !== applied?.key) applied = initial;
	applyEnvironment(applied, settings);

	pi.on("session_start", (_event, ctx) => {
		stopListening();
		if (ctx.hasUI) unlisten = [cfgEnabled, cfgModel, cfgPreferred].map(setting => setting.listen(settings, () => apply(settings, ctx)));
		void apply(settings, ctx);
	});
	pi.on("session_shutdown", stopListening);
	pi.on("turn_start", (_event, ctx) => void apply(settings, ctx));

	pi.registerCommand(COMMAND, {
		description: "Rank tool output with your chosen model: on, off, status or a model name",
		getArgumentCompletions: prefix => actions.filter(value => value.startsWith(prefix)).map(value => ({ value, label: value })),
		handler: async (args, ctx) => {
			const action = args.trim().toLowerCase() || "status";
			if (action === "on" || action === "off") {
				cfgEnabled.set(settings, action === "on");
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking ${isOn() ? "on" : "off"}.`, "info");
			} else if (models.includes(action)) {
				cfgModel.set(settings, action);
				await apply(settings, ctx);
				ctx.ui.notify(`Local Spotlight Ranking model: ${action}${isOn() ? "" : " (ranking is off)"}.`, "info");
			} else if (action === "status") {
				const server = await serverState();
				ctx.ui.notify(`Local Spotlight Ranking is ${isOn() ? "on" : "off"} with ${choice(settings).model}; server ${server?.state ?? "not running"}${server?.model ? ` (${server.model})` : ""}${server?.via ? ` via ${server.via}` : ""}.`, "info");
			} else {
				ctx.ui.notify(`Usage: /${COMMAND} on|off|status|MODEL, where MODEL is ${models.join(", ")}`, "warning");
			}
		},
	});
}

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@oh-my-pi/pi-coding-agent";
import { orderedSettings } from "@oh-my-pi/pi-coding-agent/config/all-settings";
import { lookup, register } from "@oh-my-pi/pi-coding-agent/config/registry";
import { isSettingsInitialized } from "@oh-my-pi/pi-coding-agent/config/settings";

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
	description: "Noncommercial use only (CC BY-NC-SA 4.0); 5.3 GB shared checkpoint",
}));

const models = modelOptions.map(option => option.value);
const actions = ["on", "off", "status", ...models];

// OMP keeps both the registry and the settings panel across extension reloads.
const panelSettings = orderedSettings();
function toolSetting(spec: Parameters<typeof register>[0]) {
	const setting = lookup(spec.id) ?? register(spec);
	if (!panelSettings.includes(setting)) panelSettings.push(setting);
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
		description: "Select the Sunbeam effort level. The first run downloads the model.",
	},
});
const cfgSpotlightUrl = lookup("spotlight.url")!;
const cfgSpotlight = lookup("spotlight.experiment.enabled")!;

let starting: Promise<void> | undefined;
let applied: string | undefined;
/** Bumped by every on/off change, so a launch it supersedes stops waiting. */
let generation = 0;
let servedBy: string | null = null;
let runningModel: string | null = null;
// Only replace a mismatched server at startup or on a setting change, not every turn.
let modelUnchecked = true;
let mode: "local" | "stencil" | "off" = "off";
let waitsForNextSession = false;

type Settings = ExtensionAPI["pi"]["settings"];

// OMP fixes the ranking URL at startup. Reloading the extension does not replace its client.
function applyEnvironment({ on }: Choice, settings: Settings): void {
	const url = on ? ENDPOINT : String(cfgSpotlightUrl.default);
	process.env.STENCIL_SPOTLIGHT_URL = url;
	if (on) process.env.PI_SPOTLIGHT_EXPERIMENT = "1";
	else delete process.env.PI_SPOTLIGHT_EXPERIMENT;
	const wanted = cfgSpotlight.get(settings) === true;
	const shared = globalThis as { [SESSION_URL]?: string };
	shared[SESSION_URL] ??= wanted ? url : "none";
	waitsForNextSession = wanted && shared[SESSION_URL] !== url;
	if (waitsForNextSession) process.env.PI_SPOTLIGHT_EXPERIMENT = "0";
	mode = on ? "local" : wanted ? "stencil" : "off";
}

function label(detail?: string): string {
	const note = waitsForNextSession ? "from next session" : detail;
	return `spotlight-ranking: ${mode}${note ? ` (${note})` : ""}`;
}

/** "ready", the server's own progress word while it loads, or undefined when nothing answers. */
async function serverState(): Promise<string | undefined> {
	try {
		const response = await fetch(ENDPOINT, { signal: AbortSignal.timeout(2_000) });
		servedBy = response.headers.get("x-served-by");
		runningModel = response.headers.get("x-model");
		return response.status === 204 ? "ready" : (await response.json()).error;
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

async function control(action: "prefer" | "shutdown", preferred?: string): Promise<void> {
	const response = await fetch(`${LOCAL_ORIGIN}/${action}`, {
		method: "POST",
		headers: { "x-local-spotlight": "1" },
		body: action === "prefer" ? JSON.stringify(preferred || null) : undefined,
		signal: AbortSignal.timeout(action === "prefer" ? 2_000 : 5_000),
	}).catch(() => undefined);
	if (action === "prefer" && response?.status === 400) throw new Error((await response.json()).message);
}

async function launch({ preferred, model }: Choice, mayReplace: boolean, show: (detail: string) => void): Promise<void> {
	if (process.platform !== "darwin" || process.arch !== "arm64") {
		throw new RangeError("Local Spotlight requires an Apple Silicon Mac.");
	}
	const mine = generation;
	let found = await serverState();
	if (found && mayReplace && runningModel !== model) {
		await stop();
		found = await serverState();
	}
	if (found) {
		await control("prefer", preferred);
		found = await serverState();
	}
	let exit: number | string | undefined;
	if (!found) {
		show("installing");
		const result = await run("uv", ["sync", "--locked", "--inexact"], false);
		if (result !== 0) throw new Error(`uv sync failed (${result}); see ${LOG}`);
		if (mine !== generation) return;
		show("loading");
		fs.writeFileSync(LOG, "");
		const args = ["server.py", `--model=${model}`];
		if (preferred) args.push(`--prefer=${preferred}`);
		void run(PYTHON, args, true).then(code => { exit = code; });
	} else if (found === "ready") return;

	let deadline = Date.now() + READY_TIMEOUT_MS;
	let last: string | undefined;
	let silentSince = Date.now();
	while (Date.now() < deadline) {
		if (mine !== generation) return;
		const state = await serverState();
		if (state === "ready") return;
		if (state) {
			show(state);
			silentSince = Date.now();
			if (state !== last) deadline = silentSince + READY_TIMEOUT_MS;
			last = state;
		} else if (Date.now() - silentSince > SILENCE_MS) {
			throw new Error(`ranking server is not answering (exit ${exit ?? "unknown"}); see ${LOG}`);
		}
		await Bun.sleep(500);
	}
	throw new Error(`ranking server was not ready in time; see ${LOG}`);
}

function start(chosen: Choice, ctx: ExtensionContext): Promise<void> {
	const show = (detail?: string) => ctx.hasUI && ctx.ui.setStatus(STATUS, label(detail));
	const mine = generation;
	const mayReplace = ctx.hasUI && modelUnchecked;
	if (!starting && ctx.hasUI) modelUnchecked = false;
	starting ??= launch(chosen, mayReplace, show).finally(() => {
		if (mine === generation) starting = undefined;
	});
	return starting.then(
		() => {
			if (mine === generation) show(servedBy ? `via ${servedBy}` : undefined);
		},
		error => {
			if (mine !== generation) return;
			show("failed");
			if (ctx.hasUI) ctx.ui.notify(`Local Spotlight Ranking: ${error.message}`, "error");
		},
	);
}

async function stop(): Promise<void> {
	await control("shutdown");
	for (let i = 0; i < 50 && (await serverState()); i++) await Bun.sleep(100);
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
	const { on, key } = chosen;
	applyEnvironment(chosen, settings);
	if (key !== applied) {
		applied = key;
		modelUnchecked = true;
		generation++;
		starting = undefined;
		if (!on) await stop();
		if (ctx.hasUI && mode === "stencil") {
			ctx.ui.notify("Stencil ranking sends tool output, your task and commands to Stencil Cloud.", "warning");
		}
		if (ctx.hasUI && waitsForNextSession) {
			ctx.ui.notify("Restart omp to use this ranking. Until then this session ranks nothing.", "info");
		}
	}
	if (on) void start(chosen, ctx);
	else if (ctx.hasUI) ctx.ui.setStatus(STATUS, label());
}

export default function localSpotlightRanking(pi: ExtensionAPI): void {
	// `omp plugin install` loads extensions to validate them, before any settings exist.
	if (!isSettingsInitialized()) return;
	const settings = pi.pi.settings;
	const isOn = () => cfgEnabled.get(settings) === true;
	let unlisten: (() => void)[] = [];
	const stopListening = () => {
		for (const stopOne of unlisten) stopOne();
		unlisten = [];
	};

	const initial = choice(settings);
	applied = initial.key;
	applyEnvironment(initial, settings);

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
				const server = (await serverState()) ?? "not running";
				ctx.ui.notify(`Local Spotlight Ranking is ${isOn() ? "on" : "off"} with ${choice(settings).model}; server ${server}${runningModel ? ` (${runningModel})` : ""}${servedBy ? ` via ${servedBy}` : ""}.`, "info");
			} else {
				ctx.ui.notify(`Usage: /${COMMAND} on|off|status|MODEL, where MODEL is ${models.join(", ")}`, "warning");
			}
		},
	});
}

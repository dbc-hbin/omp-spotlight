/** Opt-in OMP 19.9.1 SDK planner. It never writes the branch or executes recorded calls. */
import { join, resolve } from "node:path";
import type * as Core from "@oh-my-pi/pi-agent-core";
import type { SessionMessageEntry } from "@oh-my-pi/pi-agent-core";
import type * as Spotlight from "@oh-my-pi/pi-coding-agent/session/compaction/spotlight";
import { allocate, type Packing } from "./packing";
import { digestLines } from "./spans";

export interface AdaptiveOptions {
	/** Trusted local pi-coding-agent package directory, not a session-provided path. */
	readonly sdk: string;
	readonly client: Spotlight.SpotlightRanker;
	readonly targetTokens: number;
	readonly modelDir?: string;
	readonly artifactId?: string;
	readonly signal?: AbortSignal;
}

function prefix(entries: readonly SessionMessageEntry[]) {
	const user = entries[0]?.message;
	if (user?.role !== "user" || entries.length < 3 || entries.length % 2 !== 1) return;
	const task = typeof user.content === "string" ? user.content :
		user.content.length === 1 && user.content[0].type === "text" ? user.content[0].text : "";
	if (!task.trim()) return;
	const steps = [];
	const results = [];
	const seen = new Set<string>();
	for (let i = 1; i < entries.length; i += 2) {
		const assistant = entries[i].message;
		const result = entries[i + 1].message;
		if (assistant.role !== "assistant" || assistant.content.length !== 1 || result.role !== "toolResult" ||
			result.isError || result.content.length !== 1 || result.content[0].type !== "text" ||
			result.compactedAt !== undefined || result.prunedAt !== undefined || result.collapsedStub) return;
		const call = assistant.content[0];
		if (call.type !== "toolCall" || call.name !== result.toolName || call.id !== result.toolCallId ||
			seen.has(call.id) || typeof call.arguments.command !== "string") return;
		seen.add(call.id);
		steps.push({ tool: call.name, command: call.arguments.command, text: result.content[0].text });
		results.push(entries[i + 1]);
	}
	return { task, steps, results };
}

function capture(client: Spotlight.SpotlightRanker) {
	let captured: { request: { items: readonly string[]; probes: string[]; context: string }; scores: number[][] } | undefined;
	const rank: Spotlight.SpotlightRanker["rank"] = async (input, signal) => {
		const reply = await client.rank(input, signal);
		const { state, source, items, questions } = input;
		const names = Object.keys(questions);
		const scores = names.map(name => reply.scores[name]);
		if (scores.length !== 2 || !scores.every(row => row?.length === items.length &&
			row.every(v => Number.isFinite(v) && v >= 0 && v <= 1))) throw new TypeError("Expected two G32 score vectors");
		const intent = state.intent || state.task || "the result";
		const probes = names.map(name => questions[name].replaceAll("{intent}", () => intent));
		const context = [["Task", state.task], ["Agent", state.said], ["Command", source]]
			.filter(([, value]) => value).map(([name, value]) => `${name}: ${value}`).join("\n");
		captured = { request: { items, probes, context }, scores };
		return reply;
	};
	return { rank, get result() { return captured; } };
}

async function predict(body: string, options: AdaptiveOptions): Promise<Packing> {
	const root = resolve(import.meta.dir, "..");
	const model = options.modelDir ? resolve(options.modelDir) : join(root, "medium-g32");
	options.signal?.throwIfAborted();
	const child = Bun.spawn([join(root, ".venv/bin/python"), "-I", "-B", join(import.meta.dir, "worker.py"), model], {
		cwd: root, stdin: new Blob([body]), stdout: "pipe", stderr: "inherit", signal: options.signal,
	});
	const [code, text] = await Promise.all([child.exited, new Response(child.stdout).text()]);
	options.signal?.throwIfAborted();
	if (code !== 0) throw new Error(`Adaptive planner exited with code ${code}`);
	const value: unknown = JSON.parse(text);
	if (!value || typeof value !== "object" || !("cap" in value) || typeof value.cap !== "number" ||
		value.cap > options.targetTokens || !("priorities" in value) || !Array.isArray(value.priorities)) {
		throw new TypeError("Invalid Adaptive allocation");
	}
	return { cap: value.cap, priorities: value.priorities };
}

/** Return result-only replacements against the caller's entries, or null if no such plan fits. */
export async function planAdaptive(entries: SessionMessageEntry[], options: AdaptiveOptions) {
	const { targetTokens: target, artifactId, signal } = options;
	if (!Number.isSafeInteger(target) || target <= 0) throw new RangeError("Expected a positive token target");
	const input = prefix(entries);
	if (!input) return null;
	const { task, steps, results } = input;
	const sdk = resolve(options.sdk);
	if ((await Bun.file(join(sdk, "package.json")).json()).version !== "19.9.1") {
		throw new Error("Adaptive requires the OMP 19.9.1 SDK");
	}
	const core: typeof Core = await import(Bun.resolveSync("@oh-my-pi/pi-agent-core", sdk));
	const omp: typeof Spotlight = await import(join(sdk, "src/session/compaction/spotlight.ts"));
	const { shakeCompactFooter } = await import(Bun.resolveSync("@oh-my-pi/pi-utils/shake-text", sdk));
	function count(branch: SessionMessageEntry[]) {
		const tokenizer = new core.Tokenizer();
		return branch.reduce((n, entry) => n + core.estimateShakeEntryTokens(entry, tokenizer), 0);
	}
	const before = count(entries);
	if (before <= target) return { cost: before, items: [] };
	if (count(entries.filter(entry => entry.message.role !== "toolResult")) >= target) return null;
	const config = { ...core.AGGRESSIVE_SHAKE_CONFIG, targetTokens: target };
	const regions = core.collectAllShakeRegions(entries, new core.Tokenizer(), config);
	const ids = new Set(regions.flatMap(r => r.kind === "toolResult" ? [r.toolCallId] : []));
	const members = regions.filter(r => r.kind !== "toolExchange" || !ids.has(r.toolCallId))
		.map(r => r.kind === "toolResult" || r.kind === "toolExchange" ? [results.indexOf(r.entry)] : []);
	// Run stock compaction on a copy: both its coverage and its actual cost are model inputs.
	const branch = structuredClone(entries);
	const client = capture(options.client);
	const { plan, ranking } = await omp.planSpotlightCompaction(branch, new core.Tokenizer(), config, {
		client, query: task, artifactId, signal,
	});
	if (!ranking.usedSpotlight || !client.result) return null;
	const { request, scores } = client.result;
	if (members.length < 2 || members.length !== request.items.length || members.some(m => m[0] === -1)) return null;
	core.applyShakeRegions(plan.items);
	const kept = steps.map(({ text }, i) => {
		const entry = branch[2 * i + 2];
		const item = plan.items.find(({ region: r }) =>
			(r.kind === "toolResult" || r.kind === "toolExchange") && r.entry === entry);
		const lines = text.split("\n");
		if (!item) return lines.map((_, j) => j);
		if (item.level !== "compact" || entry.message.role !== "toolResult") return [];
		const block = entry.message.content[0];
		return block?.type === "text" ? digestLines(lines, block.text) : [];
	});
	const packing = await predict(JSON.stringify({
		task, steps, scores, plan: { request, members, kept, target, before, after: count(branch) },
	}), options);
	return allocate(regions, results, before, new core.Tokenizer(), { ...packing, footer: shakeCompactFooter, artifactId });
}

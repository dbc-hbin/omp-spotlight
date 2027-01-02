/** Opt-in OMP 19.9.1 SDK planner. It never writes the branch or executes recorded calls. */
import { join, resolve } from "node:path";
import type * as Core from "@oh-my-pi/pi-agent-core";
import type { SessionMessageEntry } from "@oh-my-pi/pi-agent-core";
import type * as Spotlight from "@oh-my-pi/pi-coding-agent/session/compaction/spotlight";
import { allocate, type Packing } from "./packing";
import { digestLines, type CompactFooter } from "./spans";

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
	const positions = new Map<string, number>();
	for (let i = 1; i < entries.length; i += 2) {
		const assistant = entries[i].message;
		const result = entries[i + 1].message;
		if (assistant.role !== "assistant" || assistant.content.length !== 1 || result.role !== "toolResult" ||
			result.isError || result.content.length !== 1 || result.content[0].type !== "text" ||
			result.compactedAt !== undefined || result.prunedAt !== undefined || result.collapsedStub) return;
		const call = assistant.content[0];
		if (call.type !== "toolCall" || call.name !== result.toolName || call.id !== result.toolCallId ||
			positions.has(call.id) || typeof call.arguments.command !== "string") return;
		positions.set(call.id, results.length);
		steps.push({ tool: call.name, command: call.arguments.command, text: result.content[0].text });
		results.push(entries[i + 1]);
	}
	return { task, steps, results, positions };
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

type PlanOptions = Omit<AdaptiveOptions, "sdk">;

async function predict(prefix: string, rank: () => Promise<string | null>, options: PlanOptions): Promise<Packing | null> {
	const root = resolve(import.meta.dir, "..");
	const model = options.modelDir ? resolve(options.modelDir) : join(root, "medium-g32");
	options.signal?.throwIfAborted();
	const child = Bun.spawn([join(root, ".venv/bin/python"), "-I", "-B", join(import.meta.dir, "worker.py"), model, "--split"], {
		cwd: root, stdin: "pipe", stdout: "pipe", stderr: "inherit", signal: options.signal,
	});
	let value: unknown;
	try {
		// Only CPU preparation overlaps Spotlight. The second line releases GPU work.
		child.stdin.write(prefix + "\n");
		const [, decision] = await Promise.all([child.stdin.flush(), rank()]);
		if (!decision) return null;
		options.signal?.throwIfAborted();
		child.stdin.write(decision + "\n");
		await child.stdin.end();
		const [code, text] = await Promise.all([child.exited, new Response(child.stdout).text()]);
		options.signal?.throwIfAborted();
		if (code !== 0) throw new Error(`Adaptive planner exited with code ${code}`);
		value = JSON.parse(text);
	} finally {
		if (child.exitCode === null && child.signalCode === null) {
			child.kill();
			await child.exited;
		}
	}
	if (!value || typeof value !== "object" || !("cap" in value) || typeof value.cap !== "number" ||
		value.cap > options.targetTokens || !("priorities" in value) || !Array.isArray(value.priorities)) {
		throw new TypeError("Invalid Adaptive allocation");
	}
	return { cap: value.cap, priorities: value.priorities };
}

/** Return result-only replacements against the caller's entries, or null if no such plan fits. */
export async function planAdaptive(entries: SessionMessageEntry[], options: AdaptiveOptions) {
	const sdk = resolve(options.sdk);
	if ((await Bun.file(join(sdk, "package.json")).json()).version !== "19.9.1") {
		throw new Error("Adaptive requires the OMP 19.9.1 SDK");
	}
	const core: typeof Core = await import(Bun.resolveSync("@oh-my-pi/pi-agent-core", sdk));
	const omp: typeof Spotlight = await import(join(sdk, "src/session/compaction/spotlight.ts"));
	const { shakeCompactFooter } = await import(Bun.resolveSync("@oh-my-pi/pi-utils/shake-text", sdk));
	return planWithHost(entries, options, { core, plan: omp.planSpotlightCompaction, shakeCompactFooter, tokenizer: new core.Tokenizer() });
}

// Compiled OMP exposes bundled imports to extensions, not an SDK directory on disk.
interface Host {
	readonly core: typeof Core;
	readonly plan: typeof Spotlight.planSpotlightCompaction;
	readonly shakeCompactFooter: CompactFooter;
	readonly tokenizer: Core.Tokenizer;
}

export async function planWithHost(entries: SessionMessageEntry[], options: PlanOptions, host: Host) {
	const { targetTokens: target, artifactId, signal } = options;
	if (!Number.isSafeInteger(target) || target <= 0) throw new RangeError("Expected a positive token target");
	const input = prefix(entries);
	if (!input) return null;
	const { task, steps, results, positions } = input;
	const { core, tokenizer, shakeCompactFooter } = host;
	function count(branch: SessionMessageEntry[]) {
		return branch.reduce((n, entry) => n + core.estimateShakeEntryTokens(entry, tokenizer), 0);
	}
	const before = count(entries);
	if (before <= target) return { cost: before, items: [] };
	if (count(entries.filter(entry => entry.message.role !== "toolResult")) >= target) return null;
	const config = { ...core.AGGRESSIVE_SHAKE_CONFIG, targetTokens: target };
	const regions = core.collectAllShakeRegions(entries, tokenizer, config);
	const ids = new Set(regions.flatMap(r => r.kind === "toolResult" ? [r.toolCallId] : []));
	const members = regions.filter(r => r.kind !== "toolExchange" || !ids.has(r.toolCallId))
		.map(r => {
			if (r.kind !== "toolResult" && r.kind !== "toolExchange") return [];
			const i = positions.get(r.toolCallId);
			return [i !== undefined && results[i] === r.entry ? i : -1];
		});
	if (members.length < 2 || members.some(m => m[0] === -1)) return null;
	// Run stock compaction on a copy: both its coverage and its actual cost are model inputs.
	async function rank() {
		const branch = structuredClone(entries);
		const client = capture(options.client);
		const { plan, ranking } = await host.plan(branch, tokenizer, config, {
			client, query: task, artifactId, signal,
		});
		if (!ranking.usedSpotlight || !client.result) return null;
		const { request, scores } = client.result;
		if (members.length !== request.items.length) return null;
		core.applyShakeRegions(plan.items);
		const levels = new Map<SessionMessageEntry, Core.ProgressiveShakeItem["level"]>();
		for (const { region, level } of plan.items) {
			if ((region.kind === "toolResult" || region.kind === "toolExchange") && !levels.has(region.entry)) {
				levels.set(region.entry, level);
			}
		}
		const kept = steps.map(({ text }, i) => {
			const entry = branch[2 * i + 2];
			const level = levels.get(entry);
			const lines = text.split("\n");
			if (level === undefined) return lines.map((_, j) => j);
			if (level !== "compact" || entry.message.role !== "toolResult") return [];
			const block = entry.message.content[0];
			return block?.type === "text" ? digestLines(lines, block.text) : [];
		});
		return JSON.stringify({ scores, plan: { request, members, kept, target, before, after: count(branch) } });
	}
	const packing = await predict(JSON.stringify({ task, steps }), rank, options);
	if (!packing) return null;
	return allocate(regions, results, before, tokenizer, { ...packing, footer: shakeCompactFooter, artifactId });
}

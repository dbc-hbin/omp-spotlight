/** Opt in with `omp -e ./adaptive/extension.ts` instead of loading Recall separately. */
import * as core from "@oh-my-pi/pi-agent-core";
import type { ContextEvent, ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { planSpotlightCompaction } from "@oh-my-pi/pi-coding-agent/session/compaction/spotlight";
import { shakeCompactFooter } from "@oh-my-pi/pi-utils/shake-text";
import { recallProjection, registerRecall } from "../recall/index";
import { planWithHost } from "./index";
import { localRanker } from "./local";
import { prepare } from "./messages";

type Message = ContextEvent["messages"][number];
type Result = Extract<Message, { role: "toolResult" }>;
type Changes = ReadonlyMap<number, Result["content"]>;
type Projection = { readonly changes: Changes; readonly cost: number };

function apply(messages: readonly Message[], changes: Changes, mode: "measure" | "deliver"): Message[] {
	return messages.map((message, i) => {
		const content = changes.get(i);
		if (!content || message.role !== "toolResult") return message;
		// The tokenizer only reads the blocks. Other hooks must not share cached content.
		return { ...message, content: mode === "measure" ? content : structuredClone(content) };
	});
}

interface Request {
	readonly target: number;
	readonly tokenizer: core.Tokenizer;
	readonly total: number;
	readonly modelDir?: string;
	readonly signal: AbortSignal;
}

async function project(messages: readonly Message[], request: Request): Promise<Projection | undefined> {
	const { tokenizer, target, total, signal, modelDir } = request;
	const input = prepare(messages, tokenizer, target, total);
	if (!input) return;
	const { entries: original, positions, targetTokens, task } = input;
	const entries = structuredClone(original);
	const plan = await planWithHost(entries, { targetTokens, client: localRanker, signal, modelDir }, {
		core, tokenizer, plan: planSpotlightCompaction, shakeCompactFooter,
	});
	if (!plan?.items.length) return;
	signal.throwIfAborted();
	// SDK items address these private entries by identity. Never apply them to the live branch.
	core.applyShakeRegions(plan.items);
	const restored = await recallProjection({ original, compacted: entries }, task, tokenizer);
	signal.throwIfAborted();
	const changes = new Map<number, Result["content"]>();
	for (const [step, position] of positions.entries()) {
		const result = entries[2 * step + 2].message;
		if (result.role !== "toolResult" || result.compactedAt === undefined) continue;
		changes.set(position, restored?.get(result.toolCallId) ?? result.content);
	}
	if (!changes.size) return;
	const cost = tokenizer.countMessages(apply(messages, changes, "measure"));
	if (cost <= target) return { changes, cost };
}

interface Pending {
	readonly scope: string;
	readonly length: number;
	readonly digest: string;
	readonly controller: AbortController;
	readonly result: Promise<Projection | undefined>;
}

function fingerprint(messages: readonly Message[]) {
	return Bun.SHA256.hash(JSON.stringify(messages), "hex");
}

export default function adaptive(pi: ExtensionAPI) {
	registerRecall(pi);
	const target = Number(process.env.OMP_ADAPTIVE_TARGET_TOKENS ?? 64_000);
	const modelDir = process.env.OMP_ADAPTIVE_MODEL_DIR;
	if (!Number.isSafeInteger(target) || target < 1) throw new RangeError("OMP_ADAPTIVE_TARGET_TOKENS must be a positive integer");
	let cached: Pending | undefined;
	let status = "No projection yet";
	pi.registerCommand("adaptive-status", {
		description: "Show the session's Adaptive context budget and last projection",
		handler: async (_args, ctx) => {
			ctx.ui.notify(`Adaptive target: ${target} tokens. ${status}.`, "info");
		},
	});
	const reset = () => {
		cached?.controller.abort();
		cached = undefined;
		status = "No active projection";
	};
	pi.on("session_clear", reset);
	pi.on("session_switch", reset);
	pi.on("session_shutdown", reset);
	pi.on("session_branch", reset);
	pi.on("session_tree", reset);
	pi.on("session_compact", reset);
	pi.on("context", async ({ messages }, ctx) => {
		if (process.platform !== "darwin" || process.arch !== "arm64" ||
			process.env.PI_SPOTLIGHT_EXPERIMENT === "0" || process.env.OMP_RECALL_MLX === "0") return reset();
		const manager = ctx.sessionManager;
		const session = manager.getSessionId();
		const leaf = manager.getLeafId();
		const current = () => session === manager.getSessionId() && leaf === manager.getLeafId();
		const scope = JSON.stringify([session, ctx.model?.provider, ctx.model?.id, ctx.model?.tokenizer,
			process.env.OMP_RECALL_MAX_BYTES]);
		let owner = cached;
		try {
			const tokenizer = new core.Tokenizer(ctx.model);
			const before = tokenizer.countMessages(messages);
			if (before <= target) return reset();
			const prior = cached;
			if (prior && prior.scope === scope && prior.length <= messages.length &&
				!messages.slice(prior.length).some(message => message.role === "user") &&
				prior.digest === fingerprint(messages.slice(0, prior.length))) {
				const previous = await prior.result;
				if (cached !== prior || !current() || !previous) return;
				const cost = previous.cost + tokenizer.countMessages(messages.slice(prior.length));
				if (cost <= target) {
					status = `Cached: ${before} to ${cost} tokens`;
					return { messages: apply(messages, previous.changes, "deliver") };
				}
			}
			reset();
			const controller = new AbortController();
			const signal = AbortSignal.any([controller.signal, AbortSignal.timeout(10_000)]);
			const pending: Pending = {
				scope, length: messages.length, digest: fingerprint(messages), controller,
				result: project(messages, { target, tokenizer, total: before, modelDir, signal }),
			};
			cached = pending;
			owner = pending;
			const result = await pending.result;
			if (cached !== pending) return;
			if (!result || !current()) return reset();
			status = `Projected: ${before} to ${result.cost} tokens`;
			return { messages: apply(messages, result.changes, "deliver") };
		} catch (error) {
			if (!(error instanceof Error)) throw error;
			if (owner !== cached) return;
			reset();
			if (!current()) return;
			status = `Skipped: ${error.name}`;
			console.warn(`[sunbeam-adaptive] ${error.name}; keeping the original context`);
		}
	});
}

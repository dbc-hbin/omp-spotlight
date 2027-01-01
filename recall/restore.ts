import { Tokenizer } from "@oh-my-pi/pi-agent-core";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { testEvidence, type LogScorer } from "./diagnostics";
import { decimalPairs } from "./decimal-pairs";
import { groupFailures } from "./failure-prefix";
import { recoveryOrder } from "./multifile";
import { compactPaths } from "./prefix";
import { pytestWindows } from "./pytest-windows";
import { shellGaps } from "./shell-gaps";
import { traceBundles } from "./trace-bundles";
import { windowFormat } from "./window-format";

type Position = number | [number, number] | null;
const maxBytes = 256 * 1024;
const lineKeep = 280;

function record(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

// Read only the session artifact named by OMP. Gap markers in shell output are never addresses.
function visibleLines(source: string[], shown: string[], trace: { readonly map: readonly unknown[]; readonly window: boolean },
	clipped?: Set<number>) {
	const { map, window } = trace;
	if (shown.length !== map.length) return;
	if (window && map.at(-1) !== null) return;
	const visible = new Set<number>();
	let next = 1;
	for (let i = Number(map[0] === null); i < map.length - Number(window); i++) {
		const position = map[i];
		if (Array.isArray(position)) {
			const [first, last] = position;
			if (position.length !== 2 || first !== next || !Number.isSafeInteger(last) || last < next || last > source.length) return;
			if (window) {
				if (shown[i] !== `… [${first}-${last}]`) return;
			} else {
				const gap = /^… \[(\d+) lines: read local:\/\/\d+\.log:(\d+)-(\d+)\]$/.exec(shown[i]);
				if (!gap || Number(gap[1]) !== last - first + 1 || Number(gap[2]) !== first || Number(gap[3]) !== last) return;
			}
			next = last + 1;
		} else {
			if (position !== next || next > source.length) return;
			const raw = source[next - 1];
			if (shown[i] !== raw) {
				// Accept only OMP's plain width cap, never a source-provided marker or a git header cut.
				if (!clipped || raw.length <= 400 ||
					shown[i] !== `${raw.slice(0, lineKeep)} …[+${(raw.length - lineKeep).toLocaleString("en-US")} chars: line ${next}]`) return;
				clipped.add(next - 1);
			}
			visible.add(next - 1);
			next++;
		}
	}
	return next === source.length + 1 ? visible : undefined;
}

function render(lines: string[], keep: ReadonlySet<number>, header: {readonly status: string; readonly url: string; readonly dense?: boolean; readonly search: boolean}) {
	const { status, url } = header;
	const search = header.search;
	const text = [status];
	const map: Position[] = [null];
	const kept: [number, number][] = [];
	let why = "";
	for (let i = 0; i < lines.length;) {
		const start = i;
		if (keep.has(i)) {
			while (i < lines.length && keep.has(i)) {
				text.push(lines[i]);
				map.push(++i);
			}
			kept.push([start + 1, i]);
			why += "s".repeat(i - start);
		} else {
			while (i < lines.length && !keep.has(i)) i++;
			map.push([start + 1, i]);
			const range = `${start + 1}-${i}`;
			if (search) text.push(`… [${range}]`);
			else if (header.dense) text.push(`…${i - start}…`);
			else text.push(`… [${i - start} lines: read ${url}:${range}]`);
			why += "f".repeat(i - start);
		}
	}
	if (search) text.push(`[cut: ${url}]`);
	if (header.dense) {
		text.push(url);
		map.push(null);
	}
	return { body: text.join("\n"), map, kept, why };
}

function candidates(lines: string[], visible: ReadonlySet<number>, request: { task: string; heat: string }) {
	const order = recoveryOrder(lines, request.task, request.heat, visible);
	// Numeric evidence can crowd out the other half of a question about named settings.
	// Prefer a qualified key actually defined in source over mentions at call sites.
	const keys = /\b(?:config(?:uration)?|settings?|preference|option)\s+keys?\b|(?:설정|옵션|환경)\s*키/i.test(request.task);
	const keyDefinition = (i: number) => /(?:^|\s)[\w$]+\s*(?::\s*[\w.]+\s*)?=\s*["'][\w-]+(?:\.[\w-]+)+["']/.test(lines[i]);
	if (keys) order.sort((a, b) => Number(keyDefinition(b)) - Number(keyDefinition(a)));
	// Don't spend every saved token on low-confidence neighbors.
	return order.filter(i => request.heat[i] === "9" || (keys && keyDefinition(i)));
}

export interface OutputRoute {
	readonly active: () => boolean;
	readonly score: LogScorer;
}

export function registerRestore(pi: ExtensionAPI, { active, score }: OutputRoute,
	save: (id: string, before: string, after: string, command?: string) => void) {
	let tokenizer: Tokenizer | undefined;
	// The wrapper redacts before, not after, tool_result. Never reopen a masked call.
	const eligible = new Map<string, string>();
	pi.on("tool_call_final", (event, ctx) => {
		eligible.delete(event.toolCallId);
		if (event.toolName === "bash" && !event.parentToolCallId && event.masked === false && active()) {
			eligible.set(event.toolCallId, ctx.sessionManager.getSessionId());
		}
	});
	pi.on("turn_end", () => eligible.clear());
	pi.on("session_switch", () => eligible.clear());
	pi.on("session_clear", () => eligible.clear());
	pi.on("tool_result", async (event, ctx) => {
		const session = eligible.get(event.toolCallId);
		eligible.delete(event.toolCallId);
		if (!session || session !== ctx.sessionManager.getSessionId() || event.toolName !== "bash" ||
			event.parentToolCallId || event.content.length !== 1 || !active()) return;
		const block = event.content[0];
		const details = event.details;
		if (block.type !== "text" || block.textSignature || !record(details) || details.timedOut || details.outputIncomplete) return;
		const trace = details.spotlight;
		if (!record(trace) || trace.tool !== "bash" || trace.holdout || trace.gated || trace.scoreFree ||
			!Array.isArray(trace.steps)) return;
		const window = trace.steps[0] === "window";
		const widthCut = window && trace.steps.length === 2 && trace.steps[1] === "lines";
		if (trace.steps.length !== 1 && !widthCut) return;
		const command = event.input.command;
		if (window && (!record(trace.request) || typeof command !== "string" || trace.request.source !== command)) return;
		const search = window && !event.isError && typeof command === "string" && /^\s*rg\s+/.test(command);
		if (!window && (!event.isError || !details.exitCode || trace.steps[0] !== "tests")) return;
		if (Boolean(event.isError) !== Boolean(details.exitCode)) return;
		const original = trace.original;
		if (!record(original) || original.shapedUrl || !Array.isArray(original.map) || typeof original.url !== "string" ||
			typeof trace.outChars !== "number" || typeof trace.inTokens !== "number" || typeof trace.outTokens !== "number") return;
		const id = /^local:\/\/(\d+)\.log$/.exec(original.url)?.[1];
		if (!id || block.text.length < trace.outChars || trace.outChars > maxBytes) return;
		let raw: string;
		try {
			const path = await ctx.sessionManager.getArtifactPath(id);
			if (!path) return;
			const file = Bun.file(path);
			if (file.size > maxBytes) return;
			raw = await file.text();
		} catch (error) {
			if (!(error instanceof Error) || !("code" in error) || error.code !== "ENOENT") throw error;
			return;
		}
		if (session !== ctx.sessionManager.getSessionId() || !active() || raw.length !== trace.inChars) return;
		const lines = raw.split("\n");
		if (lines.length !== original.lines || lines.length > 5000) return;
		const shown = block.text.slice(0, trace.outChars).split("\n");
		const hasStatus = original.map[0] === null;
		if (hasStatus) {
			if (shown[0] !== `[exit code ${details.exitCode ?? 0}]` || !/^\[exit code \d+\]$/.test(shown[0])) return;
		} else if (!window || search || details.exitCode !== undefined) return;
		if (window && (shown.at(-1) !== `[cut: ${original.url}]` || (search && block.text.length !== trace.outChars))) return;
		const clipped = widthCut ? new Set<number>() : undefined;
		const visible = visibleLines(lines, shown, { map: original.map, window }, clipped);
		if (!visible) return;
		const header = { status: hasStatus ? shown[0] : "", url: original.url, search };
		const counter = tokenizer ??= new Tokenizer();
		if (search && !widthCut) {
			const request = trace.request;
			if (!record(request) || typeof request.task !== "string" || typeof original.heat !== "string" ||
				lines.length > 1024 || block.text.length > 8192 || !compactPaths(block.text)) return;
			const files = new Set(lines.filter(Boolean).map(line => line.split(":", 1)[0]));
			if (files.size < 2 || files.size > 8) return;
			const order = candidates(lines, visible, { task: request.task, heat: original.heat });
			const keep = new Set(visible);
			// Buy complete lines exclusively with savings from repeated paths. Never evict a hit.
			const limit = Math.min(trace.outTokens, counter.countTokens(block.text));
			let best: string | undefined;
			for (const i of order.slice(0, 8)) {
				if (visible.has(i) || !/^[^:\n]+:\d+:/.test(lines[i]) || /:\/\/|[\x00-\x08\x0b-\x1f]/.test(lines[i])) continue;
				keep.add(i);
				const next = compactPaths(render(lines, keep, header).body);
				if (next && counter.countTokens(next) < limit) best = next;
				else keep.delete(i);
				if (best) break;
			}
			if (best) save(`${session}:${event.toolCallId}`, block.text, best);
			return;
		}
		const tokenLimit = trace.outTokens;
		const suffix = block.text.slice(trace.outChars);
		const fullLimit = counter.countTokens(block.text);
		const fits = (body: string) => counter.countTokens(body) <= Math.min(tokenLimit, fullLimit) &&
			(!suffix || counter.countTokens(body + suffix) <= fullLimit);
		if (clipped) {
			if (!clipped.size || typeof command !== "string" || lines.length > 1024) return;
			const pairs = new Map<number, string>();
			for (const i of visible) {
				if (!lines[i].startsWith("E   [index]: ") || !visible.has(i + 1) || !visible.has(i + 2)) continue;
				if (!clipped.has(i) && !clipped.has(i + 1) && !clipped.has(i + 2)) continue;
				if (visible.has(i + 3) && /^\d+:/.test(lines[i + 3])) return;
				const table = decimalPairs(lines[i], lines[i + 1], lines[i + 2],
					clipped.has(i + 1) && clipped.has(i + 2) ? lineKeep : Infinity);
				if (!table) return;
				pairs.set(i, table);
				for (let j = i; j <= i + 2; j++) clipped.delete(j);
			}
			if (clipped.size) return;
			const format = windowFormat(lines, header.status, header.url);
			if (!format) return;
			let body = format(visible);
			if (!fits(body)) {
				body = format(visible, pairs);
				if (!fits(body)) return;
			}
			save(`${session}:${event.toolCallId}`, block.text, body + suffix, command);
			return;
		}
		const query = () => {
			const last = ctx.sessionManager.getBranch().findLast(entry =>
				entry.type === "message" && entry.message.role === "user" && !entry.message.synthetic);
			if (last?.type !== "message" || last.message.role !== "user") return "";
			const content = last.message.content;
			return typeof content === "string" ? content : content.flatMap(b => b.type === "text" ? [b.text] : []).join("\n");
		};
		const selection = event.isError ? await testEvidence(lines, visible, {
			score,
			window,
			query,
			heat: typeof original.heat === "string" ? original.heat : "",
			fits: keep => fits(render(lines, keep, header).body),
			fitsDense: keep => fits(render(lines, keep, { ...header, dense: true }).body),
		}) : undefined;
		if (session !== ctx.sessionManager.getSessionId() || !active()) return;
		// Group only the model's view. The tool_result and its source map stay literal.
		const projectWindow = (keep: ReadonlySet<number>, before: string, budget: number) => {
			if (typeof command !== "string") return;
			const total = suffix ? counter.countTokens(before) : budget;
			const within = (body: string) => counter.countTokens(body) <= budget &&
				(!suffix || counter.countTokens(body + suffix) <= total);
			let grouped = event.isError && command && lines.some(line => line.startsWith("FAILED "))
				? groupFailures(lines, visible, keep, header.status, header.url, within) : undefined;
			if (!grouped && window && lines.length <= 1024) {
				const format = windowFormat(lines, header.status, header.url);
				if (!format) return;
				const propose = (positions: ReadonlySet<number>) => {
					const body = format(positions);
					return within(body) ? body : undefined;
				};
				grouped = shellGaps(lines, keep, propose) ?? traceBundles(lines, keep, propose) ??
					pytestWindows(lines, keep, propose, query());
			}
			if (grouped) save(`${session}:${event.toolCallId}`, before, grouped + suffix, command);
		};
		if (!selection) return projectWindow(visible, block.text, Math.min(tokenLimit, fullLimit));
		const selected = new Set(selection.keep);
		const ranked = selection.additions !== undefined;
		const format = { ...header, dense: ranked && !lines.some(line => /^…\d+…$/.test(line)) };
		// Only spend savings from verified progress and gap markers. Keep each exact spill range.
		for (const i of selection.additions ?? []) {
			selected.add(i);
			const trial = render(lines, selected, format);
			if (!fits(trial.body)) selected.delete(i);
		}
		if (ranked && selected.size === visible.size && [...selected].every(i => visible.has(i))) {
			return projectWindow(visible, block.text, Math.min(tokenLimit, fullLimit));
		}
		const { body, ...geometry } = render(lines, selected, format);
		const outTokens = counter.countTokens(body);
		const text = body + suffix;
		if (outTokens > tokenLimit || counter.countTokens(text) > fullLimit) return;
		projectWindow(selected, text, outTokens);
		const step = ranked ? "diagnostics-ranked" : "diagnostics";
		const spotlight = { ...trace, steps: [...trace.steps, step], outChars: body.length, outTokens,
			savedTokens: (typeof trace.plainTokens === "number" ? trace.plainTokens : trace.inTokens) - outTokens,
			original: { ...original, ...geometry } };
		return { content: [{ ...block, text }], details: { ...details, spotlight } };
	});
}

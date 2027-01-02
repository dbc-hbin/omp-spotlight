import { Tokenizer } from "@oh-my-pi/pi-agent-core";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { testEvidence, type LogScorer } from "./diagnostics";
import { decimalPairs } from "./decimal-pairs";
import { groupFailures } from "./failure-prefix";
import { recoveryOrder } from "./multifile";
import { compactPaths } from "./prefix";
import { searchView } from "./search-view";
import { sourceView } from "./source-view";
import { failureView } from "./failure-view";
import { initializer } from "./initializer";
import { reportBlocks } from "./report-blocks";
import { testEvents } from "./test-events";
import { traceTail } from "./trace-tail";
import { pytestWindows } from "./pytest-windows";
import { shellGaps } from "./shell-gaps";
import { traceBundles } from "./trace-bundles";
import { windowFormat, type WindowFormat } from "./window-format";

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
	const footer = map.at(-1) === null;
	if (window && !footer) return;
	const visible = new Set<number>();
	let next = 1;
	for (let i = Number(map[0] === null); i < map.length - Number(footer); i++) {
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

function render(lines: string[], keep: ReadonlySet<number>, header: {readonly status: string; readonly url: string; readonly dense?: boolean; readonly search: boolean},
	geometry?: { map: Position[]; kept: [number, number][]; why: string }) {
	const { status, url } = header;
	const search = header.search;
	const text = [status];
	if (geometry) geometry.map.push(null);
	for (let i = 0; i < lines.length;) {
		const start = i;
		if (keep.has(i)) {
			while (i < lines.length && keep.has(i)) {
				text.push(lines[i]);
				i++;
				if (geometry) geometry.map.push(i);
			}
			if (geometry) {
				geometry.kept.push([start + 1, i]);
				geometry.why += "s".repeat(i - start);
			}
		} else {
			while (i < lines.length && !keep.has(i)) i++;
			const range = `${start + 1}-${i}`;
			if (search) text.push(`… [${range}]`);
			else if (header.dense) text.push(`…${i - start}…`);
			else text.push(`… [${i - start} lines: read ${url}:${range}]`);
			if (geometry) {
				geometry.map.push([start + 1, i]);
				geometry.why += "f".repeat(i - start);
			}
		}
	}
	if (search) text.push(`[cut: ${url}]`);
	if (header.dense) {
		text.push(url);
		if (geometry) geometry.map.push(null);
	}
	return text.join("\n");
}

export interface OutputRoute {
	readonly active: () => boolean;
	readonly score: LogScorer;
}

export function registerRestore(pi: ExtensionAPI, { active, score }: OutputRoute,
	save: (id: string, before: string, after: string, command: string) => void, available: () => boolean) {
	let tokenizer: Tokenizer | undefined;
	// The wrapper redacts before, not after, tool_result. Never reopen a masked call.
	const eligible = new Map<string, { session: string; tool: string }>();
	pi.on("tool_call_final", (event, ctx) => {
		eligible.delete(event.toolCallId);
		if ((event.toolName === "bash" || event.toolName === "read" || event.toolName === "grep") &&
			!event.parentToolCallId && event.masked === false && active()) {
			eligible.set(event.toolCallId, { session: ctx.sessionManager.getSessionId(), tool: event.toolName });
		}
	});
	pi.on("turn_end", () => eligible.clear());
	pi.on("session_switch", () => eligible.clear());
	pi.on("session_clear", () => eligible.clear());
	pi.on("tool_result", async (event, ctx) => {
		const call = eligible.get(event.toolCallId);
		eligible.delete(event.toolCallId);
		if (!call || call.tool !== event.toolName || call.session !== ctx.sessionManager.getSessionId() ||
			event.parentToolCallId || event.content.length !== 1 || !active()) return;
		const { session } = call;
		const block = event.content[0];
		const details = event.details;
		if (block.type !== "text" || block.textSignature || !record(details) || details.timedOut ||
			details.outputIncomplete || details.masked || details.redacted || block.text.length > maxBytes) return;
		const trace = details.spotlight;
		if (!record(trace) || trace.tool !== event.toolName || "holdout" in trace || "gated" in trace || "scoreFree" in trace ||
			!Array.isArray(trace.steps) || typeof trace.outTokens !== "number" || typeof trace.outChars !== "number" ||
			typeof trace.inChars !== "number" || typeof trace.inTokens !== "number") return;
		const key = `${event.toolName}:${session}:${event.toolCallId}`;
		const query = () => {
			const last = ctx.sessionManager.getBranch().findLast(entry =>
				entry.type === "message" && entry.message.role === "user" && !entry.message.synthetic);
			if (last?.type !== "message" || last.message.role !== "user") return "";
			const content = last.message.content;
			return typeof content === "string" ? content : content.flatMap(b => b.type === "text" ? [b.text] : []).join("\n");
		};
		const original = trace.original;
		const step = trace.steps[0];
		if (event.toolName === "read" || event.toolName === "grep") {
			if (!available() || event.isError || trace.steps.length !== 1 || (step !== "outline" && step !== "window") ||
				block.text.length !== trace.outChars || !record(original) || original.shapedUrl || original.windows ||
				!Array.isArray(original.map) || typeof original.url !== "string" || !/^local:\/\/\d+\.log$/.test(original.url) ||
				!record(trace.request) || typeof trace.request.task !== "string" || typeof original.heat !== "string" ||
				(event.toolName === "read" && (typeof event.input.path !== "string" || /:raw\b/.test(event.input.path)))) return;
			const view = sourceView(event.toolName, block.text, { url: original.url, map: original.map, heat: original.heat });
			if (view && await ctx.sessionManager.getArtifactPath(original.url.slice(8, -4)) &&
				session === ctx.sessionManager.getSessionId() && active()) {
				const counter = tokenizer ??= new Tokenizer();
				if (counter.countTokens(view) < Math.min(trace.outTokens, counter.countTokens(block.text))) {
					save(key, block.text, view, JSON.stringify(event.input));
				}
			}
			return;
		}
		if (event.toolName !== "bash") return;
		const command = event.input.command;
		if (typeof command !== "string" || Boolean(event.isError) !== Boolean(details.exitCode)) return;
		const testRun = /\b(?:pytest|py\.test|run_tests\.sh)\b/.test(command);
		const failedTest = event.isError && testRun;
		if (step === "none" && available() && trace.steps.length === 1 && !original && trace.inChars === block.text.length &&
			trace.outChars === block.text.length && trace.inTokens === trace.outTokens && !trace.cappedTokens &&
			(command === "" || testRun)) {
			const status = typeof details.exitCode === "number" ? `[exit code ${details.exitCode}]` : "";
			const view = failureView(block.text, query(), status, "");
			if (!view) return;
			const counter = tokenizer ??= new Tokenizer();
			if (counter.countTokens(view) + 16 >= trace.outTokens || counter.countTokens(block.text) !== trace.outTokens) return;
			let ref: string | undefined;
			try {
				ref = await ctx.sessionManager.saveArtifact(block.text);
			} catch (error) {
				if (!(error instanceof Error)) throw error;
				console.warn(`[sunbeam] ${error.name}; retaining the original test log`);
				return;
			}
			if (session === ctx.sessionManager.getSessionId() && active() && ref && /^\d{1,12}$/.test(ref)) {
				save(key, block.text, `${view}local://${ref}.log`, command);
			}
			return;
		}
		const window = step === "window" || (failedTest && step === "lines");
		const widthCut = (window || step === "tests") && trace.steps.at(-1) === "lines" && trace.steps.length <= 2;
		if (trace.steps.length !== 1 && !widthCut) return;
		if (step === "window" && (!record(trace.request) || trace.request.source !== command)) return;
		const search = window && !event.isError && /^\s*rg\s+/.test(command);
		if (!window && (!event.isError || !details.exitCode || trace.steps[0] !== "tests")) return;
		if (!record(original) || original.shapedUrl || !Array.isArray(original.map) || typeof original.url !== "string" ||
			original.windows) return;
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
		// The width pass saves the already folded test text under a separate ID.
		// Only the original in the trace is authoritative; never follow the printed footer.
		if (!window && widthCut && (original.map.at(-1) !== null || !/^\[cut: local:\/\/\d+\.log\]$/.test(shown.at(-1) ?? ""))) return;
		if (!window && !widthCut && original.map.at(-1) === null) return;
		const clipped = widthCut ? new Set<number>() : undefined;
		const visible = visibleLines(lines, shown, { map: original.map, window }, clipped);
		if (!visible) return;
		const header = { status: hasStatus ? shown[0] : "", url: original.url, search };
		const counter = tokenizer ??= new Tokenizer();
		if (search && !widthCut) {
			const request = trace.request;
			if (!available() || !record(request) || typeof request.task !== "string" || typeof original.heat !== "string" ||
				lines.length > 1024 || block.text.length > 8192) return;
			const compact = compactPaths(block.text);
			if (!compact) return;
			const files = new Set(lines.filter(Boolean).map(line => line.split(":", 1)[0]));
			const order = files.size < 2 || files.size > 8 ? [] : recoveryOrder(lines, request.task, original.heat, visible);
			const keep = new Set(visible);
			// Buy complete lines exclusively with savings from repeated paths. Never evict a hit.
			const limit = Math.min(trace.outTokens, counter.countTokens(block.text));
			let best: string | undefined;
			for (const i of order.slice(0, 8)) {
				if (visible.has(i) || !/^[^:\n]+:\d+:/.test(lines[i]) || /:\/\/|[\x00-\x08\x0b-\x1f]/.test(lines[i])) continue;
				keep.add(i);
				const next = compactPaths(render(lines, keep, header));
				if (next && counter.countTokens(next) < limit) best = next;
				else keep.delete(i);
				if (best) break;
			}
			const source = best ?? compact;
			const cost = counter.countTokens(source);
			const shorter = searchView(source);
			if (shorter && counter.countTokens(shorter) < Math.min(cost, limit)) save(key, block.text, shorter, command);
			else if (cost < limit) save(key, block.text, source, command);
			return;
		}
		const tokenLimit = trace.outTokens;
		const suffix = block.text.slice(trace.outChars);
		const fullLimit = counter.countTokens(block.text);
		const fits = (body: string) => counter.countTokens(body) <= Math.min(tokenLimit, fullLimit) &&
			(!suffix || counter.countTokens(body + suffix) <= fullLimit);
		if (window && available() && failedTest && hasStatus && (widthCut || /^\s*(?:ba)?sh\s+-(?:l?c|cl)\s/.test(command))) {
			const text = failureView(raw, query(), header.status, header.url);
			if (text && fits(text)) {
				save(key, block.text, text + suffix, command);
				return;
			}
		}
		if (clipped) {
			if (!clipped.size || lines.length > 1024) return;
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
				// Keep the failing test ID literal. Reclaim echoed warning source
				// snippets before formatting so all offsets and references stay valid.
				if (!fits(body) && !window && pairs.size) {
					const keep = new Set(visible);
					let warnings = false;
					for (const [i, line] of lines.entries()) {
						if (/^=+ .+ =+$/.test(line)) warnings = /^=+ warnings summary =+$/.test(line);
						if (warnings && /^    \S/.test(line) && /^  \S.*:\d+: \w*Warning:/.test(lines[i - 1])) keep.delete(i);
					}
					body = format(keep, pairs);
				}
				if (!fits(body)) return;
			}
			save(key, block.text, body + suffix, command);
			return;
		}
		const selection = event.isError ? await testEvidence(lines, visible, {
			score,
			window,
			query,
			heat: typeof original.heat === "string" ? original.heat : "",
			fits: keep => fits(render(lines, keep, header)),
			fitsDense: keep => fits(render(lines, keep, { ...header, dense: true })),
		}) : undefined;
		if (session !== ctx.sessionManager.getSessionId() || !active()) return;
		// Group only the model's view. The tool_result and its source map stay literal.
		const projectWindow = (keep: ReadonlySet<number>, before: string, budget: number) => {
			if (!available()) return;
			let format: WindowFormat | undefined;
			const total = suffix ? counter.countTokens(before) : budget;
			const within = (body: string) => counter.countTokens(body) <= budget &&
				(!suffix || counter.countTokens(body + suffix) <= total);
			let grouped = event.isError && command && lines.some(line => line.startsWith("FAILED "))
				? groupFailures(lines, visible, keep, header.status, header.url, within) : undefined;
			if (!grouped && (window || testRun) && lines.length <= 1024) {
				const plain = windowFormat(lines, header.status, header.url);
				if (!plain) return;
				format = plain;
				const propose = (positions: ReadonlySet<number>) => {
					const body = plain(positions);
					return within(body) ? body : undefined;
				};
				grouped = shellGaps(lines, keep, propose) ?? traceBundles(lines, keep, propose) ??
					pytestWindows(lines, keep, propose, query());
			}
			if (!window && testRun && lines.length <= 1024 && hasStatus &&
				!/(?:local|ssh|proc|agent):\/\/|[\x00-\x08\x0b-\x1f\x7f-\x9f]|\[exit code\b/i.test(raw)) {
				const ceiling = grouped ? counter.countTokens(grouped) : budget;
				const withSuffix = suffix && grouped ? counter.countTokens(grouped + suffix) : total;
				const fitsView = (body: string) => counter.countTokens(body) <= ceiling &&
					(!suffix || counter.countTokens(body + suffix) <= withSuffix);
				const task = query();
				let view = initializer(lines, task, header.status, header.url, fitsView);
				if (view === undefined) {
					const plain = format ?? windowFormat(lines, header.status, header.url);
					view = reportBlocks(lines, keep, plain, fitsView) ?? traceTail(lines, keep, plain, fitsView) ??
						testEvents(lines, task, header.status, header.url, plain, fitsView);
				}
				if (view && fitsView(view)) grouped = view;
			}
			if (grouped) save(key, before, grouped + suffix, command);
		};
		if (!selection) return projectWindow(visible, block.text, Math.min(tokenLimit, fullLimit));
		const selected = new Set(selection.keep);
		const ranked = selection.additions !== undefined;
		const format = { ...header, dense: ranked && !lines.some(line => /^…\d+…$/.test(line)) };
		// Only spend savings from verified progress and gap markers. Keep each exact spill range.
		for (const i of selection.additions ?? []) {
			selected.add(i);
			if (!fits(render(lines, selected, format))) selected.delete(i);
		}
		if (ranked && selected.size === visible.size && [...selected].every(i => visible.has(i))) {
			return projectWindow(visible, block.text, Math.min(tokenLimit, fullLimit));
		}
		const geometry: { map: Position[]; kept: [number, number][]; why: string } = { map: [], kept: [], why: "" };
		const body = render(lines, selected, format, geometry);
		const outTokens = counter.countTokens(body);
		const text = body + suffix;
		if (outTokens > tokenLimit || counter.countTokens(text) > fullLimit) return;
		projectWindow(selected, text, outTokens);
		const spotlight = { ...trace, steps: [...trace.steps, ranked ? "diagnostics-ranked" : "diagnostics"], outChars: body.length, outTokens,
			savedTokens: (typeof trace.plainTokens === "number" ? trace.plainTokens : trace.inTokens) - outTokens,
			original: { ...original, ...geometry } };
		return { content: [{ ...block, text }], details: { ...details, spotlight } };
	});
}

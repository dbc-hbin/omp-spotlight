import { Tokenizer, type SessionMessageEntry } from "@oh-my-pi/pi-agent-core";
import type { ContextEvent, ExtensionAPI, SessionEntry } from "@oh-my-pi/pi-coding-agent";
import { nativeScores, type WindowsWorker } from "./native";
import { select, type Source } from "./select";
import { registerOutput } from "./output";

type Message = ContextEvent["messages"][number];
type Result = Extract<Message, { role: "toolResult" }>;
type Assistant = Extract<Message, { role: "assistant" }>;
type Note = Result & { content: [Extract<Result["content"][number], { type: "text" }>] };

function text(message: Extract<Message, { role: "user" | "toolResult" }>) {
	return typeof message.content === "string" ? message.content : message.content.flatMap(block =>
		block.type === "text" ? [block.text] : []).join("\n");
}

function trimmed(message: Message): message is Note {
	return message.role === "toolResult" && !message.isError && !message.useless &&
		message.content.length === 1 && message.content[0].type === "text" && !message.content[0].textSignature &&
		(message.compactedAt !== undefined || message.prunedAt !== undefined || message.collapsedStub === true);
}

// Never follow a link in untrusted tool output. Require a branch-local OMP edit for this exact entry.
function indexBranch(branch: readonly SessionEntry[], visible: ReadonlyMap<string, Note>, tokenizer: Tokenizer) {
	const edits = new Map<string, { call: string; shown: string; callDebt: number }>();
	const assistants = new Map<string, Assistant>();
	const inputs = new Map<string, string>();
	for (const entry of branch) {
		if (entry.type === "message" && entry.message.role === "assistant") {
			for (const call of entry.message.content) {
				if (call.type !== "toolCall") continue;
				if (visible.has(call.id)) assistants.set(entry.id, entry.message);
				else if (call.name !== "edit" && call.name !== "write") continue;
				const path = call.arguments?.path ?? call.arguments?.command;
				if (typeof path === "string") inputs.set(call.id, path.replace(/^view /, "").split(" [")[0].slice(0, 256));
			}
			continue;
		}
		if (entry.type !== "custom" || entry.customType !== "shake-delta-v1") continue;
		const data: unknown = entry.data;
		if (!data || typeof data !== "object" || !("ops" in data) || !Array.isArray(data.ops)) continue;
		for (const op of data.ops) {
			if ((op?.kind !== "toolResult" && op?.kind !== "toolExchange") || !visible.has(op.toolCallId) ||
				typeof op.entryId !== "string" || typeof op.replacement !== "string") continue;
			let shown = op.replacement;
			let callDebt = 0;
			if (op.kind === "toolExchange") {
				const link = /— recover: (\S+)/.exec(shown)?.[1];
				shown = `[collapsed 1 tool call (${op.toolName})${link ? ` — recover: ${link}` : ""}]`;
				// OMP prices a collapsed exchange at a flat rate. Subtract the real argument
				// savings from the promised savings, then price the surviving note below.
				const assistant = assistants.get(op.assistantId);
				const call = assistant?.content.find(b => b.type === "toolCall" && b.id === op.toolCallId);
				if (!assistant || call?.type !== "toolCall" || !Number.isSafeInteger(op.callTokens) ||
					!Number.isSafeInteger(op.replacementTokens)) continue;
				const full = tokenizer.countMessage({ ...assistant, content: [call] });
				const stub = tokenizer.countMessage({ ...assistant, content: [{ ...call, arguments: {} }] });
				callDebt = op.callTokens - op.replacementTokens - (full - stub);
			}
			edits.set(op.entryId, { call: op.toolCallId, shown, callDebt });
		}
	}
	return { inputs, edits };
}

function sources(branch: readonly SessionEntry[], visible: Map<string, Note>, tokenizer: Tokenizer,
	{ inputs, edits } = indexBranch(branch, visible, tokenizer)) {
	const documents: Source[] = [];
	const bases = new Map<string, Result>();
	const changes = new Map<string, Result["content"]>();
	const modified = new Set<string>();
	let remaining = 3000;
	let debt = 0;
	let saved = 0;
	let bonus = 0;
	for (let i = branch.length - 1; i >= 0 && remaining && documents.length < 48; i--) {
		const entry = branch[i];
		if (entry.type !== "message" || entry.message.role !== "toolResult") continue;
		const original = entry.message;
		const call = original.toolCallId;
		const path = inputs.get(call);
		if (original.toolName === "edit" || original.toolName === "write") {
			if (!original.isError && path) modified.add(path);
			continue;
		}
		if (path && modified.has(path)) continue;
		const current = visible.get(call);
		const edit = edits.get(entry.id);
		if (!current || edit?.call !== call || current.timestamp !== original.timestamp ||
			current.toolName !== original.toolName || original.isError || original.useless ||
			current.content[0].text !== edit.shown) continue;
		visible.delete(call);
		const body = text(original);
		const { shown } = edit;
		if (body === shown || !body || body.length > 250_000) continue;
		const lines = body.split("\n", remaining);
		remaining -= lines.length;
		const doc = { call, shown, lines, path: path ?? original.toolName,
			search: original.toolName === "grep" || original.toolName === "search" };
		documents.push(doc);
		const note = compactNote(doc, current.toolName);
		bases.set(call, current);
		if (note === shown && !current.collapsedStub) continue;
		const before = tokenizer.countMessage(current);
		if (current.collapsedStub) debt += Math.max(0, edit.callDebt + before);
		const next: Result = { ...current, content: [{ ...current.content[0], text: note }] };
		const gain = before - tokenizer.countMessage(next);
		if (gain <= 0) continue;
		saved += gain;
		// Keep the URL and region number intact; only drop their framing punctuation.
		const shorter = note.replace(/(^|\n)… (local:\/\/\d+\.log)(?: \((region \d+)\))?$/,
			(_, start, url, region) => start + url + (region ? ` ${region}` : ""));
		let base = next;
		if (shorter !== note) {
			const compact: Result = { ...current, content: [{ ...current.content[0], text: shorter }] };
			const credit = before - gain - tokenizer.countMessage(compact);
			if (credit > 0) {
				bonus += credit;
				base = compact;
			}
		}
		bases.set(call, base);
		changes.set(call, base.content);
	}
	return { docs: documents.reverse(), bases, changes, debt, tokens: saved - debt, bonus };
}

// The planner's soft target isn't exposed. Reuse only tokens released by shortening its own notes.
// Keep every source line, omission location and recovery address, including region selectors.
function compactNote(doc: Source, toolName: string) {
	const parts = doc.shown.split("\n");
	const footer = parts.pop() ?? "";
	const note = /^\[(?:collapsed 1 tool call \([^)]*\)|shaken ~\d+ tokens|… \d+ lines? compacted \(~\d+ tokens\))(?: — recover: (local:\/\/\d+\.log(?: \(region \d+\))?))?\]$/.exec(footer);
	if (!note) return doc.shown;
	// In a numbered view the tool identity and path are repeated by the renderer.
	// Only elide a verbatim envelope; never infer a path from tool text.
	if (parts[0] === `Execution output of [${toolName}]:` && parts[0] === doc.lines[0]) {
		parts.shift();
		const path = /^Here's the result of running `cat -n` on the file: (.+):$/.exec(parts[0])?.[1];
		if (path && parts[0] === doc.lines[1] && path.replace(/^\.\//, "") === doc.path.replace(/^\.\//, "")) {
			parts[0] = `${path}:`;
		}
	}
	if (parts.length && !doc.lines.some(line => /^… \[\d+ lines? omitted\]$/.test(line))) {
		for (let i = 0; i < parts.length; i++) parts[i] = parts[i].replace(/^… \[(\d+) lines? omitted\]$/, "…$1…");
	}
	parts.push(note[1] ? `… ${note[1]}` : "[…]");
	return parts.join("\n");
}

async function project(query: string, { docs, bases, changes, debt, tokens, bonus }: ReturnType<typeof sources>,
	budget: number, tokenizer: Tokenizer, worker?: WindowsWorker) {
	if (tokens <= 0) return debt ? changes : undefined;
	function append(call: string, extra: string): Result {
		const base = bases.get(call);
		if (!base) throw new Error("Missing recall source");
		return extra ? { ...base, content: [...base.content, { type: "text", text: extra }] } : base;
	}
	const lines = await select(query, docs, {
		budget, tokens, bonus, worker,
		cost: (call, extra) => tokenizer.countMessage(append(call, extra)),
	});
	if (!lines.size && !debt) return;
	for (const [call, extra] of lines) changes.set(call, append(call, extra).content);
	return changes;
}

export default function recall(pi: ExtensionAPI) {
	registerRecall(pi);
}

function recallBudget() {
	const bytes = Math.min(768, Number(process.env.OMP_RECALL_MAX_BYTES ?? 768));
	return Number.isSafeInteger(bytes) && bytes >= 2 ? bytes : 0;
}

/** Use the actual in-memory SDK replacements as evidence, without writing a session delta. */
export function recallProjection(
	{ original, compacted }: { readonly original: readonly SessionMessageEntry[]; readonly compacted: readonly SessionMessageEntry[] },
	query: string, tokenizer: Tokenizer,
) {
	const budget = recallBudget();
	if (!budget) return;
	const visible = new Map<string, Note>();
	const edits: ReturnType<typeof indexBranch>["edits"] = new Map();
	for (const [i, entry] of compacted.entries()) {
		const current = entry.message;
		const source = original[i];
		if (!trimmed(current) || source.id !== entry.id || source.message.role !== "toolResult" ||
			source.message.toolCallId !== current.toolCallId) continue;
		visible.set(current.toolCallId, current);
		edits.set(entry.id, { call: current.toolCallId, shown: current.content[0].text, callDebt: 0 });
	}
	if (!visible.size) return;
	const { inputs } = indexBranch(original, visible, tokenizer);
	return project(query.trim().slice(-3000), sources(original, visible, tokenizer, { inputs, edits }), budget, tokenizer);
}

export function registerRecall(pi: ExtensionAPI, worker?: WindowsWorker) {
	if (worker) registerOutput(pi, { active: worker.active, score: input => nativeScores(input, worker) });
	// Only one projection per extension instance. Never share conversation material between sessions.
	let memo: { readonly key: string; readonly result: ReturnType<typeof project> } | undefined;
	const forget = () => { memo = undefined; };
	pi.on("session_clear", forget);
	pi.on("session_switch", forget);
	pi.on("session_shutdown", forget);
	pi.on("context", async ({ messages }, ctx) => {
		if (worker && !worker.active()) return forget();
		const user = messages.findLast(m => m.role === "user");
		if (!user) return;
		const query = text(user).trim().slice(-3000);
		if (!query) return;
		const tools = messages.filter(trimmed);
		if (!tools.length) return;
		const budget = recallBudget();
		if (!budget) return;
		const manager = ctx.sessionManager;
		const leaf = manager.getLeafId();
		const session = manager.getSessionId();
		const key = Bun.SHA256.hash(JSON.stringify([session, leaf, query, budget, ctx.model?.id, ctx.model?.tokenizer,
			tools.map(m => [m.toolCallId, m.toolName, m.timestamp, m.collapsedStub, Bun.SHA256.hash(m.content[0].text, "hex")])]), "hex");
		if (memo?.key !== key) {
			const visible = new Map(tools.map(m => [m.toolCallId, m]));
			if (visible.size !== tools.length) return forget();
			const tokenizer = new Tokenizer(ctx.model);
			const plan = sources(manager.getBranch(), visible, tokenizer);
			memo = { key, result: project(query, plan, budget, tokenizer, worker) };
		}
		const pending = memo;
		const result = await pending.result;
		if (worker && !worker.active()) return forget();
		if (!result || pending !== memo || manager.getSessionId() !== session || manager.getLeafId() !== leaf) return;
		return { messages: messages.map(m => {
			const content = trimmed(m) && result.get(m.toolCallId);
			return content ? { ...m, content } : m;
		}) };
	});
}

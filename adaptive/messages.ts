import type { SessionMessageEntry, Tokenizer } from "@oh-my-pi/pi-agent-core";
import type { ContextEvent } from "@oh-my-pi/pi-coding-agent";

type Message = ContextEvent["messages"][number];
type Assistant = Extract<Message, { role: "assistant" }>;
type Call = Extract<Assistant["content"][number], { type: "toolCall" }>;
type Pair = { readonly assistant: Assistant; readonly call: Call };

function command(call: Call) {
	const args = call.arguments;
	if (args.masked || args.secret || args.secrets) return;
	if (typeof args.command === "string") return args.command;
	if (call.name === "read" && typeof args.path === "string") return `view ${args.path}`;
	if (call.name === "grep" || call.name === "search" || call.name === "find") {
		const query = args.pattern ?? args.query;
		if (typeof query === "string") return `${call.name} ${query}`;
	}
}

function protectedResult(message: Extract<Message, { role: "toolResult" }>) {
	const { details } = message;
	return message.isError || message.useless || message.providerMetadata || message.collapsedStub ||
		message.compactedAt !== undefined || message.prunedAt !== undefined ||
		(details && typeof details === "object" && (("masked" in details && details.masked) ||
			("redacted" in details && details.redacted) || ("outputIncomplete" in details && details.outputIncomplete)));
}

/** The training view contains one task and one call per result. Only its result positions
 * are mapped back: user messages, parallel call blocks and assistant prose stay intact. */
export function prepare(messages: readonly Message[], tokenizer: Tokenizer, target: number, total?: number) {
	const user = messages.findLast(message => message.role === "user");
	if (!user) return;
	const task = typeof user.content === "string" ? user.content :
		user.content.flatMap(block => block.type === "text" ? [block.text] : []).join("\n");
	if (!task.trim()) return;
	const duplicate = new Set<string>();
	const calls = new Set<string>();
	const results = new Set<string>();
	for (const message of messages) {
		if (message.role === "assistant") {
			for (const block of message.content) {
				if (block.type !== "toolCall") continue;
				if (calls.has(block.id)) duplicate.add(block.id);
				calls.add(block.id);
			}
		} else if (message.role === "toolResult") {
			if (results.has(message.toolCallId)) duplicate.add(message.toolCallId);
			results.add(message.toolCallId);
		}
	}
	const entries: SessionMessageEntry[] = [];
	const positions: number[] = [];
	const pending = new Map<string, Pair>();
	function push(message: SessionMessageEntry["message"]) {
		const n = entries.length;
		entries.push({ type: "message", id: String(n), parentId: n ? String(n - 1) : null,
			timestamp: new Date(message.timestamp).toISOString(), message });
	}
	push({ role: "user", content: [{ type: "text", text: task }], timestamp: user.timestamp });
	let available = 0;
	for (const [index, message] of messages.entries()) {
		if (message.role === "user") pending.clear();
		if (message.role === "assistant") {
			for (const call of message.content) {
				if (call.type === "toolCall" && !duplicate.has(call.id)) pending.set(call.id, { assistant: message, call });
			}
		}
		if (message.role !== "toolResult" || protectedResult(message)) continue;
		const pair = pending.get(message.toolCallId);
		if (!pair || pair.call.name !== message.toolName || message.content.length !== 1) continue;
		const block = message.content[0];
		if (block.type !== "text" || block.textSignature || !block.text) continue;
		const value = command(pair.call);
		if (value === undefined) continue;
		push({ ...pair.assistant, content: [{ ...pair.call, arguments: { command: value } }] });
		push(message);
		positions.push(index);
		available += tokenizer.countMessage(message);
	}
	const savings = (total ?? tokenizer.countMessages(messages)) - target;
	if (positions.length < 2 || savings <= 0 || available <= savings) return;
	const before = entries.reduce(
		(sum, entry) => sum + (entry.message.role === "toolResult" ? 0 : tokenizer.countMessage(entry.message)),
		available,
	);
	return { entries, positions, task, targetTokens: before - savings };
}

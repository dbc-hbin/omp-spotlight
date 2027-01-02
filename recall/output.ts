import { Tokenizer } from "@oh-my-pi/pi-agent-core";
import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";
import { nativeScores } from "./native";
import { compactPaths } from "./prefix";
import { registerRestore, type OutputRoute } from "./restore";

export function registerMacOutput(pi: ExtensionAPI, enabled: () => boolean, medium: () => boolean) {
	registerOutput(pi, {
		active: () => enabled() && process.env.PI_SPOTLIGHT_EXPERIMENT === "1",
		score: async input => medium() ? nativeScores(input) : undefined,
	});
}

export function registerOutput(pi: ExtensionAPI, route: OutputRoute) {
	// Never persist recovered text or evict an earlier projection from an active prompt prefix.
	const restored = new Map<string, { digest: string; text: string }>();
	const digest = (text: string, command: string) =>
		new Bun.SHA256().update(`${command.length}:`).update(command).update(text).digest("hex");
	let tokenizer: Tokenizer | undefined;
	registerRestore(pi, route, (id, before, text, command) => {
		if (restored.size >= 128) return;
		restored.set(id, { digest: digest(before, command), text });
	}, () => restored.size < 128);
	pi.on("session_switch", () => restored.clear());
	pi.on("session_clear", () => restored.clear());
	pi.on("session_shutdown", () => restored.clear());
	pi.on("context", ({ messages }, ctx) => {
		if (!route.active()) return;
		const commands = new Map<string, string>();
		const session = ctx.sessionManager.getSessionId();
		let changed = false;
		const projected = messages.map(message => {
			if (message.role === "assistant") {
				for (const call of message.content) {
					if (call.type !== "toolCall") continue;
					if (call.name === "read" || call.name === "grep") {
						if (restored.has(`${call.name}:${session}:${call.id}`)) commands.set(call.id, JSON.stringify(call.arguments));
						continue;
					}
					if (call.name !== "bash") continue;
					const command = call.arguments.command;
					if (typeof command === "string") commands.set(call.id, command);
				}
			}
			if (message.role !== "toolResult") return message;
			const { toolName } = message;
			if (toolName !== "bash" && toolName !== "read" && toolName !== "grep") return message;
			const command = commands.get(message.toolCallId);
			if (!commands.delete(message.toolCallId) || command === undefined ||
				message.useless || message.collapsedStub || message.compactedAt !== undefined ||
				message.prunedAt !== undefined || message.content.length !== 1 || message.providerMetadata) return message;
			const cached = restored.get(`${toolName}:${session}:${message.toolCallId}`);
			if (!cached && (toolName !== "bash" || message.isError || !/^\s*rg\s+/.test(command) ||
				/[\n;&|`]/.test(command.replace(/"[^"\n]*"|'[^'\n]*'/g, "")))) return message;
			const block = message.content[0];
			const details = message.details;
			if (block.type !== "text" || block.textSignature || !details || typeof details !== "object" || !("spotlight" in details)) return message;
			const trace = details.spotlight;
			if (!trace || typeof trace !== "object" || !("outChars" in trace) ||
				!("tool" in trace) || trace.tool !== toolName || !("steps" in trace) || !Array.isArray(trace.steps) ||
				"holdout" in trace ||
				"gated" in trace || "scoreFree" in trace) return message;
			if (cached) {
				if (trace.outChars !== block.text.length && toolName !== "bash") return message;
				if ("original" in trace && trace.original && typeof trace.original === "object" && "shapedUrl" in trace.original) return message;
				if (cached.digest !== digest(block.text, command)) return message;
				changed = true;
				return { ...message, content: [{ ...block, text: cached.text }] };
			}
			if (!("original" in trace) || !trace.original) return message;
			if (!trace.steps.includes("window") && !(message.isError && trace.steps.includes("tests"))) return message;
			if (trace.outChars !== block.text.length) return message;
			const text = compactPaths(block.text);
			if (!text) return message;
			const counter = tokenizer ??= new Tokenizer();
			if (counter.countTokens(text) >= counter.countTokens(block.text)) return message;
			changed = true;
			return { ...message, content: [{ ...block, text }] };
		});
		if (changed) return { messages: projected };
	});
}

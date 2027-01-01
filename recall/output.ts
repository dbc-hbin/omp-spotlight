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
	const restored = new Map<string, { digest: string; text: string; window: boolean }>();
	const digest = (text: string, command?: string) =>
		Bun.SHA256.hash(command === undefined ? text : JSON.stringify([command, text]), "hex");
	registerRestore(pi, route, (id, before, text, command) => {
		if (restored.size < 128) restored.set(id, { digest: digest(before, command), text, window: command !== undefined });
	});
	pi.on("session_switch", () => restored.clear());
	pi.on("session_clear", () => restored.clear());
	pi.on("session_shutdown", () => restored.clear());
	let tokenizer: Tokenizer | undefined;
	pi.on("context", ({ messages }, ctx) => {
		if (!route.active()) return;
		const commands = new Map<string, string>();
		let changed = false;
		const projected = messages.map(message => {
			if (message.role === "assistant") {
				for (const call of message.content) {
					if (call.type !== "toolCall" || call.name !== "bash") continue;
					const command = call.arguments.command;
					if (typeof command === "string") commands.set(call.id, command);
				}
			}
			if (message.role !== "toolResult" || message.toolName !== "bash") return message;
			const command = commands.get(message.toolCallId);
			if (!commands.delete(message.toolCallId) || command === undefined ||
				message.useless || message.collapsedStub || message.compactedAt !== undefined ||
				message.prunedAt !== undefined || message.content.length !== 1 || message.providerMetadata) return message;
			const cached = restored.get(`${ctx.sessionManager.getSessionId()}:${message.toolCallId}`);
			if (!cached?.window && (message.isError || !/^\s*rg\s+/.test(command) ||
				/[\n;&|`]/.test(command.replace(/"[^"\n]*"|'[^'\n]*'/g, "")))) return message;
			const block = message.content[0];
			const details = message.details;
			if (block.type !== "text" || block.textSignature || !details || typeof details !== "object" || !("spotlight" in details)) return message;
			const trace = details.spotlight;
			if (!trace || typeof trace !== "object" || !("outChars" in trace) ||
				!("tool" in trace) || trace.tool !== "bash" || !("steps" in trace) || !Array.isArray(trace.steps) ||
				!("original" in trace) || !trace.original || "holdout" in trace ||
				"gated" in trace || "scoreFree" in trace) return message;
			if (!trace.steps.includes("window") && !(message.isError && trace.steps.includes("tests"))) return message;
			if (!cached?.window && trace.outChars !== block.text.length) return message;
			const text = cached && cached.digest === digest(block.text, cached.window ? command : undefined)
				? cached.text : cached?.window ? undefined : compactPaths(block.text);
			if (!text) return message;
			const counter = tokenizer ??= new Tokenizer();
			const savings = counter.countTokens(block.text) - counter.countTokens(text);
			if (savings < 0 || (!cached?.window && !savings)) return message;
			changed = true;
			return { ...message, content: [{ ...block, text }] };
		});
		if (changed) return { messages: projected };
	});
}

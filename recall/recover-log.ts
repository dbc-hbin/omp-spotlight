import { channel } from "node:diagnostics_channel";
import type { LogPolicy } from "./diagnostics";
import { diagnosticScores } from "./log-head";
import { omissionRisk } from "./omission";

const decisions = channel("sunbeam:omission");
const words = (s: string) => new Set(s.toLowerCase().match(/[\p{L}\p{N}_]{3,}/gu));
const diagnostic = /^(?:E\s+|>\s+|[-+] |at |File "|(?:actual|expected|received|left|right):)|\b(?:failed|fatal|panic|traceback|assert\w*|\w*error|\w*exception|mismatch|denied|not found|timed out)\b/i;
const progress = /^(?:PASS\b|ok \d+\b|# Subtest:|duration_ms:|type: 'test'|[✓✔])|\bPASSED\s*\[|\b0 errors?$/i;
const unsafe = /:\/\/|[\x00-\x08\x0b-\x1f\x7f-\x9f]|^\s*\[exit code\b/;

// Risk is a call-level decision. The diagnostic head ranks lines only after a
// candidate fits alongside every already visible source position.
export async function recoverLog(lines: readonly string[], visible: ReadonlySet<number>, policy: LogPolicy) {
	const query = policy.query().trim().slice(0, 700);
	if (!query || lines.some(line => /^…\d+…$/.test(line))) return;
	if (policy.window && !lines.some(line => diagnostic.test(line.trim()))) return;
	const risk = omissionRisk(lines, visible, query);
	const route = policy.window ? "window" : "tests";
	decisions.publish({ route, risk });
	if (risk < 0.44) return;
	const terms = words(query);
	const shown = new Set(Array.from(visible, i => lines[i].trim()));
	const candidates: { readonly index: number; readonly relevance: number }[] = [];
	for (const [index, raw] of lines.entries()) {
		const line = raw.trim();
		if (visible.has(index) || raw.length > 512 || line.length < 3 || shown.has(line) ||
			unsafe.test(raw) || progress.test(line)) continue;
		const clue = diagnostic.test(line);
		const adjacent = diagnostic.test(lines[index - 1]?.trim() ?? "") || diagnostic.test(lines[index + 1]?.trim() ?? "");
		const shared = [...words(line)].filter(word => terms.has(word)).length;
		const heat = Number(policy.heat[index]) || 0;
		if (!clue && !adjacent && !shared && heat < 8) continue;
		candidates.push({ index, relevance: 3 * Number(clue) + Number(adjacent) + Math.min(shared, 3) + heat / 9 });
	}
	const viable: number[] = [];
	const proposal = new Set(visible);
	for (const { index } of candidates.sort((a, b) => b.relevance - a.relevance).slice(0, 32)) {
		proposal.add(index);
		if (policy.fitsDense(proposal)) viable.push(index);
		proposal.delete(index);
	}
	if (!viable.length) return;
	const batch = new Set<number>();
	let chars = 0;
	// Match the neighborhood used to fit the diagnostic head. A tiny batch
	// containing only suspected errors loses the within-log score contrast.
	for (const offset of [0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6]) {
		for (const i of viable) {
			const index = i + offset;
			const line = lines[index];
			if (batch.size === 48 || batch.has(index) || !line?.trim() || line.length > 512 ||
				chars + line.length > 5000 || unsafe.test(line)) continue;
			batch.add(index);
			chars += line.length;
		}
	}
	const order = [...batch].sort((a, b) => a - b);
	const input = order.map(i => lines[i]);
	const prior = await policy.score({ domain: "code", lines: input, query });
	if (!prior) return;
	const scores = diagnosticScores(input, query, prior);
	const additions = order.map((index, j) => ({ index, score: scores[j] }))
		.filter(c => viable.includes(c.index) && c.score >= 0.3)
		.sort((a, b) => b.score - a.score).map(c => c.index);
	if (additions.length) return { keep: visible, additions };
}

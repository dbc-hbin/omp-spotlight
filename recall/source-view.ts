interface SourceTrace {
	readonly url: string;
	readonly map: readonly unknown[];
	readonly heat: string;
}

// Select from OMP's visible rows only. Gap coordinates refer to the original artifact,
// not to the much shorter body of an outline (or grep's own source line numbers).
export function sourceView(tool: "read" | "grep", text: string, { url, map, heat }: SourceTrace) {
	const lines = text.split("\n");
	if (!heat || lines.length !== map.length || !/^[0-9-]+$/.test(heat)) return;
	const output: string[] = [];
	let previous = 0;
	let next = 1;
	let hot = false;
	for (const [i, value] of map.entries()) {
		const line = lines[i];
		if (value === null && i === map.length - 1 && line === `[cut: ${url}]`) continue;
		if (Array.isArray(value)) {
			const [first, last] = value;
			if (value.length !== 2 || first !== next || !Number.isSafeInteger(last) || last < first) return;
			next = last + 1;
			continue;
		}
		if (value !== next++ || typeof value !== "number") return;
		const score = heat.charCodeAt(value - 1) - 48;
		const code = tool === "grep" ? line.replace(/^[* >→]?\s*\d+\s*[|\t:]\s*/, "") : line;
		const heading = tool === "grep" && /^(?:#{1,2} |More than \d+ matches)/.test(line);
		const fact = /[=:<>]/.test(code) && /[\d"'`]/.test(code) && !/^\s*(?:import\b|from\b|#|\/\/)/.test(code);
		if (!heading && (!code.trim() || code === "..." || (score < 8 && !(score >= 6 && fact)))) continue;
		if (score >= 8 && !heading) hot = true;
		if (value > previous + 1) output.push(`…${value - previous - 1}…`);
		output.push(line);
		previous = value;
	}
	if (!hot || next !== heat.length + 1) return;
	if (heat.length > previous) output.push(`…${heat.length - previous}…`);
	output.push(`[cut: ${url}]`);
	return output.join("\n");
}

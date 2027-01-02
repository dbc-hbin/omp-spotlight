// Input is OMP's validated rg window after compactPaths. A gap counts result
// rows, not file lines, so the next hit always keeps its own source number.
export function searchView(text: string): string | undefined {
	const rows = text.split("\n");
	let file: string | undefined;
	let next = 1;
	if (rows[0] !== "[exit code 0]" || !/^\[cut: local:\/\/\d+\.log\]$/.test(rows.at(-1) ?? "")) return;
	for (let i = 1; i < rows.length - 1; i++) {
		const line = rows[i];
		const gap = /^… \[(\d+)-(\d+)\]$/.exec(line);
		if (gap) {
			const end = Number(gap[2]);
			if (Number(gap[1]) !== next || !Number.isSafeInteger(end) || end < next) return;
			rows[i] = `…${end - next + 1}…`;
			next = end + 1;
			continue;
		}
		const hit = /^(?:(\/?(?:[\p{L}\p{M}\p{N}._@+-]+\/)*[\p{L}\p{M}\p{N}._@+-]+):)?[1-9]\d*:/u.exec(line);
		if (!hit) {
			if (line || i !== rows.length - 2) return;
			continue;
		}
		const path = hit[1];
		if (!path && !file) return;
		// Exactly one space replaces the last colon; source indentation is untouched.
		const from = path && path === file && (path.includes("/") || path.includes(".")) ? path.length + 1 : 0;
		rows[i] = line.slice(from, hit[0].length - 1) + " " + line.slice(hit[0].length);
		if (path) file = path;
		next++;
	}
	return rows.join("\n");
}

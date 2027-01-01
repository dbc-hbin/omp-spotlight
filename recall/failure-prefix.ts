const failure = /^(FAILED \/?(?:[\w.@+-]+\/)*[\w.@+-]+\.py::)([A-Za-z_]\w*::)?[A-Za-z_]\w*(?:\[.*\])?(?: - .*)?$/;
const unsafe = /:\/\/|[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u;

export function groupFailures(lines: readonly string[], visible: ReadonlySet<number>, keep: ReadonlySet<number>,
	status: string, url: string, fits: (body: string) => boolean): string | undefined {
	for (const i of visible) if (!keep.has(i)) return;
	if (lines.some(line => /^\s*(?:\[prepend to next\b|…\d+…\s*$)/.test(line))) return;
	const records = lines.map(line => unsafe.test(line) ? null : failure.exec(line));
	const rows = [...lines];
	const additions: number[] = [];
	for (let i = 0; i < lines.length;) {
		if (!records[i]) {
			i++;
			continue;
		}
		// File changes can occur inside a single pytest summary. Never cross a non-failure.
		const start = i;
		let grouped = false;
		for (let record = records[i]; record; record = records[i]) {
			const first = i++;
			if (!visible.has(first)) continue;
			const [, file, suite] = record;
			let shared = suite;
			while (records[i]?.[1] === file && visible.has(i)) {
				if (records[i]?.[2] !== suite) shared = "";
				i++;
			}
			const prefix = file + (shared ?? "");
			const count = i - first;
			if (count < 2) continue;
			const header = `[prepend to next ${count} lines] ${prefix}\n`;
			for (let j = first; j < i; j++) rows[j] = lines[j].slice(prefix.length);
			rows[first] = header + rows[first];
			grouped = true;
		}
		if (grouped) {
			for (let j = start; j < i; j++) if (!keep.has(j)) additions.push(j);
		}
	}
	if (!additions.length) return;

	function attempt(count: number) {
		const extra = new Set(additions.slice(0, count));
		const text = [status];
		for (let i = 0; i < rows.length;) {
			if (keep.has(i) || extra.has(i)) text.push(rows[i++]);
			else {
				const start = i;
				while (i < rows.length && !keep.has(i) && !extra.has(i)) i++;
				text.push(`…${i - start}…`);
			}
		}
		text.push(url);
		const body = text.join("\n");
		if (fits(body)) return body;
	}

	const all = attempt(additions.length);
	if (all) return all;
	// Approximate cost by length, but accept only a measured fit. Probe logarithmically.
	additions.sort((a, b) => lines[a].length - lines[b].length);
	let best: string | undefined;
	let low = 1;
	let high = additions.length - 1;
	while (low <= high) {
		const count = Math.floor((low + high) / 2);
		const body = attempt(count);
		if (body) {
			best = body;
			low = count + 1;
		} else high = count - 1;
	}
	return best;
}

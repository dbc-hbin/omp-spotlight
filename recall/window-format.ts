import { progressTable } from "./progress-table";

export type WindowFormat = (positions: ReadonlySet<number>, pairs?: ReadonlyMap<number, string>) => string;

// A reference always names earlier, already included source lines (one-based).
// Never refer through a gap or to an artifact the model would have to open.
export function windowFormat(lines: readonly string[], status: string, url: string): WindowFormat | undefined {
	if (lines.some(line => /^(?:…\d+…?$|↺\d|\[prepend to next |\[.*→%\d+\]$|"_ "×\d+$|E   \[index,left,right\])|::test_\{|×\d+(?:[,}]|$)/.test(line))) return;
	const prior = new Map<string, number[]>();
	const matches = lines.map((line, i) => {
		const offsets = prior.get(line) ?? [];
		const earlier = offsets.slice(-8);
		offsets.push(i);
		prior.set(line, offsets);
		return earlier;
	});
	return (positions: ReadonlySet<number>, pairs?: ReadonlyMap<number, string>) => {
		const keep = new Set(positions);
		// Restoring a blank separator is cheaper than marking a single-line gap.
		for (const i of positions) if (lines[i + 1] === "" && positions.has(i + 2)) keep.add(i + 1);
		const text = status ? [status] : [];
		for (let i = 0; i < lines.length;) {
			if (!keep.has(i)) {
				const start = i;
				while (i < lines.length && !keep.has(i)) i++;
				text.push(`…${i - start}…`);
				continue;
			}
			const comparison = pairs?.get(i);
			if (comparison) {
				text.push(comparison);
				i += 3;
				continue;
			}
			const table = progressTable(lines, i, keep) ?? outcomeGroup(lines, i, keep);
			if (table) {
				text.push(table.text);
				i = table.end;
				continue;
			}
			let length = 0;
			let source = 0;
			for (const j of matches[i]) {
				let n = 0;
				while (j + n < i && keep.has(j + n) && keep.has(i + n) && lines[j + n] === lines[i + n]) n++;
				if (n > length) {
					source = j + 1;
					length = n;
				}
			}
			const line = lines[i];
			if (length > 1 || (length === 1 && line.length >= 24)) {
				text.push(length === 1 ? `↺${source}` : `↺${source}:${source + length - 1}`);
				i += length;
			} else {
				text.push(/^(?:_ ){10,}$/.test(line) ? `"_ "×${line.length / 2}` : line);
				i++;
			}
		}
		text.push(url);
		return text.join("\n");
	};
}

function outcomeGroup(lines: readonly string[], start: number, keep: ReadonlySet<number>) {
	const prefix = /^(?:PASSED |FAILED )?[\w./+-]+\.py::(?:\w+::)*test_/.exec(lines[start])?.[0];
	if (!prefix) return;
	let end = start;
	while (keep.has(end) && lines[end].startsWith(prefix)) end++;
	if (end - start < 3) return;
	const names = lines.slice(start, end).map(line => line.slice(prefix.length));
	if (names.every(name => /^\w+$/.test(name))) {
		const entries: string[] = [];
		for (let i = 0; i < names.length;) {
			const first = i++;
			while (names[i] === names[first]) i++;
			entries.push(names[first] + (i - first === 1 ? "" : `×${i - first}`));
		}
		return { text: `${prefix}{${entries.join(",")}}`, end };
	}
	return { text: `[prepend to next ${names.length} lines] ${prefix}\n${names.join("\n")}`, end };
}

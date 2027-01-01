const progress = /^([\w./-]*\/)?([\w-]+)\.py ([.EFsxX]+) +\[([ \d]{3})%\]$/;

// [tests/test_{}.py→%79] declares a filename template and right-aligned
// percent column. The first result flag separates the stem from the run.
export function progressTable(lines: readonly string[], start: number, keep: ReadonlySet<number>) {
	const first = progress.exec(lines[start]);
	if (!first) return;
	const width = lines[start].length;
	const rows: string[] = [];
	let end = start;
	while (keep.has(end) && lines[end].length === width) {
		const match = progress.exec(lines[end]);
		if (!match || first[1] !== match[1]) break;
		const [, dir = "", name, flags, percent] = match;
		const value = Number(percent);
		if (!flags.startsWith(".") || value > 100 || String(value).padStart(3) !== percent ||
			`${dir}${name}.py ${flags}`.padEnd(width - 6) + `[${percent}%]` !== lines[end]) break;
		rows.push(name + flags + value);
		end++;
	}
	if (rows.length < 3) return;
	const prefix = rows.every(row => /^test_[\w-]/.test(row)) ? "test_" : "";
	const cells = rows.map(row => row.slice(prefix.length));
	if (/^[\w-]+\.[.EFsxX]*\d+$/.test(lines[end] ?? "")) return;
	return { text: `[${first[1] ?? ""}${prefix}{}.py→%${width}]\n${cells.join("\n")}`, end };
}

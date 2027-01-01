const unsafe = /:\/\/|[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u;
const field = /^(\s+)self\.\w+(?:: [\w[\],.|]+(?: [\w[\],.|]+)*)?\s*=\s*[^=\s]/;
const member = /^(\s+)(["'])[\w.-]+\2,\s*$/;
const packages = /^[\w.+-]+(?: [\w.+-]+)*$/;
const version = /(?:^| )[\w.-]+-\d[\w.+-]*(?: |$)/;

export function shellGaps(lines: readonly string[], keep: ReadonlySet<number>,
	render: (positions: ReadonlySet<number>) => string | undefined): string | undefined {
	let selected = keep;
	let result: string | undefined;
	let attempts = 0;
	function add(unit: readonly number[]) {
		if (attempts >= 24 || !unit.some(i => !selected.has(i) && lines[i].trim())) return;
		if (unit.some(i => unsafe.test(lines[i].replaceAll("\t", "")))) return;
		attempts++;
		const next = new Set([...selected, ...unit]);
		const body = render(next);
		if (!body) return;
		selected = next;
		result = body;
		return true;
	}

	let inFieldList = false;
	for (let i = 0; i < lines.length && attempts < 24; i++) {
		const line = lines[i];
		if (!member.test(line)) inFieldList = keep.has(i) && /^\s*self\.\w+\s*=\s*\[\s*$/.test(line);
		// Testify prints the subtest identity below the actual value, not above it.
		if (keep.has(i) && /^\s+expected\s*:\s+\S/.test(line) && /^\s+Error:/.test(lines[i - 1]) &&
			/^\s+Error Trace:.*\.go:\d+/.test(lines[i - 2]) && /^\s+actual\s*:\s+\S/.test(lines[i + 1]) &&
			/^\s+Test:\s+\S/.test(lines[i + 2])) {
			const unit = [i + 1, i + 2];
			if (/^\s+Messages:/.test(lines[i + 3])) unit.push(i + 3);
			add(unit);
		}

		// A wrapped pip report may split a distribution name mid-word. Keep physical rows intact.
		if (line.startsWith("Successfully installed ") && packages.test(line) && version.test(line)) {
			const rows = [i];
			let end = i;
			while (lines[end].length >= line.length - 1 && lines[end + 1]?.length <= line.length &&
				packages.test(lines[end + 1]) && version.test(lines[end + 1])) rows.push(++end);
			if (!add(rows) && rows.length > 2) add([i, end]);
			i = end;
			continue;
		}

		if (keep.has(i) || !keep.has(i - 1)) continue;
		// Complete a printed Python branch, a run of instance fields, or a quoted list.
		const before = lines[i - 1];
		const indent = field.exec(before)?.[1];
		const listIndent = inFieldList && member.exec(before)?.[1];
		if (!indent && !listIndent) continue;
		const gap = [];
		let end = i;
		while (end < lines.length && !keep.has(end)) gap.push(end++);
		if (end === lines.length) continue;
		if (indent) {
			const sameField = (j: number) => field.exec(lines[j])?.[1] === indent;
			const branch = /^(\s*)else:\s*$/.exec(line);
			if (branch && lines[i - 2]?.startsWith(`${branch[1]}if `) && gap.length >= 2 &&
				sameField(i + 1) && gap.slice(2).every(j => !lines[j].trim() || sameField(j))) add(gap);
			else if (sameField(end) && gap.every(sameField)) add(gap);
		} else if (member.exec(lines[end])?.[1] === listIndent && gap.every(j => member.exec(lines[j])?.[1] === listIndent)) {
			add(gap);
		}
	}
	return result;
}

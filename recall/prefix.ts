export function compactPaths(text: string): string | undefined {
	// A bare line number inherits the last file. Never mix it with existing numbers.
	if (/^:?\d+:/m.test(text)) return;
	const record = /^(\/?(?:[\p{L}\p{M}\p{N}._@+-]+\/)*[\p{L}\p{M}\p{N}._@+-]+):[1-9]\d*:/u;
	let previous: string | undefined;
	let changed = false;
	const lines = text.split("\n");
	for (const [i, line] of lines.entries()) {
		const path = record.exec(line)?.[1];
		// Require a directory or extension, not a bare label or timestamp.
		if (path && path === previous && (path.includes("/") || /\.\p{L}[\p{L}\p{M}\p{N}]*$/u.test(path))) {
			lines[i] = line.slice(path.length + 1);
			changed = true;
		}
		previous = path;
	}
	return changed ? lines.join("\n") : undefined;
}
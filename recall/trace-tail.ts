import { windowFormat } from "./window-format";

const header = "Traceback (most recent call last):";
const frame = /^  File ".+", line \d+(?:, in .+)?$/;
const link = /^(?:During handling of the above exception, another exception occurred|The above exception was the direct cause of the following exception):$/;

// An OMP fold can leave a statement or its caret without the preceding File line.
// Only repair a single CPython chain, retaining the causal exceptions and the
// terminal frame bodies. Independent tracebacks must not overwrite each other.
export function traceTail(lines: readonly string[], visible: ReadonlySet<number>, status: string, url: string,
	fits: (s: string) => boolean) {
	const first = lines.indexOf(header);
	if (first < 0 || first > 6) return;
	const keep = new Set<number>();
	for (let j = 0; j < first; j++) keep.add(j);
	const frames: number[] = [];
	const callers: number[] = [];
	let orphan = false;
	let i = first;
	const entries: number[] = [];
	while (i < lines.length) {
		const start = i++;
		frames.length = 0;
		while (i < lines.length && frame.test(lines[i])) {
			if (start === first && callers.length < 2 && visible.has(i) && !lines[i].startsWith('  File "<')) callers.push(i);
			frames.push(i++);
			while (lines[i]?.startsWith("    ")) {
				if (visible.has(i) && !visible.has(i - 1)) orphan = true;
				i++;
			}
		}
		if (!frames.length || i >= lines.length || !/^(?:\w+\.)*\w+(?::.*)?$/.test(lines[i])) return;
		const next = lines.indexOf(header, i);
		if (next === -1) {
			keep.add(start);
			break;
		}
		let j = next - 1;
		while (j > i && !lines[j].trim()) j--;
		if (!link.test(lines[j])) return;
		entries.push(start);
		while (i < next) keep.add(i++);
	}
	if (!orphan) return;
	const format = windowFormat(lines, status, url);
	if (!format) return;
	// Dedupe can make cost non-monotonic. Accept only a measured fit, never
	// split a frame, and cap work logarithmically even on recursive traces.
	let best: string | undefined;
	let tail = lines.length;
	let low = 0;
	let high = frames.length - 1;
	while (low <= high) {
		const mid = (low + high) >>> 1;
		const positions = new Set(keep);
		for (let j = frames[mid]; j < lines.length; j++) positions.add(j);
		const body = format(positions);
		if (fits(body)) {
			best = body;
			tail = frames[mid];
			high = mid - 1;
		} else low = mid + 1;
	}
	if (best && tail > frames[0]) {
		// Once the complete failing frames fit, include the call site too.
		for (let j = tail; j < lines.length; j++) keep.add(j);
		for (const index of entries) keep.add(index);
		// Prefer the first real caller/callee boundary over interpreter stubs.
		// In a chain this can be the only frame identifying the failing backend.
		if (callers.length === 2 && callers[1] < tail) {
			const [caller, callee] = callers;
			const context = new Set(keep);
			context.add(caller).add(callee);
			const pair = format(context);
			if (fits(pair)) return pair;
			context.delete(caller);
			for (let j = callee + 1; lines[j]?.startsWith("    "); j++) context.add(j);
			for (const j of context) {
				if (/^\[(?:Current working directory|Execution time): /.test(lines[j])) context.delete(j);
			}
			const entry = format(context);
			if (fits(entry)) return entry;
		}
		for (let k = 0; k < Math.min(4, frames.length) && frames[k] < tail; k++) {
			for (let j = frames[k]; j < (frames[k + 1] ?? tail); j++) keep.add(j);
			const body = format(keep);
			if (!fits(body)) break;
			best = body;
		}
	}
	return best;
}

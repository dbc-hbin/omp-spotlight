import { execFile } from "node:child_process";
import { channel } from "node:diagnostics_channel";
import { join, resolve } from "node:path";

const root = resolve(import.meta.dir, "..");
const inference = channel("sunbeam-recall:inference");

export interface RankRequest {
	readonly query: string;
	readonly lines: readonly string[];
	readonly domain: "code" | "search";
}

export interface WindowsWorker {
	readonly active: () => boolean;
	readonly score: (body: string) => Promise<string>;
}

function decode(text: string, input: RankRequest): readonly number[] {
	const data: unknown = JSON.parse(text);
	if (data && typeof data === "object" && "domain" in data && data.domain === input.domain &&
		"tokens" in data && typeof data.tokens === "number" && data.tokens > 0 &&
		"scores" in data && Array.isArray(data.scores) && data.scores.length === input.lines.length &&
		data.scores.every((n: unknown) => typeof n === "number" && n >= 0 && n <= 1)) return data.scores;
	throw new TypeError("Invalid local Sunbeam response");
}

// A one-shot worker avoids a second resident model. Never pass conversation text in argv or diagnostics.
function run(input: RankRequest): Promise<string> {
	return new Promise((resolveResult, reject) => {
		const worker = execFile(join(root, ".venv/bin/python"), ["-I", "-B", join(import.meta.dir, "rank.py")], {
			cwd: root, timeout: 3500, maxBuffer: 16_384, encoding: "utf8",
			env: { HOME: process.env.HOME, PATH: process.env.PATH, HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" },
		}, (error, stdout) => error ? reject(error) : resolveResult(stdout));
		worker.stdin?.on("error", reject);
		worker.stdin?.end(JSON.stringify(input));
	});
}

// Different extension instances can share the device but never a session's ranking results.
let busy = false;
export async function nativeScores(input: RankRequest, worker?: WindowsWorker): Promise<readonly number[] | undefined> {
	if (busy) return;
	if (worker ? !worker.active() :
		process.env.OMP_RECALL_MLX === "0" || process.platform !== "darwin" || process.arch !== "arm64") return;
	busy = true;
	try {
		const text = worker ? await worker.score(JSON.stringify(input)) : await run(input);
		const scores = decode(text, input);
		inference.publish({ domain: input.domain, count: scores.length });
		return scores;
	} catch (error) {
		if (!(error instanceof Error)) throw error;
		console.warn(`[sunbeam-recall] ${worker ? "Windows" : "MLX"} rerank unavailable (${error.name}); using the trained span head`);
		return undefined;
	} finally {
		busy = false;
	}
}

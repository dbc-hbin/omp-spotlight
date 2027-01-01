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

// OMP reloads the module for each extension instance. Own the single-flight
// gate and pipe together so a reload cannot start another resident model.
const slot = Symbol.for("omp-spotlight-mlx.recall-pipe.v1");
type Pool = { busy: boolean; local?: ReturnType<typeof launch> };
const host = globalThis as typeof globalThis & { [slot]?: Map<string, Pool> };
const pools = host[slot] ??= new Map<string, Pool>();
const pool: Pool = pools.get(root) ?? { busy: false };
pools.set(root, pool);

function launch() {
	const child = Bun.spawn([join(root, ".venv/bin/python"), "-I", "-B", join(import.meta.dir, "rank.py"), "--stream"], {
		cwd: root, stdin: "pipe", stdout: "pipe", stderr: "inherit",
		env: { HOME: process.env.HOME, PATH: process.env.PATH, HF_HUB_OFFLINE: "1", TRANSFORMERS_OFFLINE: "1" },
	});
	let idle: ReturnType<typeof setTimeout> | undefined;
	const dispose = () => {
		if (pool.local === service) delete pool.local;
		clearTimeout(idle);
	};
	const stop = () => {
		dispose();
		child.kill();
	};
	const service = async (input: RankRequest) => {
		clearTimeout(idle);
		const reader = child.stdout.getReader();
		const deadline = setTimeout(stop, 3500);
		try {
			child.stdin.write(`${JSON.stringify(input)}\n`);
			await child.stdin.flush();
			let reply = "";
			while (!reply.endsWith("\n")) {
				const { done, value } = await reader.read();
				if (done) throw new Error("Sunbeam worker exited");
				reply += Buffer.from(value).toString("ascii");
				if (reply.length > 16_384) throw new RangeError("Oversized Sunbeam response");
			}
			const scores = decode(reply, input);
			idle = setTimeout(stop, 10_000);
			idle.unref();
			return scores;
		} catch (error) {
			stop();
			throw error;
		} finally {
			clearTimeout(deadline);
			// A locked pipe keeps short-lived OMP invocations alive until idle expiry.
			reader.releaseLock();
		}
	};
	child.unref();
	void child.exited.then(dispose);
	return service;
}

export async function nativeScores(input: RankRequest, worker?: WindowsWorker): Promise<readonly number[] | undefined> {
	if (pool.busy) return;
	if (worker ? !worker.active() :
		process.env.OMP_RECALL_MLX === "0" || process.platform !== "darwin" || process.arch !== "arm64") return;
	pool.busy = true;
	try {
		const scores = worker ? decode(await worker.score(JSON.stringify(input)), input) : await (pool.local ??= launch())(input);
		inference.publish({ domain: input.domain, count: scores.length });
		return scores;
	} catch (error) {
		if (!(error instanceof Error)) throw error;
		console.warn(`[sunbeam-recall] ${worker ? "Windows" : "MLX"} rerank unavailable (${error.name}); using the trained span head`);
		return undefined;
	} finally {
		pool.busy = false;
	}
}

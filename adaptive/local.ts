import type { SpotlightRanker } from "@oh-my-pi/pi-coding-agent/session/compaction/spotlight";

const endpoint = "http://127.0.0.1:8791/v1/spotlight";

class LocalRankingError extends Error {
	readonly name = "LocalRankingError";
}

function record(value: unknown): value is Record<string, unknown> {
	return !!value && typeof value === "object" && !Array.isArray(value);
}

export const localRanker: SpotlightRanker = {
	async rank(request, signal) {
		const started = performance.now();
		const deadline = AbortSignal.timeout(5000);
		const options = {
			redirect: "error" as const,
			signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
			proxy: "",
		};
		// server.py treats a forwarded request as terminal. Never send briefs to a preferred host.
		const headers = { "X-Local-Spotlight-Forwarded": "1" };
		const state = await fetch(endpoint, { ...options, headers });
		if (state.status !== 204 || state.headers.get("x-model") !== "mlx-sunbeam-medium-4bit" || state.headers.has("x-served-by")) {
			await state.body?.cancel();
			throw new LocalRankingError("Local Medium is not ready");
		}
		const questions = Object.fromEntries(Object.entries(request.questions).map(([name, probe]) => [name, { probe }]));
		const response = await fetch(endpoint, {
			...options, headers: { ...headers, "content-type": "application/json" },
			method: "POST", body: JSON.stringify({ ...request, questions }),
		});
		if (!response.ok || response.headers.has("x-served-by")) {
			await response.body?.cancel();
			throw new LocalRankingError(`Local ranker returned ${response.status}`);
		}
		const data: unknown = await response.json();
		if (!record(data) || data.model !== "alexandernicholson/sunbeam-1-tiny" ||
			!record(data.answers) || !record(data.usage) || typeof data.usage.input_tokens !== "number" ||
			!Number.isSafeInteger(data.usage.input_tokens) || data.usage.input_tokens < 1) {
			throw new LocalRankingError("Invalid Medium response");
		}
		const scores: Record<string, number[]> = {};
		for (const name of Object.keys(questions)) {
			const answer = data.answers[name];
			if (!record(answer) || !Array.isArray(answer.scores) || answer.scores.length !== request.items.length ||
				!answer.scores.every(s => typeof s === "number" && s >= 0 && s <= 1)) {
				throw new LocalRankingError("Invalid score vector");
			}
			scores[name] = answer.scores;
		}
		return { scores, inputTokens: data.usage.input_tokens, costUsd: 0, ms: performance.now() - started, requestId: null };
	},
};

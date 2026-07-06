import { extractJson } from "./extract-json";
import {
  mockStream,
  type MockBehavior,
  type MockState,
  type TransientError,
} from "./anthropic-mock";

export interface GenerateInput {
  /** Drives the mock streaming client (see anthropic-mock.ts). */
  behavior: MockBehavior;
  /** Hands the finished draft to the next pipeline stage. May reject. */
  advanceToNextStage: () => Promise<void>;
  /** Returns true once the draft passes review. Scripted by callers/tests. */
  reviewPasses: (attempt: number) => boolean;
}

export interface GenerateResult {
  status: "ok" | "error";
  attempts: number;
}

const MAX_REVISIONS = 3;

// Bounds how many times we'll re-request the stream after a *recoverable*
// hiccup (a transient rate limit, or a truncated response with no closing
// fence). This is a circuit-breaker, not a guess — it stops the run from
// spinning forever on something that isn't actually recoverable.
const MAX_STREAM_ATTEMPTS = 5;

/** True for errors we know how to recover from by re-requesting the stream. */
function isRecoverable(err: unknown): boolean {
  const status = (err as TransientError | undefined)?.status;
  if (status === 429) return true; // transient rate limit
  if (err instanceof Error && err.message.includes("No fenced JSON block")) {
    return true; // dropped/truncated stream
  }
  return false;
}

/**
 * Runs one content-generation pass: stream a draft, extract it, revise until it
 * passes review, then hand off to the next stage.
 */
export async function generate(input: GenerateInput): Promise<GenerateResult> {
  const state: MockState = { calls: 0 };

  // The model call can fail transiently (rate limits) or return a truncated
  // stream. Retry through recoverable failures; give up on anything else, or
  // once we've retried too many times, rather than crashing the whole run.
  let parsedOk = false;
  for (let streamAttempt = 1; streamAttempt <= MAX_STREAM_ATTEMPTS; streamAttempt += 1) {
    try {
      const text = await mockStream(input.behavior, state);
      extractJson(text);
      parsedOk = true;
      break;
    } catch (err) {
      const isLastAttempt = streamAttempt === MAX_STREAM_ATTEMPTS;
      if (!isRecoverable(err) || isLastAttempt) {
        return { status: "error", attempts: 0 };
      }
      // otherwise loop and retry
    }
  }
  if (!parsedOk) {
    return { status: "error", attempts: 0 };
  }

  // Revise until the draft passes review, bounded so a stuck reviewer can't
  // spin the run forever.
  let attempt = 0;
  let passed = input.reviewPasses(attempt);
  while (!passed && attempt < MAX_REVISIONS) {
    attempt += 1;
    passed = input.reviewPasses(attempt);
  }
  if (!passed) {
    return { status: "error", attempts: attempt };
  }

  // Hand off to the next stage. A failed hand-off must surface as an error,
  // not be swallowed — a silently-ignored rejection is what let a stalled
  // pipeline look healthy.
  try {
    await input.advanceToNextStage();
  } catch {
    return { status: "error", attempts: attempt };
  }

  return { status: "ok", attempts: attempt };
}

export { MAX_REVISIONS };

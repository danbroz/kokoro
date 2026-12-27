import { describe, expect, test, vi } from "vitest";
import { KokoroTTS, TextSplitterStream } from "../src/kokoro.js";

// Exercise the real splitter, phonemizer and voice loader without downloading a model.
function createTTS() {
  const tokenizer = vi.fn(() => ({ input_ids: { dims: [1, 4] } }));
  const model = vi.fn(async ({ speed }) => ({ waveform: { data: speed.data } }));
  return new KokoroTTS(model, tokenizer);
}

describe("KokoroTTS.stream", () => {
  test.each([
    ["", []],
    ["   \n  ", []],
    ["Hello!", ["Hello!"]],
    ["No punctuation", ["No punctuation"]],
    ["Dr. Green paid $3.50. Thank you.", ["Dr. Green paid $3.50.", "Thank you."]],
    ["First. Second! Final words  ", ["First.", "Second!", "Final words"]],
  ])("finishes string input %j", async (input, expected) => {
    const tts = createTTS();
    const texts = [];
    for await (const { text, phonemes, audio } of tts.stream(input, { speed: 1.25 })) {
      texts.push(text);
      expect(phonemes.length).toBeGreaterThan(0);
      expect(audio.audio[0]).toBe(1.25);
    }
    expect(texts).toEqual(expected);
    expect(tts.model).toHaveBeenCalledTimes(expected.length);
  });

  test("uses explicit boundaries instead of recombining or splitting the chunks", async () => {
    const tts = createTTS();
    const texts = [];
    for await (const { text } of tts.stream(" | First. Still first! || second | third | ", { split_pattern: /\|(\s+)?/ })) {
      texts.push(text);
    }
    expect(texts).toEqual(["First. Still first!", "second", "third"]);
  });

  test("leaves flush and close to the caller for a live splitter", async () => {
    const splitter = new TextSplitterStream();
    const stream = createTTS().stream(splitter);
    const first = stream.next();
    splitter.push("Hello");
    splitter.flush();
    expect(await first).toMatchObject({ done: false, value: { text: "Hello" } });

    const last = stream.next();
    splitter.push("Good", "bye");
    splitter.close();
    expect(await last).toMatchObject({ done: false, value: { text: "Goodbye" } });
    expect((await stream.next()).done).toBe(true);
  });
});

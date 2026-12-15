# Abstract draft for Deep Learning Indaba 2027 (abstract deadline 20 Dec 2026, paper 28 Dec 2026)

## Title

Knowing When to Think Fast or Slow at Test Time

## Abstract (draft 3, framing from the project blog)

Language models have answered questions in three ways. Chat models of the GPT-3.5 and Gemini 1.0 era answered directly by default, and reasoned step by step only when the prompt asked them to. Today's reasoning models go the other way and write a chain of thought before every answer, even when the question needs none. The current fixes sit outside the model: a thinking switch or token budget set by the user, or a router that sends each request to a fast model or a thinking model. Decision models such as TypeSafe AI's Jev and Google's Gemini Decision 1 have gone further in the fast direction: they generate no text at all, and return a probability for each of a fixed set of options from a single forward pass.

We ask whether one model can make this choice itself, question by question: decide in one step, answer in a few words, or reason first. We measure Qwen3 models at 1.7B, 4B and 8B parameters in every mode, so that each question is labelled with the mode that works best for that model. We then train each model with a short supervised warm start followed by GRPO. A regret reward charges the policy for the measured utility its chosen mode gave up. Each arm has five seeds, and the stopping step is chosen on validation before any test result is read. At 8B the regret reward beats an outcome-only reward on all five test sets: 88.9% against 79.0% on a sealed test set, and 94.5% against 76.6% on a hard out-of-domain set (p = .004 for both). There, the model that chooses its own mode matches the same model forced to always reason. The regret reward also helps at 1.7B, and at 4B once more questions in training favour a fast mode. The gains come from sending questions to reasoning when reasoning pays, not from cheaper answers. The whole study cost about US$151 on spot cloud accelerators.

## Sources for the framing (checked 2026-12-15)

- Project blog, whose abstract this follows: https://tinevimbomusingadi.github.io/kwtfs-blog/
- Jev (TypeSafe AI): https://vercel.com/ai-gateway/models/typesafe-ai/jev.md ; https://arxiv.org/abs/2609.26758
- Gemini Decision 1 (Google): https://www.datacamp.com/blog/gemini-decision-1 ; https://thenewstack.io/google-gemini-decisions-api/
- GPT-5 router between a fast and a thinking model: https://openai.com/index/gpt-5-system-card
- Thinking switch and budget: Claude 3.7 Sonnet https://www.anthropic.com/news/claude-3-7-sonnet ; Gemini 2.5 Flash https://developers.googleblog.com/en/start-building-with-gemini-25-flash

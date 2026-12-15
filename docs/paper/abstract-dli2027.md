# Abstract draft for Deep Learning Indaba 2027 (abstract deadline 20 Dec 2026, paper 28 Dec 2026)

## Title

Knowing When to Think Fast or Slow: Learning to Choose a Reasoning Mode per Question

## Abstract (draft 2)

Today a language model can answer a question in three ways. It can make a type-safe decision: one forward pass, with the answer constrained to a fixed set of options, as in the enum outputs of the Gemini API. It can answer directly, as GPT-4 and other chat models did before reasoning models. Or it can reason step by step before answering, as OpenAI o1 and DeepSeek-R1 do. Frontier systems have begun to choose between fast and slow. GPT-5 routes each request to a fast model or a thinking model, Gemini 2.5 Flash sets its own thinking budget, and Claude 3.7 Sonnet switches thinking on and off within one model. These choices happen inside closed systems, and they choose between thinking and not thinking only. We show that one small open model can learn to choose among all three modes for each question. It trades accuracy against the tokens it generates. We profile Qwen3 models at 1.7B, 4B and 8B parameters in every mode to label which mode is best for each question. We then train each model with a short supervised warm start followed by GRPO. A regret reward, which scores the chosen mode against a probe's estimate of the best one, beats an outcome-only reward at 8B on all five test sets. It reaches 94.5% against 76.6% on a hard out-of-domain set (p = .004 over five seeds). At 8B the model that picks its own mode matches the same model forced to always reason. The stopping step is chosen on validation before any test result is read, and longer training hurts. The regret reward also helps at 1.7B, and at 4B once more fast-answerable questions are in training. The whole study ran for about US$151 on spot cloud accelerators.

## Sources for the framing (checked 2026-12-15)

- Gemini enum structured output: https://ai.google.dev/gemini-api/docs/structured-output
- GPT-5 router between a fast model and a thinking model: https://openai.com/index/gpt-5-system-card (arXiv 2601.03267)
- Gemini 2.5 Flash dynamic thinking budget: https://developers.googleblog.com/en/start-building-with-gemini-25-flash
- Claude 3.7 Sonnet, one hybrid reasoning model with standard and extended thinking: https://www.anthropic.com/news/claude-3-7-sonnet
- Closest academic work on per-query fast/slow routing: https://arxiv.org/abs/2508.16636 ; System 1 / System 2 alignment: https://arxiv.org/abs/2502.12470

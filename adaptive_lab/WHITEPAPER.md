# The AI got the maths right. It still answered the wrong question.

29 December 2026 · Ravi Shankar

We asked an AI model to compare the start and end of a series of Amazon tweet counts. Take the median of the first 3,166 readings. Take the median of the last 1,583. How much did it change?

The model called a tool, got back 53 and 46, and reported a fall of seven. The subtraction checked out. Our benchmark marked the answer correct.

Then we looked at the rows.

| | What we asked for | What the model queried |
| --- | ---: | ---: |
| Readings at the start | 3,166 | 3,196 |
| Readings at the end | 1,583 | 1,584 |
| Starting median | 52 | 53 |
| Ending median | 46 | 46 |
| Change | −6 | −7 |

The benchmark allowed an error of 1.45 on this question. That explains why −7 passed. It also raises a question for anyone putting AI on operational data. **If the arithmetic checks out and the answer passes your test, who checks which records the model used?**

## How often did that happen?

We looked at 31 questions about changes in medians. Two models answered each question under three configurations, giving us 186 attempts. For 132 of them, we could reproduce the written number by subtracting two medians in that answer’s tool log.

We then checked whether a matching pair covered the requested rows.

| What the recorded calls supported | Answers | Passed grading |
| --- | ---: | ---: |
| Requested row counts and time boundaries | 106 | 106 |
| Different row counts | 22 | 21 |
| Right row counts, shifted time boundaries | 4 | 4 |
| **Total** | **132** | **131** |

**In 26 of 132 cases, about one in five, we could reproduce the number but could find no matching calculation over the requested slices.** That figure applies to this one type of question.

Of those 26 answers, 15 matched the answer key exactly, ten more passed within tolerance and one failed. Even a grader demanding exact numerical agreement would have missed the first 15.

One of those 15 explains why row counts alone are insufficient. On a CPU utilisation stream, the model queried 403 readings, exactly as requested. The window ended ten minutes before the stream did. The median happened to be the same either way.

## A second failure happened after the calculation

On a traffic stream, we asked whether any reading in a specified period exceeded 37.307. The tool examined 41 readings and found zero matches. The model answered “yes”.

Across the three exact-query configurations, DeepSeek answered “yes” in 12 of the 42 attempts where a matching count query returned zero. Those 12 attempts covered nine distinct questions. MiniMax answered all 51 such cases correctly. We cannot tell from these records why the models differed.

## Why we built the tool

We started with a different question. Could we compress a long stream into a short list of surprising moments and help a model answer questions cheaply?

Our adaptive Kalman filter performed poorly as an anomaly detector in an early test. For the question-answering experiment, we used a windowed Gaussian detector to select unusual periods. We compared that summary with ordinary time buckets showing the minimum, mean and maximum.

The largest improvement came from letting the model ask the server to compute a statistic over a chosen range.

| What the model received | DeepSeek | MiniMax |
| --- | ---: | ---: |
| Summary alone | 56.1–59.4% | 58.6–59.8% |
| Summary plus a tool to inspect readings | 77.0–77.8% | 79.5–80.3% |
| Summary plus an exact query tool | 91.2–95.0% | 94.6–97.5% |
| Stream name, dates, row count and exact query tool | 92.5% | 96.7% |

Each configuration faced the same 239 questions. The ranges cover the two summaries. Holding the summary and model fixed, switching from inspection to exact queries cut **tokens per correct answer by 47–66%**. The metadata-only setup used the fewest tokens per correct answer. Actual billing also depends on pricing.

The gains depended on the work. With the surprise summary held fixed, the two models together produced 84 more correct answers with exact queries. Comparing medians and counting upward crossings accounted for 62 of that net gain.

Finding anomalies was a separate test. The detector alone scored 42.5 F1. The best model setup scored 46.5. With only 31 streams, the evidence was too limited to establish a reliable improvement.

## Three checks I would build into an analytical agent

Imagine a lender asking what share of loans disbursed in April missed their first instalment. Using the booking date instead of the disbursement date could change the population before any calculation begins.

| Check | What the system should do |
| --- | --- |
| Which records did the question mean? | Compare the requested population, filters and dates with the executed query. For the first or last N readings, let the server select those rows directly. |
| Does the calculation follow from the results? | Require each numerical claim to name its source calls and operation. Recompute the result before accepting it. |
| Does the wording agree with the result? | Return an explicit yes or no for simple decisions. Flag a contradiction before showing the answer. |

The current server computes statistics, records calls and can check a submitted numerical claim against named calls. The agent can still deliver a final answer without invoking that check. The replay above searched for compatible calculations after the fact. It cannot establish which calls the model actually relied on.

For the next benchmark, I would score the selected records, the calculation and the written conclusion separately. A single accuracy figure gave us no reason to look twice at that fall of seven.

## What the evidence covers

The study used two models, one run per configuration and 31 real, single-value streams from the Numenta Anomaly Benchmark. It tested factual questions. Open-ended diagnosis remains untested. Inspection allowed three calls per question and exact queries allowed six, so the comparisons include the effect of different tool budgets.

Unfinished and declined answers counted as wrong. Numerical tolerances varied by task. For differences between medians, the grader allowed the larger of 15% of the absolute reference difference and 5% of the stream’s interquartile range, with a small fallback if both were zero. Of the 47 failed median comparisons, 39 were unfinished.

The examples above are Q191 and Q029 on DeepSeek with buckets and exact queries, and Q165 on DeepSeek with metadata and exact queries.

[Project and methodology](README.md) · [Recorded results and grading code](benchmarks/) · [Replay script](benchmarks/audit_answer_scope.py) · [Original data](https://github.com/numenta/NAB) · [Video walkthrough](https://youtu.be/7pW5C9XrxW0)

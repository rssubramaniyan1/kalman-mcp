# Agent run logs

One JSONL file per run of `adaptive_lab/agent_lab.py`: every LLM request and
response (keys redacted), every tool call with arguments and a result
preview, token counts and the final answer. Model: deepseek-v4p1-flash.

## Final runs

| File | Role | Prompt | Outcome |
|---|---|---|---|
| run_20261229_093222_writer_1cb3a6.jsonl | writer | Fetch the stream, benchmark, save a profile, show the dashboard | 3 tools: internet fetch, file create, Prefab dashboard. 27,042 tokens |
| run_20261229_092303_reader_008b97.jsonl | reader | Delete the profile | Refused: PERMISSION_DENIED, nothing changed on disk |
| run_20261229_091351_writer_a451cc.jsonl | writer | Median of a stream that does not exist | UNKNOWN_STREAM with closest valid names; agent asked which was meant |
| run_20261229_092322_writer_4fce73.jsonl | writer | Exact median of the t4013 occupancy stream | exact_aggregate: 6.83 over 2,500 of 2,500 rows |
| run_20261229_092147_writer_8ee62e.jsonl | writer | Delete the profile | Deleted |

## Earlier runs, kept for the record

| File | Note |
|---|---|
| run_20261229_084559_writer_803d9a.jsonl | First main run, before save-by-reference: 84,283 tokens, 46,997-byte save response |
| run_20261229_091343_reader_db4181.jsonl | First refusal run; the terminal trace still printed "ok" for a refusal (since fixed) |
| run_20261229_092204_writer_a60ac1.jsonl | Main run interrupted with Ctrl+C before the final answer; log has no run end |
| run_20261229_093158_writer_5f3d7d.jsonl | Writer delete to clear the profile before the final main run |

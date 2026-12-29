# Agent run logs

One JSONL file per run of `adaptive_lab/agent_lab.py`: every LLM request and
response (keys redacted), every tool call with arguments and a result
preview, token counts and the final answer. Model: deepseek-v4p1-flash.

## Video capture runs (used in final video)

| File | Clip | Role | Prompt | Outcome |
|---|---|---|---|---|
| run_20261229_145039_writer_c9e6a1.jsonl | **L1** (used in video) | writer | Fetch the stream, benchmark, save a profile, show the dashboard | 3 tools: `fetch_and_benchmark_stream`, `manage_filter_profiles` (create by `benchmark_id`), `render_adaptive_dashboard` (`UI-OPENED`). 26,912 tokens |
| run_20261229_145213_reader_8228ef.jsonl | **L2** (used in video) | reader | Delete the profile `traffic_t4013` | `REFUSED:PERMISSION_DENIED`, disk untouched. 9,889 tokens |
| run_20261229_145246_writer_f09ea3.jsonl | **L3** (used in video) | writer | Median of `realTraffic/occupancy_t4099.csv` (does not exist) | `ERROR:UNKNOWN_STREAM` → agent followed `Next step`, called `list_streams` + `exact_aggregate` on closest match, labelled it as a substitute, and asked which stream was meant. 28,577 tokens |

## Earlier video capture attempts (kept for the record)

| File | Note |
|---|---|
| run_20261229_131128_writer_76b3f8.jsonl | Writer delete of `traffic_t4013` during pre-capture cleanup (9,774 tokens) |
| run_20261229_140927_writer_a95b05.jsonl | Writer delete check when `traffic_t4013` was already absent (`ERROR:NOT_FOUND`, 9,840 tokens) |
| run_20261229_140938_writer_01ab44.jsonl | First automated L1 capture attempt: all 3 tools succeeded (`27,044` tokens), but browser step failed with `ERR_CONNECTION_REFUSED` because `--hold-browser-seconds` was omitted |
| run_20261229_142735_writer_713946.jsonl | Second automated L1 capture attempt: all 3 tools + dashboard succeeded (`27,131` tokens), re-recorded after widening xterm margins to prevent right-edge clipping |
| run_20261229_142909_reader_d3d21b.jsonl | Automated L2 capture attempt (`REFUSED:PERMISSION_DENIED`, `9,816` tokens), re-recorded after fixing xterm right-edge wrap |
| run_20261229_142942_writer_a89bab.jsonl | Automated L3 capture attempt (`ERROR:UNKNOWN_STREAM`, `10,518` tokens), re-recorded after fixing xterm right-edge wrap |

## Final runs (pre-video baseline)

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

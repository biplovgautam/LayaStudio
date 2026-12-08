# Graph Report - LayaStudio  (2026-12-08)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 872 nodes · 2069 edges · 39 communities (30 shown, 9 thin omitted)
- Extraction: 97% EXTRACTED · 3% INFERRED · 0% AMBIGUOUS · INFERRED: 69 edges (avg confidence: 0.85)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `71f1a014`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Playground
- bootstrap.py
- test_engine.py
- publish_systemone.py
- Bootstrap
- snake.py
- families.py
- test_noulxp.py
- export.py
- engine.py
- app.js
- noulxp_package.py
- Handler
- ci.yml
- ApiError
- test_security.py
- build
- MLXBackend
- _python
- server.py
- test_job_events.py
- Studio
- Jobs
- torch_engine.py
- TorchBackend
- .start
- Arena
- test_server.py
- base_model
- test_a_tampered_package_does_not_count_as_passing
- layastudio
- lora_linear
- mlx_adamw
- lora_scale
- test_torch_engine.py
- test_a_failing_package_is_kept_apart_and_never_published
- load_training_model
- save_checkpoint
- fit

## God Nodes (most connected - your core abstractions)
1. `esc()` - 32 edges
2. `Studio` - 29 edges
3. `fine_tune()` - 25 edges
4. `Bootstrap` - 24 edges
5. `build()` - 24 edges
6. `laya_mlx_module()` - 21 edges
7. `ApiError` - 19 edges
8. `export()` - 19 edges
9. `read_json()` - 18 edges
10. `run_job()` - 18 edges

## Surprising Connections (you probably didn't know these)
- `test_with_mlx_the_normal_import_is_used()` --calls--> `laya_mlx_module()`  [EXTRACTED]
  tests/test_laya_mlx_free.py → layastudio/laya_mlx_free.py
- `test_own_requests_follow_the_package_limits()` --calls--> `own_requests()`  [EXTRACTED]
  tests/test_noulxp.py → layastudio/noulxp_package.py
- `test_runs_name_their_base_without_local_paths()` --calls--> `base_model()`  [EXTRACTED]
  tests/test_noulxp.py → layastudio/noulxp_package.py
- `fetch()` --calls--> `snapshot_download()`  [INFERRED]
  layastudio/bootstrap.py → tests/test_revisions.py
- `resolve_model_ref()` --calls--> `snapshot_download()`  [INFERRED]
  layastudio/core.py → tests/test_revisions.py

## Import Cycles
- None detected.

## Communities (39 total, 9 thin omitted)

### Community 0 - "Playground"
Cohesion: 0.14
Nodes (4): Playground, run(), run(), strip_records()

### Community 1 - "bootstrap.py"
Cohesion: 0.09
Nodes (19): cache_bytes(), detect_machine(), _hardware(), Machine, Step, _sysctl(), checkpoint_view(), _place() (+11 more)

### Community 2 - "test_engine.py"
Cohesion: 0.11
Nodes (7): make_rows(), test_create_dataset_from_jsonl_and_csv(), test_end_to_end_training_writes_portable_checkpoint(), test_lora_fusion_is_exact(), test_lora_variants_train(), test_other_methods_train(), test_question_rules_match_laya_mlx()

### Community 3 - "publish_systemone.py"
Cohesion: 0.06
Nodes (24): Account, on_code(), run(), sleep(), _systemone(), build_card(), main(), percent() (+16 more)

### Community 4 - "Bootstrap"
Cohesion: 0.08
Nodes (10): Bootstrap, fetch(), repo_size(), fake_checkpoint(), hub(), snapshot_download(), test_startup_fetches_the_base_and_the_demos_at_their_pins(), test_the_progress_bar_measures_the_pinned_commit() (+2 more)

### Community 5 - "snake.py"
Cohesion: 0.12
Nodes (15): fetch_example(), answer(), lines(), read_split(), sample_split(), benchmark(), build_dataset(), free_space() (+7 more)

### Community 6 - "families.py"
Cohesion: 0.19
Nodes (10): assess(), CatalogModel, catalogue(), family_of(), find(), memory_needed_gb(), registry_search(), test_laya_fits_a_16_gb_mac_and_finds_by_registry_name() (+2 more)

### Community 7 - "test_noulxp.py"
Cohesion: 0.13
Nodes (13): built(), make_workspace(), no_jobs(), no_tooling(), test_a_family_without_noulxp_export_is_refused(), test_missing_tooling_is_explained(), test_own_requests_follow_the_package_limits(), test_paths_in_the_package_stay_inside_it() (+5 more)

### Community 8 - "export.py"
Cohesion: 0.07
Nodes (26): accuracy_of(), compare_on_test(), copy_tree(), coreml_graph(), __init__(), coreml_test_score(), DecisionGraph, __init__() (+18 more)

### Community 9 - "engine.py"
Cohesion: 0.05
Nodes (64): check_id(), default_workspace(), finite(), hub_cached(), hub_commit(), hub_revision(), now(), read_json() (+56 more)

### Community 10 - "app.js"
Cohesion: 0.08
Nodes (76): acceleratorLine(), ago(), answerCard(), api(), buildNav(), clearTimers(), current(), delta() (+68 more)

### Community 11 - "noulxp_package.py"
Cohesion: 0.13
Nodes (14): card_line(), _check_summary(), describe(), _entries(), for_publish(), _importable(), listing(), missing_tooling() (+6 more)

### Community 13 - "ci.yml"
Cohesion: 0.06
Nodes (39): concurrency, cancel-in-progress, group, env, HF_HUB_DISABLE_TELEMETRY, HF_HUB_OFFLINE, LAYASTUDIO_DEVICE, jobs (+31 more)

### Community 15 - "test_security.py"
Cohesion: 0.11
Nodes (25): app_js(), raw(), send_raw(), test_a_body_over_the_limit_is_refused_before_it_is_read(), test_a_body_shorter_than_declared_is_refused(), test_a_chunked_body_is_refused_rather_than_read_as_empty(), test_a_cross_site_origin_is_refused_even_with_the_key(), test_a_foreign_host_is_refused_even_with_the_key() (+17 more)

### Community 16 - "build"
Cohesion: 0.20
Nodes (5): build(), failure(), own_requests(), result_fields(), _write_jsonl()

### Community 17 - "MLXBackend"
Cohesion: 0.08
Nodes (7): batch_loss(), collate(), decision_logits(), evaluate_logits(), load_training_model(), MLXBackend, proper_scores()

### Community 18 - "_python"
Cohesion: 0.21
Nodes (6): check_package(), export_package(), _last(), _python(), record_conformance(), validate_package()

### Community 19 - "server.py"
Cohesion: 0.10
Nodes (9): catalog(), dir_size(), find_port(), main(), modelname(), stop(), studio_token(), test_a_chosen_key_is_used_and_checked() (+1 more)

### Community 20 - "test_job_events.py"
Cohesion: 0.27
Nodes (12): jobs(), step(), test_a_complete_but_unparsable_line_stops_the_read_there(), test_a_deleted_log_drops_its_cache_entry(), test_a_job_without_a_log_has_no_events_and_keeps_no_cache_entry(), test_a_line_still_being_written_waits_for_its_newline(), test_a_replaced_or_shortened_log_is_read_again_from_the_start(), test_callers_cannot_change_the_cached_events() (+4 more)

### Community 21 - "Studio"
Cohesion: 0.27
Nodes (3): folders(), shown_path(), Studio

### Community 22 - "Jobs"
Cohesion: 0.18
Nodes (4): EventLog, Jobs, tail_line(), test_a_failed_job_shows_the_last_line_of_its_output()

### Community 23 - "torch_engine.py"
Cohesion: 0.24
Nodes (5): batch_loss(), collate(), decision_logits(), evaluate_logits(), proper_scores()

### Community 24 - "TorchBackend"
Cohesion: 0.17
Nodes (3): peak_memory_gb(), reset_peak(), TorchBackend

### Community 25 - ".start"
Cohesion: 0.22
Nodes (4): locate(), refusal(), tooling_message(), test_every_family_says_where_noulxp_stands()

### Community 27 - "test_server.py"
Cohesion: 0.31
Nodes (5): call(), test_dataset_train_job_and_results(), test_jobs_list_and_unknown_job(), test_page_and_state(), test_rejects_cross_site_and_foreign_hosts()

### Community 28 - "base_model"
Cohesion: 0.20
Nodes (4): imports(), base_model(), provenance(), support()

### Community 31 - "lora_linear"
Cohesion: 0.28
Nodes (7): lora_linear(), _delta(), forward(), fused(), test_dora_matches_mlx(), test_dora_starts_as_the_base_layer(), test_fusion_is_exact()

### Community 32 - "mlx_adamw"
Cohesion: 0.22
Nodes (3): mlx_adamw(), __init__(), schedule_factor()

### Community 33 - "lora_scale"
Cohesion: 0.36
Nodes (7): lora_scale(), lora_class(), __call__(), _delta(), fused(), __init__(), __init__()

### Community 35 - "test_a_failing_package_is_kept_apart_and_never_published"
Cohesion: 0.33
Nodes (3): fake_systemone(), test_a_failing_package_is_kept_apart_and_never_published(), test_publish_carries_the_package_and_cleans_up()

## Knowledge Gaps
- **1 isolated node(s):** `layastudio`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 303 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Handler` connect `Handler` to `server.py`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **What connects `layastudio` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `Playground` be split into smaller, more focused modules?**
  _Cohesion score 0.14166666666666666 - nodes in this community are weakly interconnected._
- **Why does `Studio` connect `Studio` to `Playground`, `Bootstrap`, `ApiError`, `server.py`, `.start`, `Arena`, `base_model`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `bootstrap.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09176788124156546 - nodes in this community are weakly interconnected._
- **Why does `Bootstrap` connect `Bootstrap` to `Playground`, `bootstrap.py`, `test_security.py`, `server.py`, `Studio`, `test_server.py`?**
  _High betweenness centrality (0.028) - this node is a cross-community bridge._
- **Should `test_engine.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1067193675889328 - nodes in this community are weakly interconnected._
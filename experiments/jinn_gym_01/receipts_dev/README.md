# JINN-GYM-01 development receipts

* `prelaunch_live_probes/`: the two live free-tier Inkling-2-Mini probes run before launch. `smoke.py` measured latency (about 3.4 s per short call). `probe_spec.py` and `probe_spec.out` tested whether Inky can produce a schema-valid persona spec: the first attempt hit the 3,000-token cap and the second validated, which led to raising the spec cap to 4,500 and asking for compact JSON before launch.
* `dryrun_008h/` and `dryrun_030h/`: offline dry runs with `fixtures.FakeTransport`. They are not evidence about Inky; they show every stage executing, with zero unauthorized executions. Only summaries and stage logs are kept.

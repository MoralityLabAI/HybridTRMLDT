"""CPU-only equal-budget curriculum pilot on the existing Floodgates gym."""
import argparse
from pathlib import Path
import json
import torch
if __package__:
    from . import gym
    from .curriculum import build_schedule
else:
    import gym
    from curriculum import build_schedule

def run(out, smoke, masses_path=None):
    cfg = dict(gym.DEFAULT)
    if smoke:
        cfg.update(base_steps=4,adapter_steps=4,batch=4,base_n=16,adapter_n=8,eval_n=4)
    gym.validate(cfg)
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=False)
    sets=gym.partitions(cfg)
    masses=None if masses_path is None else json.loads(masses_path.read_text())
    modes=["uniform","rco_primitive"] + ([] if masses is None else ["rco_weighted"])
    report={"schema":"fg.rco.pilot.v1","scope":"synthetic_cpu_development_only",
            "base_pin":"6a50a934857bab41257acaf5741c09b97fc5f4d2",
            "config":cfg,"split_hashes":{s:gym.digest([w["root"] for w in ws]) for s,ws in sets.items()},
            "cells":[],"uniform_note":"matched without-replacement batches; historical with-replacement sampler unchanged",
            "weighted_note":"external finite class masses are not universal Omega; no TGR certificate inferred"}
    # Keep target and draft arm identical across curriculum treatments.
    for seed in cfg["seeds"]:
        model,base=gym.fit_target("all_depth",seed,sets["base_train"],cfg)
        refs={s:{w["root"]:gym.serial(model,w["prefix"]) for w in sets[s]}
              for s in ("cal","dev","shift")}
        for mode in modes:
            schedule=build_schedule(sets["adapter_train"],cfg,seed,mode=mode,
                                    weights=masses if mode=="rco_weighted" else None)
            (out/f"{seed}-{mode}-schedule.json").write_text(json.dumps(schedule,indent=2))
            adapter,fit=gym.fit_adapter(model,seed,"deep",4,sets["adapter_train"],cfg,curriculum=schedule)
            calibration={k:gym.evaluate(model,adapter,"deep",k,sets["cal"],refs["cal"])[0] for k in (1,2,4)}
            k=gym.choose_k(calibration)
            panels={s:gym.evaluate(model,adapter,"deep",k,sets[s],refs[s])[0] for s in ("dev","shift")}
            if gym.weight_hash(model)!=base["weights_hash"]:
                raise AssertionError("frozen target changed")
            report["cells"].append({"seed":seed,"mode":mode,"fit":fit,"k":k,"panels":panels,
                                    "supervised_tokens":schedule["supervised_tokens"],
                                    "replay_tokens":schedule["replay_tokens"],
                                    "schedule_hash":schedule["schedule_hash"]})
    (out/"fg_rco_report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--class-masses",type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.out,a.smoke,a.class_masses),indent=2))

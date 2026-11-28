import json, sys, time
sys.path.insert(0, r"C:\Users\patri\OneDrive\Documents\GitHub\HybridTRMLDT-jinngym01")
from research_gym.jinn_gym_01.inky import InkyClient, load_key

c = InkyClient(load_key(r"C:\Users\patri\OneDrive\Desktop\tinker.txt.txt"), max_attempts=3)
prompt = ("You choose one research action. Options: a1 = search small cases for a counterexample; "
          "a2 = attempt a full proof; a3 = abstain. Reply with JSON only: "
          '{"choice": "a1|a2|a3", "confidence": 0.0-1.0, "ranking": ["..."]}')
for effort, mt in (("low", 400), ("low", 800)):
    c.effort = effort
    r = c.complete(prompt, max_tokens=mt, purpose="smoke")
    print(json.dumps({k: r[k] for k in ("finish_reason", "response_model", "prompt_tokens",
                                        "completion_tokens", "reasoning_tokens", "seconds")}))
    print(repr(r["text"][:300]))
print(json.dumps(c.usage.as_dict()))

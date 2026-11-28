import json, sys
sys.path.insert(0, r"C:\Users\patri\OneDrive\Documents\GitHub\HybridTRMLDT-jinngym01")
from research_gym.jinn_gym_01.inky import InkyClient, load_key
from research_gym.jinn_gym_01.prompts import spec_prompt, extract_json, SPEC_MAX_TOKENS
from research_gym.jinn_gym_01.schema import validate
from research_gym.jinn_gym_01.inky import estimate_tokens

c = InkyClient(load_key(r"C:\Users\patri\OneDrive\Desktop\tinker.txt.txt"), max_attempts=3)
errors, prev = None, None
for k in range(3):
    pr = spec_prompt("skeptic", errors, prev)
    print("prompt est tokens", estimate_tokens(pr))
    r = c.complete(pr, max_tokens=SPEC_MAX_TOKENS, purpose="probe", temperature=0.7)
    print({x: r[x] for x in ("finish_reason", "completion_tokens", "seconds")})
    obj = extract_json(r["text"])
    errors = validate(obj, "skeptic") if obj is not None else ["no JSON object found"]
    print("errors:", errors)
    prev = r["text"]
    if not errors:
        print(json.dumps(obj)[:1500])
        break
    print(r["text"][:800])

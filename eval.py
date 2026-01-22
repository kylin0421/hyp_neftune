import json
from alpaca_eval import evaluate
import os

from utils import set_seed

seed=42
set_seed(seed)


model_outputs = "/root/autodl-tmp/model_outputs_naivetune.json"
reference_outputs = "/root/autodl-tmp/data/alpaca_eval/alpaca_eval.json"

#model_outputs = "/root/autodl-tmp/data/alpaca_eval/alpaca_eval.json"
#reference_outputs = "/root/autodl-tmp/model_outputs_hyp.json"

out_path = f'/root/autodl-tmp/alpaca_results/naive-davinci'

#model_outputs = "/root/autodl-tmp/model_outputs_uniformneftune.json"
#reference_outputs = "/root/autodl-tmp/model_outputs_hypneftune.json"


eval_set_path = "/root/autodl-tmp/data/alpaca_eval/alpaca_eval.json"
annotators_config = "/root/autodl-tmp/alpaca_eval/configs.yaml"

eval_set = json.load(open(eval_set_path, "r", encoding="utf-8"))

results = evaluate(
    output_path=out_path,
    model_outputs=model_outputs,
    reference_outputs=reference_outputs,   #if not specified, compared to gpt4
    #eval_set=eval_set,
    annotators_config=annotators_config,
    precomputed_leaderboard=None,
)

print(results)



os.remove("/root/autodl-tmp/alpaca_eval/annotations_seed0_configs.json")
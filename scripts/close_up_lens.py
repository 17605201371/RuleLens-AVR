"""第 2 步（GPU）：近镜。对每个局部候选生成一个词元，记录首词元的候选概率。
用法：python scripts/close_up_lens.py --model runs/lens/merged --work work"""
import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rulelens.local_crops import Q_NODE, Q_SEG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    work = Path(a.work)
    cands = json.load(open(work / 'candidates.json'))
    proc = AutoProcessor.from_pretrained(a.model)
    prompt = {q: proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': t}]}], tokenize=False, add_generation_prompt=True)
              for q, t in (('node', Q_NODE), ('seg', Q_SEG))}
    llm = LLM(model=a.model, max_model_len=2048, limit_mm_per_prompt={'image': 1, 'video': 0}, gpu_memory_utilization=.85, max_num_seqs=128,
              mm_processor_kwargs={'min_pixels': 336 ** 2, 'max_pixels': 336 ** 2}, seed=0)
    sp = SamplingParams(temperature=0., max_tokens=4, logprobs=10)
    with open(work / 'close_up.jsonl', 'w') as f:
        for s in range(0, len(cands), 4000):
            chunk = cands[s:s + 4000]
            req = [dict(prompt=prompt[c['q']], multi_modal_data={'image': Image.open(c['image']).convert('RGB').resize((336, 336))}) for c in chunk]
            for c, o in zip(chunk, llm.generate(req, sp)):
                seq = o.outputs[0]
                lp = {v.decoded_token: round(math.exp(v.logprob), 5) for v in seq.logprobs[0].values()} if seq.logprobs else {}
                f.write(json.dumps(dict(item=c['item'], id=c['id'], text=seq.text, lp=lp), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()

"""第 3 步（GPU）：广镜。未微调的 4B 读整题图像，取第 18 层图像词元隐状态的平均。
用法：python scripts/wide_lens.py --model <Qwen3-VL-4B-Instruct> --work work"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROMPT = ('这是一道图形推理题。判断解这道题最该看下面哪一类测量，可以选多个，用顿号隔开，只回答类别名，不要解释。\n笔画：一笔画、笔画数\n面：封闭面的个数、形状、大小\n'
          '线：直线和线段的条数、方向、直角、开闭\n曲直：曲线、曲直、曲线和直线的交点\n交点：线条交点、切点\n部件：独立部分、元素的个数和种类\n'
          '对称：对称类型、对称轴的数量和方向\n黑白：黑块、白块的个数和颜色')
LAYER = 18


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--work', required=True)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=256 ** 2, max_pixels=1280 ** 2)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
    tid = getattr(model.config, 'image_token_id', None) or proc.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    text = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}], tokenize=False, add_generation_prompt=True)
    ids, X = [], []
    for j in json.load(open(Path(a.work) / 'jobs.json')):
        if not j['layout']['complete']:
            continue
        enc = proc(text=[text], images=[Image.open(j['image']).convert('RGB')], return_tensors='pt').to('cuda')
        enc['pixel_values'] = enc['pixel_values'].to(torch.bfloat16)
        with torch.no_grad():
            hs = model(**enc, output_hidden_states=True).hidden_states
        X.append(hs[LAYER][0][enc['input_ids'][0] == tid].float().mean(0).cpu().numpy())
        ids.append(j['id'])
    np.savez(Path(a.work) / 'wide.npz', ids=np.array(ids), x=np.stack(X))


if __name__ == '__main__':
    main()

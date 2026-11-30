"""近镜（局部判断器）的 LoRA 训练。论文设置：rank 16、alpha 32、lr 1e-4（常数）、批大小 16、1376 步、输入 336×336，
只在语言模型的线性层上加 LoRA，只对回答部分计算损失。
用法：python scripts/train_lora.py --model <Qwen3-VL-4B-Instruct> --data data/local_train --out runs/lens --steps 1376 --bs 16 --res 336"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_rows(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=375)
    ap.add_argument('--bs', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=float, default=32)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--micro', type=int, default=0, help='微批次大小（0 = 不拆，整批一次前向）；大模型显存不够时用')
    ap.add_argument('--res', type=int, default=448,help='输入分辨率（正方形边长），图片先缩放到该尺寸')
    ap.add_argument('--no_merge', action='store_true', help='只存适配器，不存合并后的整模型（省存储）')
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor
    torch.manual_seed(a.seed); random.seed(a.seed)
    proc = AutoProcessor.from_pretrained(a.model, min_pixels=a.res * a.res, max_pixels=a.res * a.res)
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation='sdpa').cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    lm_targets = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and 'visual' not in n and 'lm_head' not in n
                  and n.split('.')[-1] in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')]
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, target_modules=lm_targets, bias='none'))
    model.print_trainable_parameters()
    rows = load_rows(ROOT / a.data / 'train.jsonl')
    order = []
    while len(order) < a.steps * a.bs:
        idx = list(range(len(rows))); random.shuffle(idx); order += idx
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    tok = proc.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def encode(r):
        img = Image.open(ROOT / r['images'][0]).convert('RGB').resize((a.res, a.res), Image.BICUBIC)
        q, ans = r['messages'][0]['content'], r['messages'][1]['content']
        msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = prompt + ans + '<|im_end|>\n'
        enc = proc(text=[full], images=[img], return_tensors='pt')
        plen = proc(text=[prompt], images=[img], return_tensors='pt')['input_ids'].shape[1]
        labels = enc['input_ids'].clone(); labels[:, :plen] = -100
        return enc, labels

    model.train()
    t0 = time.time()
    log = open(ROOT / a.out / 'train_log.txt', 'w') if (ROOT / a.out).mkdir(parents=True, exist_ok=True) is None else None
    for step in range(a.steps):
        full = [encode(rows[i]) for i in order[step * a.bs:(step + 1) * a.bs]]
        mb = a.micro or a.bs
        ntok = sum(int((l[:, 1:] != -100).sum()) for _, l in full)
        tot = 0.0
        for c0 in range(0, len(full), mb):     # 微批次累积梯度；按回答 token 数加权，等价于整批的 token 平均损失
            batch = full[c0:c0 + mb]
            L = max(e['input_ids'].shape[1] for e, _ in batch)
            ids = torch.full((len(batch), L), pad_id, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
            lab = torch.full((len(batch), L), -100, dtype=torch.long)
            for k, (e, l) in enumerate(batch):
                n = e['input_ids'].shape[1]
                ids[k, :n] = e['input_ids'][0]; att[k, :n] = 1; lab[k, :n] = l[0]
            pix = torch.cat([e['pixel_values'] for e, _ in batch]).cuda().to(torch.bfloat16)
            thw = torch.cat([e['image_grid_thw'] for e, _ in batch]).cuda()
            out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda(), pixel_values=pix, image_grid_thw=thw)
            w = int((lab[:, 1:] != -100).sum()) / ntok
            (out.loss * w).backward(); tot += out.loss.item() * w
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0 or step == 0:
            msg = f'step {step + 1}/{a.steps} loss {tot:.4f} {time.time() - t0:.0f}s'
            print(msg, flush=True); log.write(msg + '\n'); log.flush()
    model.save_pretrained(ROOT / a.out / 'adapter')
    if a.no_merge:
        print('saved', a.out, flush=True)
        return
    merged = model.merge_and_unload()
    merged.save_pretrained(ROOT / a.out / 'merged', safe_serialization=True)
    proc.save_pretrained(ROOT / a.out / 'merged')
    # 分词器与模板直接用原模型的文件，避免重新序列化带来的差异
    import shutil
    md = ROOT / a.out / 'merged'
    for f in ('chat_template.jinja', 'added_tokens.json', 'special_tokens_map.json'):
        (md / f).unlink(missing_ok=True)
    for f in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt', 'chat_template.json',
              'preprocessor_config.json', 'video_preprocessor_config.json', 'generation_config.json'):
        if (Path(a.model) / f).exists():
            shutil.copy2(Path(a.model) / f, md / f)
    print('saved', a.out, flush=True)


if __name__ == '__main__':
    main()

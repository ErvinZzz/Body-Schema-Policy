"""Embed task instructions with CLIP ViT-L/14."""

import argparse

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('instructions', nargs='+', help='one instruction, or multiple OBJECT=INSTRUCTION entries')
    args = ap.parse_args()

    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    keys = None
    texts = args.instructions
    if len(texts) > 1:
        if not all('=' in value for value in texts):
            ap.error('use OBJECT=INSTRUCTION for each object')
        keys, texts = zip(*(value.split('=', 1) for value in texts))
    name = 'openai/clip-vit-large-patch14'
    model = CLIPTextModelWithProjection.from_pretrained(name).eval()
    tz = AutoTokenizer.from_pretrained(name)
    with torch.no_grad():
        tok = tz(text=list(texts), add_special_tokens=True, padding='max_length', return_attention_mask=True, return_tensors='pt')
        emb = model(**tok)['text_embeds'].numpy().astype(np.float32)
    np.savez(args.out, texts=np.array(texts), text_emb=emb,
             **(dict(keys=np.array(keys)) if keys is not None else {}))
    print(keys, texts, emb.shape)


if __name__ == "__main__":
    main()

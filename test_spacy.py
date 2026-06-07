import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from hipporag.information_extraction.spacy_ner import SpacyNER

ner = SpacyNER(chunk_size=256)
text = 'Apple Inc. was founded by Steve Jobs in Cupertino, California. The company produces iPhones and MacBooks.'
results = ner.extract(text)
for r in results:
    cid = r['chunk_id']
    nt = r['num_tokens']
    ne = r['num_entities']
    print(f'Chunk {cid} ({nt} tokens, {ne} entities):')
    for e in r['entities']:
        print(f'  {e["text"]} ({e["label"]})')

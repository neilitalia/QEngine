from tokenizers import Tokenizer
tk = Tokenizer.from_file('/home/neil/models/lfm3-1.7b-bf16/tokenizer.json')
ids = [int(x) for x in open('/home/neil/share/lfm3-runner/ids_prose.txt').read().replace(',', ' ').split()]
print('PROSE:', repr(tk.decode(ids)))
# build a code prompt and a math prompt in the same plain style (BOS + text)
for name, txt in [('code', 'Write a Python function that returns the prime factors of n.'),
                  ('math', 'If a train travels 60 km/h for 2.5 hours, how far does it go?')]:
    e = tk.encode(txt, add_special_tokens=False).ids
    seq = [124894] + e
    open(f'/home/neil/share/lfm3-runner/ids_{name}.txt', 'w').write(','.join(map(str, seq)))
    print(name, seq[:6], len(seq), repr(txt))
